package gui

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"os/exec"
	"runtime"
	"strings"
	"sync"
	"time"

	"github.com/PavelFlegr/spindle/internal/agent"
	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/llm"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/oauth"
	"github.com/PavelFlegr/spindle/internal/session"
)

//go:embed static/index.html
var staticFS embed.FS

// Server serves the Hermes-style dark web GUI and SSE/JSON API.
type Server struct {
	agent    *agent.Agent
	sessions *session.Store

	subMu       sync.Mutex
	subscribers map[chan agent.Event]struct{}

	turnMu     sync.Mutex
	turnCancel context.CancelFunc
	streaming  bool
}

func NewServer(ag *agent.Agent, sessions *session.Store) *Server {
	s := &Server{
		agent:       ag,
		sessions:    sessions,
		subscribers: make(map[chan agent.Event]struct{}),
	}
	ag.SetAsyncHandler(func(ev agent.Event) {
		s.broadcast(ev)
	})
	return s
}

func (s *Server) broadcast(ev agent.Event) {
	s.subMu.Lock()
	defer s.subMu.Unlock()
	for ch := range s.subscribers {
		select {
		case ch <- ev:
		default:
		}
	}
}

func (s *Server) Handler() http.Handler {
	mux := http.NewServeMux()

	indexBytes, _ := fs.ReadFile(staticFS, "static/index.html")
	mux.HandleFunc("GET /", func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/" {
			http.NotFound(w, r)
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = w.Write(indexBytes)
	})

	mux.HandleFunc("GET /api/state", s.handleState)
	mux.HandleFunc("GET /api/events", s.handleEvents)
	mux.HandleFunc("GET /api/config", s.handleGetConfig)
	mux.HandleFunc("PUT /api/config", s.handleUpdateConfig)
	mux.HandleFunc("POST /api/providers", s.handleUpsertProvider)
	mux.HandleFunc("DELETE /api/providers/{id}", s.handleDeleteProvider)
	mux.HandleFunc("POST /api/providers/{id}/detect", s.handleDetectModels)
	mux.HandleFunc("POST /api/providers/{id}/oauth/start", s.handleStartOAuth)
	mux.HandleFunc("POST /api/chat", s.handleChat)
	mux.HandleFunc("POST /api/cancel", s.handleCancel)
	mux.HandleFunc("POST /api/sessions", s.handleNewSession)
	mux.HandleFunc("POST /api/sessions/{id}/select", s.handleSelectSession)
	mux.HandleFunc("POST /api/compact", s.handleCompact)
	mux.HandleFunc("POST /api/model", s.handleModel)
	mux.HandleFunc("GET /api/subagents/{id}", s.handleReadSubagent)
	mux.HandleFunc("POST /api/subagents/{id}/steer", s.handleSteerSubagent)
	mux.HandleFunc("POST /api/subagents/{id}/stop", s.handleStopSubagent)
	mux.HandleFunc("PUT /api/memory/{target}", s.handleUpdateMemory)

	return mux
}

func (s *Server) ListenAndServe(addr string) error {
	defer s.agent.Subagents().StopAll()
	fmt.Printf("spindle GUI listening at http://%s\n", addr)
	return http.ListenAndServe(addr, s.Handler())
}

func (s *Server) handleState(w http.ResponseWriter, r *http.Request) {
	cfg := s.agent.Config()
	sess := s.agent.Session()
	sessList, _ := s.sessions.List(false)
	memSnap, _ := s.agent.Memory().Read(memory.TargetMemory)
	userSnap, _ := s.agent.Memory().Read(memory.TargetUser)

	s.turnMu.Lock()
	streaming := s.streaming
	s.turnMu.Unlock()

	curCtx, maxCtx := s.agent.ContextUsage()

	writeJSON(w, http.StatusOK, map[string]any{
		"provider":       cfg.Provider,
		"model":          cfg.Model,
		"workDir":        cfg.WorkDir,
		"streaming":      streaming,
		"context_tokens": curCtx,
		"context_limit":  maxCtx,
		"session": map[string]any{
			"meta":    sess.Meta(),
			"stats":   sess.Stats(),
			"entries": sess.Entries(),
		},
		"sessions":  sessList,
		"subagents": s.agent.Subagents().List(),
		"memory": map[string]any{
			"memory": memSnap,
			"user":   userSnap,
		},
	})
}

func (s *Server) handleEvents(w http.ResponseWriter, r *http.Request) {
	flusher, ok := w.(http.Flusher)
	if !ok {
		http.Error(w, "streaming unsupported", http.StatusInternalServerError)
		return
	}
	w.Header().Set("Content-Type", "text/event-stream")
	w.Header().Set("Cache-Control", "no-cache")
	w.Header().Set("Connection", "keep-alive")

	ch := make(chan agent.Event, 128)
	s.subMu.Lock()
	s.subscribers[ch] = struct{}{}
	s.subMu.Unlock()
	defer func() {
		s.subMu.Lock()
		delete(s.subscribers, ch)
		s.subMu.Unlock()
	}()

	_, _ = fmt.Fprintf(w, "event: ready\ndata: {}\n\n")
	flusher.Flush()

	for {
		select {
		case <-r.Context().Done():
			return
		case ev := <-ch:
			data, err := json.Marshal(ev)
			if err != nil {
				continue
			}
			_, _ = fmt.Fprintf(w, "data: %s\n\n", data)
			flusher.Flush()
		}
	}
}

func (s *Server) handleChat(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Message string `json:"message"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON"})
		return
	}
	msg := strings.TrimSpace(body.Message)
	if msg == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "message cannot be empty"})
		return
	}

	s.turnMu.Lock()
	if s.streaming {
		s.turnMu.Unlock()
		writeJSON(w, http.StatusConflict, map[string]any{"error": "turn already in progress"})
		return
	}
	ctx, cancel := context.WithCancel(context.Background())
	s.turnCancel = cancel
	s.streaming = true
	s.turnMu.Unlock()

	go func() {
		defer func() {
			cancel()
			s.turnMu.Lock()
			s.turnCancel = nil
			s.streaming = false
			s.turnMu.Unlock()
		}()
		_, err := s.agent.Send(ctx, msg, func(ev agent.Event) {
			s.broadcast(ev)
		})
		if err != nil {
			s.broadcast(agent.Event{Type: agent.EventError, Text: err.Error(), IsError: true})
		}
	}()

	writeJSON(w, http.StatusAccepted, map[string]any{"ok": true})
}

func (s *Server) handleCancel(w http.ResponseWriter, r *http.Request) {
	s.turnMu.Lock()
	if s.turnCancel != nil {
		s.turnCancel()
	}
	s.turnMu.Unlock()
	writeJSON(w, http.StatusOK, map[string]any{"ok": true})
}

func (s *Server) handleNewSession(w http.ResponseWriter, r *http.Request) {
	cfg := s.agent.Config()
	sess, err := s.sessions.Create(cfg.Provider, cfg.Model, "", "", "")
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	s.agent.SwitchSession(sess)
	writeJSON(w, http.StatusOK, map[string]any{"meta": sess.Meta()})
}

func (s *Server) handleSelectSession(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	sess, err := s.sessions.Load(id)
	if err != nil {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": err.Error()})
		return
	}
	s.agent.SwitchSession(sess)
	writeJSON(w, http.StatusOK, map[string]any{"meta": sess.Meta()})
}

func (s *Server) handleCompact(w http.ResponseWriter, r *http.Request) {
	boundary, archived, err := s.agent.Compact()
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"compacted_before": boundary,
		"archived":         archived,
	})
}

func (s *Server) handleModel(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Provider string `json:"provider"`
		Model    string `json:"model"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON"})
		return
	}
	spec := strings.TrimSpace(body.Model)
	if p := strings.TrimSpace(body.Provider); p != "" && !strings.HasPrefix(spec, p+"/") {
		spec = p + "/" + spec
	}
	if err := s.agent.SetModel(spec); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	cfg := s.agent.Config()
	_ = cfg.Save()
	writeJSON(w, http.StatusOK, map[string]any{
		"provider": cfg.Provider,
		"model":    cfg.Model,
	})
}

type providerView struct {
	ID                string            `json:"id"`
	Name              string            `json:"name"`
	Protocol          string            `json:"protocol"`
	BaseURL           string            `json:"base_url"`
	AuthType          string            `json:"auth_type"`
	APIKeyEnv         string            `json:"api_key_env,omitempty"`
	HasAuth           bool              `json:"has_auth"`
	Headers           map[string]string `json:"headers,omitempty"`
	Models            []string          `json:"models"`
	AutoDetect        bool              `json:"auto_detect"`
	OAuthAuthorizeURL string            `json:"oauth_authorize_url,omitempty"`
	OAuthTokenURL     string            `json:"oauth_token_url,omitempty"`
	OAuthClientID     string            `json:"oauth_client_id,omitempty"`
	OAuthScopes       string            `json:"oauth_scopes,omitempty"`
	OAuthExpiresAt    int64             `json:"oauth_expires_at,omitempty"`
}

func toProviderViews(providers []config.ProviderConfig) []providerView {
	out := make([]providerView, 0, len(providers))
	for _, p := range providers {
		models := p.Models
		if models == nil {
			models = []string{}
		}
		out = append(out, providerView{
			ID:                p.ID,
			Name:              p.Name,
			Protocol:          p.Protocol,
			BaseURL:           p.BaseURL,
			AuthType:          p.AuthType,
			APIKeyEnv:         p.APIKeyEnv,
			HasAuth:           p.HasAuth(),
			Headers:           p.Headers,
			Models:            models,
			AutoDetect:        p.AutoDetect,
			OAuthAuthorizeURL: p.OAuthAuthorizeURL,
			OAuthTokenURL:     p.OAuthTokenURL,
			OAuthClientID:     p.OAuthClientID,
			OAuthScopes:       p.OAuthScopes,
			OAuthExpiresAt:    p.OAuthExpiresAt,
		})
	}
	return out
}

func (s *Server) handleGetConfig(w http.ResponseWriter, r *http.Request) {
	cfg := s.agent.Config()
	writeJSON(w, http.StatusOK, map[string]any{
		"provider":             cfg.Provider,
		"model":                cfg.Model,
		"work_dir":             cfg.WorkDir,
		"max_tokens":           cfg.MaxTokens,
		"context_limit":        cfg.ContextLimit,
		"keep_recent_messages": cfg.KeepRecentMessages,
		"max_steps_per_turn":   cfg.MaxStepsPerTurn,
		"mcp_servers":          cfg.MCPServers,
		"providers":            toProviderViews(cfg.Providers),
	})
}

func (s *Server) handleUpdateConfig(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Provider           *string                           `json:"provider"`
		Model              *string                           `json:"model"`
		WorkDir            *string                           `json:"work_dir"`
		MaxTokens          *int                              `json:"max_tokens"`
		ContextLimit       *int                              `json:"context_limit"`
		KeepRecentMessages *int                              `json:"keep_recent_messages"`
		MaxStepsPerTurn    *int                              `json:"max_steps_per_turn"`
		MCPServers         map[string]config.MCPServerConfig `json:"mcp_servers"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON: " + err.Error()})
		return
	}

	next := s.agent.Config()
	next.APIKey = ""
	next.BaseURL = ""

	if body.Provider != nil && strings.TrimSpace(*body.Provider) != "" {
		next.Provider = strings.ToLower(strings.TrimSpace(*body.Provider))
	}
	if body.Model != nil && strings.TrimSpace(*body.Model) != "" {
		next.Model = strings.TrimSpace(*body.Model)
	}
	if body.WorkDir != nil && strings.TrimSpace(*body.WorkDir) != "" {
		next.WorkDir = strings.TrimSpace(*body.WorkDir)
	}
	if body.MaxTokens != nil && *body.MaxTokens > 0 {
		next.MaxTokens = *body.MaxTokens
	}
	if body.ContextLimit != nil && *body.ContextLimit > 0 {
		next.ContextLimit = *body.ContextLimit
	}
	if body.KeepRecentMessages != nil && *body.KeepRecentMessages > 0 {
		next.KeepRecentMessages = *body.KeepRecentMessages
	}
	if body.MaxStepsPerTurn != nil && *body.MaxStepsPerTurn > 0 {
		next.MaxStepsPerTurn = *body.MaxStepsPerTurn
	}
	if body.MCPServers != nil {
		next.MCPServers = body.MCPServers
	}

	if err := s.agent.UpdateConfig(next); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	if err := s.agent.Config().Save(); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": "applied live, but failed to save config.json: " + err.Error()})
		return
	}
	s.handleGetConfig(w, r)
}

func (s *Server) handleUpsertProvider(w http.ResponseWriter, r *http.Request) {
	var body config.ProviderConfig
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON: " + err.Error()})
		return
	}
	body.ID = strings.ToLower(strings.TrimSpace(body.ID))
	if body.ID == "" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "provider id is required"})
		return
	}

	next := s.agent.Config()
	// Preserve existing secret tokens if omitted in the edit payload.
	if existing, ok := next.FindProvider(body.ID); ok {
		if strings.TrimSpace(body.APIKey) == "" {
			body.APIKey = existing.APIKey
		}
		if strings.TrimSpace(body.OAuthAccessToken) == "" {
			body.OAuthAccessToken = existing.OAuthAccessToken
		}
		if strings.TrimSpace(body.OAuthRefreshToken) == "" {
			body.OAuthRefreshToken = existing.OAuthRefreshToken
		}
		if body.OAuthExpiresAt == 0 {
			body.OAuthExpiresAt = existing.OAuthExpiresAt
		}
		if len(body.Models) == 0 && len(existing.Models) > 0 && !body.AutoDetect {
			body.Models = existing.Models
		}
	}

	// Optional auto-detection right on save.
	var detectErr string
	if body.AutoDetect {
		if detected, err := llm.DiscoverModels(r.Context(), body); err == nil && len(detected) > 0 {
			body.Models = detected
		} else if err != nil {
			detectErr = err.Error()
		}
	}

	next.UpsertProvider(body)
	if err := s.agent.UpdateConfig(next); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	if err := s.agent.Config().Save(); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{
		"providers":    toProviderViews(s.agent.Config().Providers),
		"detect_error": detectErr,
	})
}

func (s *Server) handleDeleteProvider(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	next := s.agent.Config()
	if !next.RemoveProvider(id) {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": "provider not found"})
		return
	}
	if err := s.agent.UpdateConfig(next); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	_ = s.agent.Config().Save()
	writeJSON(w, http.StatusOK, map[string]any{
		"providers": toProviderViews(s.agent.Config().Providers),
	})
}

func (s *Server) handleDetectModels(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	next := s.agent.Config()
	p, ok := next.FindProvider(id)
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": "provider not found"})
		return
	}
	models, err := llm.DiscoverModels(r.Context(), p)
	if err != nil {
		writeJSON(w, http.StatusBadGateway, map[string]any{"error": err.Error()})
		return
	}
	p.Models = models
	next.UpsertProvider(p)
	if err := s.agent.UpdateConfig(next); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	_ = s.agent.Config().Save()
	writeJSON(w, http.StatusOK, map[string]any{
		"models":    models,
		"providers": toProviderViews(s.agent.Config().Providers),
	})
}

func (s *Server) handleStartOAuth(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	cfg := s.agent.Config()
	p, ok := cfg.FindProvider(id)
	if !ok {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": "provider not found"})
		return
	}
	if p.AuthType != "oauth" {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "provider auth_type is not oauth"})
		return
	}

	ctx, cancel := context.WithTimeout(r.Context(), 3*time.Minute)
	defer cancel()

	tok, err := oauth.StartPKCEFlow(ctx, p, openBrowserURL)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}

	next := s.agent.Config()
	p, _ = next.FindProvider(id)
	p.OAuthAccessToken = tok.AccessToken
	if tok.RefreshToken != "" {
		p.OAuthRefreshToken = tok.RefreshToken
	}
	if tok.ExpiresIn > 0 {
		p.OAuthExpiresAt = time.Now().Unix() + tok.ExpiresIn
	}
	if p.AutoDetect {
		if detected, err := llm.DiscoverModels(ctx, p); err == nil && len(detected) > 0 {
			p.Models = detected
		}
	}
	next.UpsertProvider(p)
	if err := s.agent.UpdateConfig(next); err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]any{"error": err.Error()})
		return
	}
	_ = s.agent.Config().Save()
	writeJSON(w, http.StatusOK, map[string]any{
		"ok":        true,
		"providers": toProviderViews(s.agent.Config().Providers),
	})
}

func openBrowserURL(u string) {
	var cmd *exec.Cmd
	switch runtime.GOOS {
	case "linux":
		cmd = exec.Command("xdg-open", u)
	case "darwin":
		cmd = exec.Command("open", u)
	default:
		return
	}
	_ = cmd.Start()
}

func (s *Server) handleReadSubagent(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	entries, err := s.agent.Subagents().Read(id, 100)
	if err != nil {
		writeJSON(w, http.StatusNotFound, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"entries": entries})
}

func (s *Server) handleSteerSubagent(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	var body struct {
		Message string `json:"message"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON"})
		return
	}
	sum, err := s.agent.Subagents().Steer(id, body.Message)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, sum)
}

func (s *Server) handleStopSubagent(w http.ResponseWriter, r *http.Request) {
	id := r.PathValue("id")
	if err := s.agent.Subagents().Stop(id); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, map[string]any{"stopped": id})
}

func (s *Server) handleUpdateMemory(w http.ResponseWriter, r *http.Request) {
	target := r.PathValue("target")
	var body struct {
		Raw string `json:"raw"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON"})
		return
	}
	snap, err := s.agent.Memory().SetRaw(target, body.Raw)
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	writeJSON(w, http.StatusOK, snap)
}

func writeJSON(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}
