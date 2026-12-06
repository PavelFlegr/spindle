package gui

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"os"
	"strings"
	"sync"

	"github.com/PavelFlegr/spindle/internal/agent"
	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/memory"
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

	writeJSON(w, http.StatusOK, map[string]any{
		"provider":  cfg.Provider,
		"model":     cfg.Model,
		"workDir":   cfg.WorkDir,
		"streaming": streaming,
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

type catalogModel struct {
	Provider string `json:"provider"`
	ID       string `json:"id"`
	Label    string `json:"label"`
}

func defaultModelCatalog() []catalogModel {
	return []catalogModel{
		{Provider: "anthropic", ID: "claude-sonnet-4-20250514", Label: "Claude Sonnet 4"},
		{Provider: "anthropic", ID: "claude-opus-4-20250514", Label: "Claude Opus 4"},
		{Provider: "anthropic", ID: "claude-3-7-sonnet-latest", Label: "Claude 3.7 Sonnet"},
		{Provider: "anthropic", ID: "claude-3-5-haiku-latest", Label: "Claude 3.5 Haiku"},
		{Provider: "openai", ID: "gpt-4.1", Label: "GPT-4.1"},
		{Provider: "openai", ID: "gpt-4.1-mini", Label: "GPT-4.1 Mini"},
		{Provider: "openai", ID: "o3", Label: "o3"},
		{Provider: "openai", ID: "o4-mini", Label: "o4-mini"},
		{Provider: "openrouter", ID: "anthropic/claude-sonnet-4", Label: "OR · Claude Sonnet 4"},
		{Provider: "openrouter", ID: "openai/gpt-4.1", Label: "OR · GPT-4.1"},
		{Provider: "openrouter", ID: "google/gemini-2.5-pro", Label: "OR · Gemini 2.5 Pro"},
		{Provider: "openrouter", ID: "deepseek/deepseek-r1", Label: "OR · DeepSeek R1"},
	}
}

func (s *Server) handleGetConfig(w http.ResponseWriter, r *http.Request) {
	cfg := s.agent.Config()
	writeJSON(w, http.StatusOK, map[string]any{
		"provider":             cfg.Provider,
		"model":                cfg.Model,
		"work_dir":             cfg.WorkDir,
		"anthropic_base_url":   cfg.AnthropicBaseURL,
		"openai_base_url":      cfg.OpenAIBaseURL,
		"has_anthropic_key":    cfg.AnthropicAPIKey != "" || os.Getenv("ANTHROPIC_API_KEY") != "",
		"has_openai_key":       cfg.OpenAIAPIKey != "" || os.Getenv("OPENAI_API_KEY") != "",
		"has_openrouter_key":   cfg.OpenRouterAPIKey != "" || os.Getenv("OPENROUTER_API_KEY") != "",
		"max_tokens":           cfg.MaxTokens,
		"context_limit":        cfg.ContextLimit,
		"keep_recent_messages": cfg.KeepRecentMessages,
		"max_steps_per_turn":   cfg.MaxStepsPerTurn,
		"mcp_servers":          cfg.MCPServers,
		"catalog":              defaultModelCatalog(),
	})
}

func (s *Server) handleUpdateConfig(w http.ResponseWriter, r *http.Request) {
	var body struct {
		Provider           *string                           `json:"provider"`
		Model              *string                           `json:"model"`
		WorkDir            *string                           `json:"work_dir"`
		AnthropicAPIKey    *string                           `json:"anthropic_api_key"`
		AnthropicBaseURL   *string                           `json:"anthropic_base_url"`
		OpenAIAPIKey       *string                           `json:"openai_api_key"`
		OpenAIBaseURL      *string                           `json:"openai_base_url"`
		OpenRouterAPIKey   *string                           `json:"openrouter_api_key"`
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
	// Clear ephemeral resolved fields so new per-provider keys/URLs take effect cleanly.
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
	if body.AnthropicAPIKey != nil && strings.TrimSpace(*body.AnthropicAPIKey) != "" {
		next.AnthropicAPIKey = strings.TrimSpace(*body.AnthropicAPIKey)
	}
	if body.AnthropicBaseURL != nil {
		next.AnthropicBaseURL = strings.TrimSpace(*body.AnthropicBaseURL)
	}
	if body.OpenAIAPIKey != nil && strings.TrimSpace(*body.OpenAIAPIKey) != "" {
		next.OpenAIAPIKey = strings.TrimSpace(*body.OpenAIAPIKey)
	}
	if body.OpenAIBaseURL != nil {
		next.OpenAIBaseURL = strings.TrimSpace(*body.OpenAIBaseURL)
	}
	if body.OpenRouterAPIKey != nil && strings.TrimSpace(*body.OpenRouterAPIKey) != "" {
		next.OpenRouterAPIKey = strings.TrimSpace(*body.OpenRouterAPIKey)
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
