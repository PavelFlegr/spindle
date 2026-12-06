package gui

import (
	"context"
	"embed"
	"encoding/json"
	"fmt"
	"io/fs"
	"net/http"
	"strings"
	"sync"

	"github.com/PavelFlegr/spindle/internal/agent"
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
		Model string `json:"model"`
	}
	if err := json.NewDecoder(r.Body).Decode(&body); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": "invalid JSON"})
		return
	}
	if err := s.agent.SetModel(body.Model); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]any{"error": err.Error()})
		return
	}
	cfg := s.agent.Config()
	writeJSON(w, http.StatusOK, map[string]any{
		"provider": cfg.Provider,
		"model":    cfg.Model,
	})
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
