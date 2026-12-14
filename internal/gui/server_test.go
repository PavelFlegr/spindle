package gui

import (
	"bufio"
	"bytes"
	"context"
	"encoding/hex"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"path/filepath"
	"regexp"
	"strings"
	"testing"
	"time"

	"github.com/PavelFlegr/spindle/internal/agent"
	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/llm"
	"github.com/PavelFlegr/spindle/internal/memory"
	"github.com/PavelFlegr/spindle/internal/session"
)

type stubProvider struct {
	streamFn func(ctx context.Context, req llm.Request, onEvent func(llm.StreamEvent)) (llm.Response, error)
}

func (p *stubProvider) Name() string { return "stub" }

func (p *stubProvider) Stream(ctx context.Context, req llm.Request, onEvent func(llm.StreamEvent)) (llm.Response, error) {
	if p.streamFn != nil {
		return p.streamFn(ctx, req, onEvent)
	}
	if onEvent != nil {
		onEvent(llm.StreamEvent{TextDelta: "ok"})
	}
	return llm.Response{
		Message: llm.Message{Role: llm.RoleAssistant, Content: "ok"},
	}, nil
}

func newTestGUIServer(t *testing.T, prov llm.Provider) (*Server, *httptest.Server, *session.Store) {
	t.Helper()
	tmp := t.TempDir()

	sessStore, err := session.NewStore(filepath.Join(tmp, "sessions"))
	if err != nil {
		t.Fatalf("session.NewStore: %v", err)
	}
	sess, err := sessStore.Create("stub", "stub-model", "Initial", "", "")
	if err != nil {
		t.Fatalf("sessStore.Create: %v", err)
	}
	memStore, err := memory.NewStore(filepath.Join(tmp, "memory"))
	if err != nil {
		t.Fatalf("memory.NewStore: %v", err)
	}

	if prov == nil {
		prov = &stubProvider{}
	}
	cfg := config.Config{
		Provider:           "stub",
		Model:              "stub-model",
		WorkDir:            tmp,
		MaxTokens:          1024,
		ContextLimit:       32000,
		KeepRecentMessages: 8,
		MaxStepsPerTurn:    4,
	}
	ag := agent.New(cfg, prov, sessStore, sess, memStore)
	srv := NewServer(ag, sessStore)
	ts := httptest.NewServer(srv.Handler())

	t.Cleanup(func() {
		ts.Close()
		waitForIdle(t, srv)
		ag.Close()
	})
	return srv, ts, sessStore
}

func waitForIdle(t *testing.T, srv *Server) {
	t.Helper()
	deadline := time.Now().Add(3 * time.Second)
	for time.Now().Before(deadline) {
		srv.turnMu.Lock()
		busy := srv.streaming
		srv.turnMu.Unlock()
		if !busy {
			return
		}
		time.Sleep(10 * time.Millisecond)
	}
	t.Fatalf("timed out waiting for streaming turn to finish")
}

func TestIndexInjectsTokenAndDisablesCache(t *testing.T) {
	srv, ts, _ := newTestGUIServer(t, nil)

	if len(srv.authToken) != 64 {
		t.Fatalf("expected 64-char hex authToken (32 bytes), got len=%d", len(srv.authToken))
	}
	if _, err := hex.DecodeString(srv.authToken); err != nil {
		t.Fatalf("authToken is not valid hex: %v", err)
	}

	resp, err := http.Get(ts.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("GET / status = %d, want 200", resp.StatusCode)
	}
	if got := resp.Header.Get("Cache-Control"); got != "no-store" {
		t.Fatalf("Cache-Control = %q, want %q", got, "no-store")
	}

	bodyBytes, err := io.ReadAll(resp.Body)
	if err != nil {
		t.Fatalf("read body: %v", err)
	}
	body := string(bodyBytes)

	if strings.Contains(body, "__SPINDLE_TOKEN__") {
		t.Fatalf("placeholder __SPINDLE_TOKEN__ was not replaced in index.html")
	}
	re := regexp.MustCompile(`<meta\s+name="spindle-token"\s+content="([0-9a-f]{64})"\s*/?>`)
	m := re.FindStringSubmatch(body)
	if len(m) != 2 || m[1] != srv.authToken {
		t.Fatalf("injected meta token = %v, want %q", m, srv.authToken)
	}
	if strings.Contains(strings.ToLower(body), "onclick=") {
		t.Fatalf("index.html still contains inline onclick= attributes")
	}
}

func TestAPIAuthenticationRequired(t *testing.T) {
	turnDone := make(chan struct{}, 1)
	prov := &stubProvider{
		streamFn: func(ctx context.Context, req llm.Request, onEvent func(llm.StreamEvent)) (llm.Response, error) {
			defer func() { turnDone <- struct{}{} }()
			return llm.Response{
				Message: llm.Message{Role: llm.RoleAssistant, Content: "hello"},
			}, nil
		},
	}
	srv, ts, _ := newTestGUIServer(t, prov)
	client := ts.Client()

	// 1. GET /api/state without token -> 401
	resp, err := client.Get(ts.URL + "/api/state")
	if err != nil {
		t.Fatalf("GET /api/state: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unauthenticated GET /api/state = %d, want 401", resp.StatusCode)
	}

	// 2. GET /api/state with wrong token or query param token -> 401
	req, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/state?token="+srv.authToken, nil)
	req.Header.Set("X-Spindle-Token", "deadbeef")
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("GET /api/state wrong token: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("wrong-token GET /api/state = %d, want 401", resp.StatusCode)
	}

	// Query token must NOT authenticate non-SSE endpoints.
	resp, err = client.Get(ts.URL + "/api/state?token=" + srv.authToken)
	if err != nil {
		t.Fatalf("GET /api/state query token: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("query-token GET /api/state = %d, want 401", resp.StatusCode)
	}

	// 3. GET /api/state with valid X-Spindle-Token -> 200
	req, _ = http.NewRequest(http.MethodGet, ts.URL+"/api/state", nil)
	req.Header.Set("X-Spindle-Token", srv.authToken)
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("authenticated GET /api/state: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("authenticated GET /api/state = %d, want 200", resp.StatusCode)
	}

	// 4. POST /api/chat without X-Spindle-Token -> 401
	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/api/chat", strings.NewReader(`{"message":"hi"}`))
	req.Header.Set("Content-Type", "application/json")
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("unauthenticated POST /api/chat: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unauthenticated POST /api/chat = %d, want 401", resp.StatusCode)
	}

	// 5. POST /api/chat with valid X-Spindle-Token -> 202 Accepted
	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/api/chat", strings.NewReader(`{"message":"hi"}`))
	req.Header.Set("X-Spindle-Token", srv.authToken)
	req.Header.Set("Content-Type", "application/json")
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("authenticated POST /api/chat: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("authenticated POST /api/chat = %d, want 202", resp.StatusCode)
	}

	select {
	case <-turnDone:
	case <-time.After(3 * time.Second):
		t.Fatalf("timed out waiting for chat turn")
	}
	waitForIdle(t, srv)

	// 6. GET /api/events SSE supports ?token= query param and rejects missing token.
	resp, err = client.Get(ts.URL + "/api/events")
	if err != nil {
		t.Fatalf("unauthenticated GET /api/events: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusUnauthorized {
		t.Fatalf("unauthenticated GET /api/events = %d, want 401", resp.StatusCode)
	}

	ctx, cancel := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancel()
	req, _ = http.NewRequestWithContext(ctx, http.MethodGet, ts.URL+"/api/events?token="+srv.authToken, nil)
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("authenticated GET /api/events: %v", err)
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("authenticated GET /api/events = %d, want 200", resp.StatusCode)
	}
	line, err := bufio.NewReader(resp.Body).ReadString('\n')
	if err != nil {
		t.Fatalf("read SSE ready line: %v", err)
	}
	if strings.TrimSpace(line) != "event: ready" {
		t.Fatalf("first SSE line = %q, want %q", strings.TrimSpace(line), "event: ready")
	}
}

func TestCrossOriginRejected(t *testing.T) {
	srv, ts, _ := newTestGUIServer(t, nil)
	client := ts.Client()

	cases := []struct {
		name   string
		origin string
		token  string
		want   int
	}{
		{
			name:   "evil https origin with valid token",
			origin: "https://evil.example",
			token:  srv.authToken,
			want:   http.StatusForbidden,
		},
		{
			name:   "evil https origin without token",
			origin: "https://evil.example",
			token:  "",
			want:   http.StatusForbidden,
		},
		{
			name:   "wrong port on loopback",
			origin: "http://127.0.0.1:1",
			token:  srv.authToken,
			want:   http.StatusForbidden,
		},
		{
			name:   "exact matching origin",
			origin: ts.URL,
			token:  srv.authToken,
			want:   http.StatusOK,
		},
	}

	for _, tc := range cases {
		t.Run(tc.name, func(t *testing.T) {
			req, _ := http.NewRequest(http.MethodGet, ts.URL+"/api/state", nil)
			req.Header.Set("Origin", tc.origin)
			if tc.token != "" {
				req.Header.Set("X-Spindle-Token", tc.token)
			}
			resp, err := client.Do(req)
			if err != nil {
				t.Fatalf("Do: %v", err)
			}
			resp.Body.Close()
			if resp.StatusCode != tc.want {
				t.Fatalf("status = %d, want %d", resp.StatusCode, tc.want)
			}
		})
	}
}

func TestEnforcesJSONContentType(t *testing.T) {
	srv, ts, _ := newTestGUIServer(t, nil)
	client := ts.Client()

	endpoints := []struct {
		method string
		path   string
	}{
		{http.MethodPost, "/api/chat"},
		{http.MethodPost, "/api/model"},
		{http.MethodPut, "/api/config"},
		{http.MethodPost, "/api/providers"},
		{http.MethodPost, "/api/subagents/sub-1/steer"},
		{http.MethodPut, "/api/memory/memory"},
	}

	for _, ep := range endpoints {
		t.Run(ep.method+" "+ep.path, func(t *testing.T) {
			for _, ct := range []string{"text/plain", "application/x-www-form-urlencoded", ""} {
				req, _ := http.NewRequest(ep.method, ts.URL+ep.path, bytes.NewBufferString(`{"message":"hi"}`))
				req.Header.Set("X-Spindle-Token", srv.authToken)
				if ct != "" {
					req.Header.Set("Content-Type", ct)
				}
				resp, err := client.Do(req)
				if err != nil {
					t.Fatalf("Do(%s): %v", ct, err)
				}
				resp.Body.Close()
				if resp.StatusCode != http.StatusUnsupportedMediaType {
					t.Fatalf("Content-Type %q -> status %d, want 415", ct, resp.StatusCode)
				}
			}
		})
	}
}

func TestSessionSwitchRejectedWhileStreaming(t *testing.T) {
	started := make(chan struct{})
	release := make(chan struct{})
	prov := &stubProvider{
		streamFn: func(ctx context.Context, req llm.Request, onEvent func(llm.StreamEvent)) (llm.Response, error) {
			close(started)
			select {
			case <-release:
			case <-ctx.Done():
				return llm.Response{}, ctx.Err()
			}
			return llm.Response{
				Message: llm.Message{Role: llm.RoleAssistant, Content: "done"},
			}, nil
		},
	}

	srv, ts, sessStore := newTestGUIServer(t, prov)
	client := ts.Client()

	otherSess, err := sessStore.Create("stub", "stub-model", "Other", "", "")
	if err != nil {
		t.Fatalf("sessStore.Create: %v", err)
	}

	// Start a streaming chat turn.
	chatBody, _ := json.Marshal(map[string]string{"message": "hold stream open"})
	req, _ := http.NewRequest(http.MethodPost, ts.URL+"/api/chat", bytes.NewReader(chatBody))
	req.Header.Set("X-Spindle-Token", srv.authToken)
	req.Header.Set("Content-Type", "application/json; charset=utf-8")
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("POST /api/chat: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusAccepted {
		t.Fatalf("POST /api/chat = %d, want 202", resp.StatusCode)
	}

	select {
	case <-started:
	case <-time.After(2 * time.Second):
		t.Fatalf("timed out waiting for stream to start")
	}

	// Creating a new session mid-stream must return 409 Conflict.
	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/api/sessions", nil)
	req.Header.Set("X-Spindle-Token", srv.authToken)
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("POST /api/sessions: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("mid-stream POST /api/sessions = %d, want 409", resp.StatusCode)
	}

	// Selecting another session mid-stream must return 409 Conflict.
	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/api/sessions/"+otherSess.Meta().ID+"/select", nil)
	req.Header.Set("X-Spindle-Token", srv.authToken)
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("POST /api/sessions/{id}/select: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusConflict {
		t.Fatalf("mid-stream POST /api/sessions/{id}/select = %d, want 409", resp.StatusCode)
	}

	// Finish stream, then verify session switch succeeds.
	close(release)
	waitForIdle(t, srv)

	req, _ = http.NewRequest(http.MethodPost, ts.URL+"/api/sessions/"+otherSess.Meta().ID+"/select", nil)
	req.Header.Set("X-Spindle-Token", srv.authToken)
	resp, err = client.Do(req)
	if err != nil {
		t.Fatalf("post-stream POST /api/sessions/{id}/select: %v", err)
	}
	resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("post-stream POST /api/sessions/{id}/select = %d, want 200", resp.StatusCode)
	}
}
