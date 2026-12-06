package mcp

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"

	"github.com/PavelFlegr/spindle/internal/config"
)

func TestHTTPMCPServerLifecycle(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req rpcRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if req.Method == "notifications/initialized" {
			w.WriteHeader(http.StatusAccepted)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("Mcp-Session-Id", "sess-123")
		var result any
		switch req.Method {
		case "initialize":
			result = map[string]any{"protocolVersion": "2025-03-26", "capabilities": map[string]any{}}
		case "tools/list":
			result = map[string]any{
				"tools": []map[string]any{{
					"name":        "echo",
					"description": "Echo input text",
					"inputSchema": map[string]any{"type": "object"},
				}},
			}
		case "tools/call":
			p := req.Params.(map[string]any)
			args := p["arguments"].(map[string]any)
			result = map[string]any{
				"content": []map[string]any{{"type": "text", "text": "echo:" + args["msg"].(string)}},
			}
		}
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result":  result,
		})
	}))
	defer srv.Close()

	mgr := NewManager(map[string]config.MCPServerConfig{
		"demo": {URL: srv.URL},
	})
	defer mgr.Close()

	if len(mgr.Servers()) != 1 {
		t.Fatalf("expected 1 server, got %+v", mgr.Servers())
	}

	tools, err := mgr.ListTools(context.Background(), "demo")
	if err != nil {
		t.Fatalf("ListTools: %v", err)
	}
	if len(tools) != 1 || tools[0].Name != "echo" {
		t.Fatalf("unexpected tools: %+v", tools)
	}

	res, err := mgr.Call(context.Background(), "demo", "echo", map[string]any{"msg": "hello"})
	if err != nil {
		t.Fatalf("Call: %v", err)
	}
	if res.Text != "echo:hello" {
		t.Fatalf("expected echo:hello, got %+v", res)
	}
}
