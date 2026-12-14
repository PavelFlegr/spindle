package mcp

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"os"
	"reflect"
	"strings"
	"testing"
	"time"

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

func TestHTTPMCPToolsListPaginationAndNotifyChecks(t *testing.T) {
	var notifyAccept string
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req rpcRequest
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		if req.Method == "notifications/initialized" {
			notifyAccept = r.Header.Get("Accept")
			w.WriteHeader(http.StatusAccepted)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		var result any
		switch req.Method {
		case "initialize":
			result = map[string]any{"protocolVersion": "2025-03-26", "capabilities": map[string]any{}}
		case "tools/list":
			cursor := ""
			if m, ok := req.Params.(map[string]any); ok {
				cursor, _ = m["cursor"].(string)
			}
			switch cursor {
			case "":
				result = map[string]any{
					"tools":      []map[string]any{{"name": "tool-a"}},
					"nextCursor": "page-2",
				}
			case "page-2":
				result = map[string]any{
					"tools":      []map[string]any{{"name": "tool-b"}},
					"nextCursor": "page-3",
				}
			case "page-3":
				result = map[string]any{
					"tools": []map[string]any{{"name": "tool-c"}},
				}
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
		"paged": {URL: srv.URL},
	})
	defer mgr.Close()

	tools, err := mgr.ListTools(context.Background(), "paged")
	if err != nil {
		t.Fatalf("ListTools: %v", err)
	}
	var names []string
	for _, tool := range tools {
		names = append(names, tool.Name)
	}
	want := []string{"tool-a", "tool-b", "tool-c"}
	if !reflect.DeepEqual(names, want) {
		t.Fatalf("got tools %v, want %v", names, want)
	}
	if !strings.Contains(notifyAccept, "application/json") || !strings.Contains(notifyAccept, "text/event-stream") {
		t.Fatalf("expected Accept header on notify, got %q", notifyAccept)
	}

	// Verify non-2xx on notifications/initialized fails the handshake cleanly.
	failSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		var req rpcRequest
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Method == "notifications/initialized" {
			http.Error(w, "notify rejected", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      req.ID,
			"result":  map[string]any{"protocolVersion": "2025-03-26"},
		})
	}))
	defer failSrv.Close()

	failMgr := NewManager(map[string]config.MCPServerConfig{
		"bad-notify": {URL: failSrv.URL},
	})
	defer failMgr.Close()
	if _, err := failMgr.ListTools(context.Background(), "bad-notify"); err == nil {
		t.Fatalf("expected error when notifications/initialized returns HTTP 400")
	}
}

func TestStdioCancelFollowedBySubsequentCall(t *testing.T) {
	mgr := NewManager(map[string]config.MCPServerConfig{
		"stdio-demo": {
			Command: os.Args[0],
			Args:    []string{"-test.run=TestHelperStdioMCPServer"},
			Env:     map[string]string{"GO_WANT_STDIO_MCP_HELPER": "1"},
		},
	})
	defer mgr.Close()

	// Cancel a slow call before the subprocess replies.
	slowCtx, cancel := context.WithTimeout(context.Background(), 60*time.Millisecond)
	defer cancel()
	_, err := mgr.Call(slowCtx, "stdio-demo", "slow", nil)
	if !errors.Is(err, context.DeadlineExceeded) {
		t.Fatalf("expected DeadlineExceeded from cancelled slow call, got %v", err)
	}

	// Subsequent call must succeed cleanly even while/after the slow reply arrives.
	fastCtx, cancelFast := context.WithTimeout(context.Background(), 2*time.Second)
	defer cancelFast()
	res, err := mgr.Call(fastCtx, "stdio-demo", "fast", map[string]any{"msg": "first"})
	if err != nil {
		t.Fatalf("fast call after cancellation failed: %v", err)
	}
	if res.Text != "fast:first" {
		t.Fatalf("unexpected fast result: %+v", res)
	}

	// Wait past the slow reply delay and verify another call still reads cleanly.
	time.Sleep(250 * time.Millisecond)
	res2, err := mgr.Call(fastCtx, "stdio-demo", "fast", map[string]any{"msg": "second"})
	if err != nil {
		t.Fatalf("second fast call failed: %v", err)
	}
	if res2.Text != "fast:second" {
		t.Fatalf("unexpected second fast result: %+v", res2)
	}
}

// TestHelperStdioMCPServer acts as a minimal stdio MCP server when invoked by TestStdioCancelFollowedBySubsequentCall.
func TestHelperStdioMCPServer(t *testing.T) {
	if os.Getenv("GO_WANT_STDIO_MCP_HELPER") != "1" {
		return
	}
	scanner := bufio.NewScanner(os.Stdin)
	enc := json.NewEncoder(os.Stdout)
	var writeMu = make(chan struct{}, 1)
	writeResp := func(id int64, result any) {
		writeMu <- struct{}{}
		_ = enc.Encode(map[string]any{
			"jsonrpc": "2.0",
			"id":      id,
			"result":  result,
		})
		<-writeMu
	}

	for scanner.Scan() {
		var req rpcRequest
		if err := json.Unmarshal(scanner.Bytes(), &req); err != nil {
			continue
		}
		if req.ID == 0 {
			continue
		}
		switch req.Method {
		case "initialize":
			writeResp(req.ID, map[string]any{"protocolVersion": "2025-03-26"})
		case "tools/call":
			params, _ := req.Params.(map[string]any)
			name, _ := params["name"].(string)
			args, _ := params["arguments"].(map[string]any)
			if name == "slow" {
				id := req.ID
				go func() {
					time.Sleep(200 * time.Millisecond)
					writeResp(id, map[string]any{
						"content": []map[string]any{{"type": "text", "text": "slow-done"}},
					})
				}()
				continue
			}
			msg, _ := args["msg"].(string)
			writeResp(req.ID, map[string]any{
				"content": []map[string]any{{"type": "text", "text": "fast:" + msg}},
			})
		}
	}
	os.Exit(0)
}
