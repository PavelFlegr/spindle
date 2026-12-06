package llm

import (
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func TestCodexClientStreamsTextAndToolCall(t *testing.T) {
	claims, _ := json.Marshal(map[string]any{
		"https://api.openai.com/auth": map[string]any{
			"chatgpt_account_id": "acct_test_123",
		},
	})
	fakeJWT := "eyJhbGciOiJub25lIn0." + base64.RawURLEncoding.EncodeToString(claims) + ".sig"

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/codex/responses" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("chatgpt-account-id") != "acct_test_123" {
			http.Error(w, "missing chatgpt-account-id", http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "text/event-stream")
		fmt.Fprint(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Checking \"}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"response.output_item.added\",\"item\":{\"id\":\"item_1\",\"type\":\"function_call\",\"call_id\":\"call_9\",\"name\":\"codemode\"}}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"delta\":\"{\\\"code\\\":\\\"return 1\\\"}\"}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":500,\"output_tokens\":20,\"input_tokens_details\":{\"cached_tokens\":300}}}}\n\n")
	}))
	defer srv.Close()

	c := NewCodexClient(srv.URL, fakeJWT)
	var streamed strings.Builder
	resp, err := c.Stream(context.Background(), Request{
		Model:    "gpt-5.4",
		System:   "sys",
		Messages: []Message{{Role: RoleUser, Content: "hi"}},
	}, func(ev StreamEvent) {
		streamed.WriteString(ev.TextDelta)
	})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if streamed.String() != "Checking " || resp.Message.Content != "Checking " {
		t.Fatalf("unexpected text: %q", resp.Message.Content)
	}
	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].ID != "call_9" {
		t.Fatalf("unexpected tool calls: %+v", resp.Message.ToolCalls)
	}
	if resp.Usage.InputTokens != 500 || resp.Usage.CacheReadTokens != 300 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}
}
