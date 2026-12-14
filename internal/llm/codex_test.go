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
		fmt.Fprint(w, "data: {\"type\":\"response.reasoning_summary_text.delta\",\"delta\":\"Inspecting files first.\"}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"response.output_text.delta\",\"delta\":\"Checking \"}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"response.output_item.added\",\"item\":{\"id\":\"item_1\",\"type\":\"function_call\",\"call_id\":\"call_9\",\"name\":\"codemode\"}}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"response.function_call_arguments.delta\",\"item_id\":\"item_1\",\"delta\":\"{\\\"code\\\":\\\"return 1\\\"}\"}\n\n")
		fmt.Fprint(w, "data: {\"type\":\"response.completed\",\"response\":{\"usage\":{\"input_tokens\":500,\"output_tokens\":20,\"input_tokens_details\":{\"cached_tokens\":300}}}}\n\n")
	}))
	defer srv.Close()

	c := NewCodexClient(srv.URL, fakeJWT)
	var streamed strings.Builder
	var thinking strings.Builder
	resp, err := c.Stream(context.Background(), Request{
		Model:    "gpt-5.4",
		System:   "sys",
		Messages: []Message{{Role: RoleUser, Content: "hi"}},
	}, func(ev StreamEvent) {
		streamed.WriteString(ev.TextDelta)
		thinking.WriteString(ev.ThinkingDelta)
	})
	if err != nil {
		t.Fatalf("Stream: %v", err)
	}
	if thinking.String() != "Inspecting files first." || resp.Message.Thinking != "Inspecting files first." {
		t.Fatalf("unexpected thinking: streamed=%q msg=%q", thinking.String(), resp.Message.Thinking)
	}
	if streamed.String() != "Checking " || resp.Message.Content != "Checking " {
		t.Fatalf("unexpected text: %q", resp.Message.Content)
	}
	if len(resp.Message.ToolCalls) != 1 || resp.Message.ToolCalls[0].ID != "call_9" {
		t.Fatalf("unexpected tool calls: %+v", resp.Message.ToolCalls)
	}
	if resp.Usage.InputTokens != 500 || resp.Usage.CacheReadTokens != 300 || resp.Usage.PromptTokens != 500 || resp.Usage.TotalPromptTokens() != 500 {
		t.Fatalf("unexpected usage: %+v", resp.Usage)
	}
}

func TestCodexPromptTokensNotDoubleCountedWhenHeavilyCached(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"type":"response.output_text.delta","delta":"ok"}`,
		`data: {"type":"response.completed","response":{"usage":{"input_tokens":10000,"output_tokens":50,"input_tokens_details":{"cached_tokens":9500}}}}`,
		"",
	}, "\n")

	resp, err := parseCodexSSE(strings.NewReader(stream), nil)
	if err != nil {
		t.Fatalf("parseCodexSSE: %v", err)
	}
	if resp.Usage.PromptTokens != 10000 || resp.Usage.TotalPromptTokens() != 10000 {
		t.Fatalf("PromptTokens should equal input_tokens without double-counting cached_tokens, got %+v", resp.Usage)
	}
	if resp.Usage.CacheReadTokens != 9500 {
		t.Fatalf("expected CacheReadTokens=9500, got %+v", resp.Usage)
	}
}

func TestAnthropicPromptTokensIncludesCacheTokens(t *testing.T) {
	stream := strings.Join([]string{
		`data: {"type":"message_start","message":{"usage":{"input_tokens":200,"cache_creation_input_tokens":300,"cache_read_input_tokens":500}}}`,
		`data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}`,
		`data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":12}}`,
		`data: {"type":"message_stop"}`,
		"",
	}, "\n")

	resp, err := parseAnthropicSSE(strings.NewReader(stream), nil)
	if err != nil {
		t.Fatalf("parseAnthropicSSE: %v", err)
	}
	if resp.Usage.PromptTokens != 1000 || resp.Usage.TotalPromptTokens() != 1000 {
		t.Fatalf("expected Anthropic PromptTokens=1000, got %+v", resp.Usage)
	}
}

func TestSSEParsersRejectTruncatedAndFailedStreams(t *testing.T) {
	t.Run("codex truncated", func(t *testing.T) {
		stream := `data: {"type":"response.output_text.delta","delta":"partial"}` + "\n"
		if _, err := parseCodexSSE(strings.NewReader(stream), nil); err == nil {
			t.Fatalf("expected error for truncated codex stream")
		}
	})

	t.Run("codex response.failed nested error", func(t *testing.T) {
		stream := `data: {"type":"response.failed","response":{"error":{"message":"rate limit exceeded"}}}` + "\n"
		_, err := parseCodexSSE(strings.NewReader(stream), nil)
		if err == nil || !strings.Contains(err.Error(), "rate limit exceeded") {
			t.Fatalf("expected nested response.error.message, got %v", err)
		}
	})

	t.Run("codex response.incomplete", func(t *testing.T) {
		stream := `data: {"type":"response.incomplete","response":{"incomplete_details":{"reason":"max_output_tokens"}}}` + "\n"
		_, err := parseCodexSSE(strings.NewReader(stream), nil)
		if err == nil || !strings.Contains(err.Error(), "max_output_tokens") {
			t.Fatalf("expected incomplete error, got %v", err)
		}
	})

	t.Run("anthropic truncated", func(t *testing.T) {
		stream := `data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}` + "\n"
		if _, err := parseAnthropicSSE(strings.NewReader(stream), nil); err == nil {
			t.Fatalf("expected error for truncated anthropic stream")
		}
	})

	t.Run("openai truncated", func(t *testing.T) {
		stream := `data: {"choices":[{"delta":{"content":"partial"}}]}` + "\n"
		if _, err := parseOpenAISSE(strings.NewReader(stream), nil); err == nil {
			t.Fatalf("expected error for truncated openai stream")
		}
	})

	t.Run("openai finish_reason without DONE", func(t *testing.T) {
		stream := strings.Join([]string{
			`data: {"choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],"usage":{"prompt_tokens":400,"completion_tokens":10,"prompt_tokens_details":{"cached_tokens":300}}}`,
			"",
		}, "\n")
		resp, err := parseOpenAISSE(strings.NewReader(stream), nil)
		if err != nil {
			t.Fatalf("expected finish_reason to complete stream, got %v", err)
		}
		if resp.Usage.PromptTokens != 400 || resp.Usage.TotalPromptTokens() != 400 {
			t.Fatalf("expected PromptTokens=400 without double-counting cache, got %+v", resp.Usage)
		}
	})
}
