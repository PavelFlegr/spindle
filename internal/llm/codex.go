package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// CodexClient streams responses from the ChatGPT/OpenAI Codex Responses API
// (https://chatgpt.com/backend-api/codex/responses) using a ChatGPT OAuth token.
type CodexClient struct {
	BaseURL     string
	APIKey      string
	Headers     map[string]string
	TokenSource func(ctx context.Context) (string, error)
	HTTP        *http.Client
}

func NewCodexClient(baseURL, apiKey string) *CodexClient {
	if baseURL == "" {
		baseURL = "https://chatgpt.com/backend-api"
	}
	return &CodexClient{
		BaseURL: strings.TrimRight(baseURL, "/"),
		APIKey:  apiKey,
		HTTP:    newStreamHTTPClient(),
	}
}

func (c *CodexClient) Name() string { return "openai-codex" }

type codexReasoning struct {
	Effort  string `json:"effort,omitempty"`
	Summary string `json:"summary,omitempty"`
}

type codexRequest struct {
	Model             string          `json:"model"`
	Instructions      string          `json:"instructions"`
	Input             []any           `json:"input"`
	Tools             []codexTool     `json:"tools,omitempty"`
	ToolChoice        string          `json:"tool_choice,omitempty"`
	ParallelToolCalls bool            `json:"parallel_tool_calls,omitempty"`
	Reasoning         *codexReasoning `json:"reasoning,omitempty"`
	Include           []string        `json:"include,omitempty"`
	Store             bool            `json:"store"`
	Stream            bool            `json:"stream"`
}

type codexTool struct {
	Type        string         `json:"type"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	Parameters  map[string]any `json:"parameters"`
}

func (c *CodexClient) Stream(ctx context.Context, req Request, onEvent func(StreamEvent)) (Response, error) {
	tok := c.APIKey
	if c.TokenSource != nil {
		var err error
		tok, err = c.TokenSource(ctx)
		if err != nil {
			return Response{}, fmt.Errorf("openai-codex auth: %w", err)
		}
	}
	if tok == "" {
		return Response{}, fmt.Errorf("openai-codex: not signed in (open Settings → OpenAI Codex → Sign in with ChatGPT)")
	}

	instructions := req.System
	if strings.TrimSpace(instructions) == "" {
		instructions = "You are a helpful coding assistant."
	}

	payload := codexRequest{
		Model:             req.Model,
		Instructions:      instructions,
		Input:             toCodexInput(req.Messages),
		Tools:             toCodexTools(req.Tools),
		ToolChoice:        "auto",
		ParallelToolCalls: true,
		Reasoning: &codexReasoning{
			Effort:  "medium",
			Summary: "detailed",
		},
		Include: []string{"reasoning.encrypted_content"},
		Store:   false,
		Stream:  true,
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return Response{}, fmt.Errorf("openai-codex: marshal request: %w", err)
	}

	endpoint := c.BaseURL
	if !strings.HasSuffix(endpoint, "/codex/responses") {
		endpoint += "/codex/responses"
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return Response{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	httpReq.Header.Set("Accept", "text/event-stream")
	httpReq.Header.Set("Authorization", "Bearer "+tok)
	httpReq.Header.Set("OpenAI-Beta", "responses=experimental")
	httpReq.Header.Set("originator", "spindle")
	if acctID := extractChatGPTAccountID(tok); acctID != "" {
		httpReq.Header.Set("chatgpt-account-id", acctID)
	}
	for k, v := range c.Headers {
		httpReq.Header.Set(k, v)
	}

	httpResp, err := c.HTTP.Do(httpReq)
	if err != nil {
		return Response{}, fmt.Errorf("openai-codex: request failed: %w", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(httpResp.Body, 4096))
		return Response{}, fmt.Errorf("openai-codex: HTTP %d: %s", httpResp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	streamBody := newIdleTimeoutReader(ctx, httpResp.Body, defaultStreamIdleTimeout)
	defer streamBody.Close()

	return parseCodexSSE(streamBody, onEvent)
}

func toCodexTools(tools []ToolSpec) []codexTool {
	out := make([]codexTool, 0, len(tools))
	for _, t := range tools {
		out = append(out, codexTool{
			Type:        "function",
			Name:        t.Name,
			Description: t.Description,
			Parameters:  t.Parameters,
		})
	}
	return out
}

func toCodexInput(msgs []Message) []any {
	out := make([]any, 0, len(msgs))
	for _, m := range msgs {
		switch m.Role {
		case RoleUser, RoleSystem:
			out = append(out, map[string]any{
				"type": "message",
				"role": "user",
				"content": []map[string]any{{
					"type": "input_text",
					"text": m.Content,
				}},
			})
		case RoleAssistant:
			if m.Content != "" {
				out = append(out, map[string]any{
					"type": "message",
					"role": "assistant",
					"content": []map[string]any{{
						"type": "output_text",
						"text": m.Content,
					}},
				})
			}
			for _, tc := range m.ToolCalls {
				out = append(out, map[string]any{
					"type":      "function_call",
					"call_id":   tc.ID,
					"name":      tc.Name,
					"arguments": string(tc.Arguments),
				})
			}
		case RoleTool:
			out = append(out, map[string]any{
				"type":    "function_call_output",
				"call_id": m.ToolCallID,
				"output":  m.Content,
			})
		}
	}
	return out
}

func parseCodexSSE(r io.Reader, onEvent func(StreamEvent)) (Response, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	var textBuf strings.Builder
	var thinkingBuf strings.Builder
	var usage Usage
	byItemID := make(map[string]*toolCallBuilder)
	var itemOrder []string
	completed := false

	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" || data == "[DONE]" {
			continue
		}

		var ev struct {
			Type   string `json:"type"`
			Delta  string `json:"delta"`
			ItemID string `json:"item_id"`
			Item   *struct {
				ID        string `json:"id"`
				Type      string `json:"type"`
				CallID    string `json:"call_id"`
				Name      string `json:"name"`
				Arguments string `json:"arguments"`
				Content []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"content"`
				Summary []struct {
					Type string `json:"type"`
					Text string `json:"text"`
				} `json:"summary"`
			} `json:"item"`
			Response *struct {
				IncompleteDetails *struct {
					Reason string `json:"reason"`
				} `json:"incomplete_details"`
				Error *struct {
					Message string `json:"message"`
				} `json:"error"`
				Usage *struct {
					InputTokens        int `json:"input_tokens"`
					OutputTokens       int `json:"output_tokens"`
					InputTokensDetails *struct {
						CachedTokens int `json:"cached_tokens"`
					} `json:"input_tokens_details"`
				} `json:"usage"`
			} `json:"response"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			continue
		}

		switch ev.Type {
		case "error", "response.failed":
			msg := ""
			if ev.Error != nil && ev.Error.Message != "" {
				msg = ev.Error.Message
			} else if ev.Response != nil && ev.Response.Error != nil && ev.Response.Error.Message != "" {
				msg = ev.Response.Error.Message
			}
			if msg == "" {
				msg = ev.Type
			}
			return Response{}, fmt.Errorf("openai-codex stream error: %s", msg)
		case "response.incomplete":
			reason := "incomplete response"
			if ev.Response != nil && ev.Response.IncompleteDetails != nil && ev.Response.IncompleteDetails.Reason != "" {
				reason = ev.Response.IncompleteDetails.Reason
			}
			return Response{}, fmt.Errorf("openai-codex stream incomplete: %s", reason)
		case "response.reasoning_summary_part.added":
			if thinkingBuf.Len() > 0 {
				thinkingBuf.WriteString("\n\n")
				if onEvent != nil {
					onEvent(StreamEvent{ThinkingDelta: "\n\n"})
				}
			}
		case "response.reasoning_summary_text.delta", "response.reasoning_text.delta":
			if ev.Delta != "" {
				thinkingBuf.WriteString(ev.Delta)
				if onEvent != nil {
					onEvent(StreamEvent{ThinkingDelta: ev.Delta})
				}
			}
		case "response.output_text.delta":
			if ev.Delta != "" {
				textBuf.WriteString(ev.Delta)
				if onEvent != nil {
					onEvent(StreamEvent{TextDelta: ev.Delta})
				}
			}
		case "response.output_item.added":
			if ev.Item != nil && ev.Item.Type == "function_call" {
				key := ev.Item.ID
				if key == "" {
					key = ev.Item.CallID
				}
				if _, exists := byItemID[key]; !exists {
					byItemID[key] = &toolCallBuilder{
						id:   ev.Item.CallID,
						name: ev.Item.Name,
					}
					itemOrder = append(itemOrder, key)
				}
			}
		case "response.function_call_arguments.delta":
			if b, ok := byItemID[ev.ItemID]; ok {
				b.args.WriteString(ev.Delta)
			}
		case "response.output_item.done":
			if ev.Item != nil && ev.Item.Type == "reasoning" && thinkingBuf.Len() == 0 {
				for i, part := range ev.Item.Summary {
					if part.Text == "" {
						continue
					}
					if i > 0 && thinkingBuf.Len() > 0 {
						thinkingBuf.WriteString("\n\n")
					}
					thinkingBuf.WriteString(part.Text)
					if onEvent != nil {
						onEvent(StreamEvent{ThinkingDelta: part.Text})
					}
				}
			}
			if ev.Item != nil && ev.Item.Type == "message" && textBuf.Len() == 0 {
				for _, part := range ev.Item.Content {
					if part.Text != "" {
						textBuf.WriteString(part.Text)
						if onEvent != nil {
							onEvent(StreamEvent{TextDelta: part.Text})
						}
					}
				}
			}
			if ev.Item != nil && ev.Item.Type == "function_call" {
				key := ev.Item.ID
				if key == "" {
					key = ev.Item.CallID
				}
				b, exists := byItemID[key]
				if !exists {
					b = &toolCallBuilder{}
					byItemID[key] = b
					itemOrder = append(itemOrder, key)
				}
				if ev.Item.CallID != "" {
					b.id = ev.Item.CallID
				}
				if ev.Item.Name != "" {
					b.name = ev.Item.Name
				}
				if ev.Item.Arguments != "" && b.args.Len() == 0 {
					b.args.WriteString(ev.Item.Arguments)
				}
			}
		case "response.completed":
			completed = true
			if ev.Response != nil && ev.Response.Usage != nil {
				u := ev.Response.Usage
				usage.InputTokens = u.InputTokens
				usage.PromptTokens = u.InputTokens
				usage.OutputTokens = u.OutputTokens
				if u.InputTokensDetails != nil {
					usage.CacheReadTokens = u.InputTokensDetails.CachedTokens
				}
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return Response{}, fmt.Errorf("openai-codex: read stream: %w", err)
	}
	if !completed {
		return Response{}, fmt.Errorf("openai-codex: stream ended before response.completed")
	}

	msg := Message{
		Role:     RoleAssistant,
		Content:  textBuf.String(),
		Thinking: strings.TrimSpace(thinkingBuf.String()),
	}
	for _, key := range itemOrder {
		b := byItemID[key]
		raw := strings.TrimSpace(b.args.String())
		if raw == "" {
			raw = "{}"
		}
		msg.ToolCalls = append(msg.ToolCalls, ToolCall{
			ID:        b.id,
			Name:      b.name,
			Arguments: json.RawMessage(raw),
		})
	}
	if onEvent != nil {
		u := usage
		onEvent(StreamEvent{Usage: &u})
	}
	return Response{Message: msg, Usage: usage}, nil
}

// extractChatGPTAccountID decodes the JWT payload to extract chatgpt_account_id
// from the "https://api.openai.com/auth" claim (required by the Codex backend).
func extractChatGPTAccountID(jwt string) string {
	parts := strings.Split(jwt, ".")
	if len(parts) != 3 {
		return ""
	}
	raw, err := base64.RawURLEncoding.DecodeString(parts[1])
	if err != nil {
		return ""
	}
	var payload map[string]any
	if err := json.Unmarshal(raw, &payload); err != nil {
		return ""
	}
	authClaim, ok := payload["https://api.openai.com/auth"].(map[string]any)
	if !ok {
		return ""
	}
	acct, _ := authClaim["chatgpt_account_id"].(string)
	return acct
}
