package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"strings"
)

// AnthropicClient streams responses from the Anthropic Messages API.
type AnthropicClient struct {
	BaseURL     string
	APIKey      string
	UseBearer   bool
	Headers     map[string]string
	TokenSource func(ctx context.Context) (string, error)
	HTTP        *http.Client
}

func NewAnthropicClient(baseURL, apiKey string) *AnthropicClient {
	if baseURL == "" {
		baseURL = "https://api.anthropic.com"
	}
	return &AnthropicClient{
		BaseURL: strings.TrimRight(baseURL, "/"),
		APIKey:  apiKey,
		HTTP:    newStreamHTTPClient(),
	}
}

func (c *AnthropicClient) Name() string { return "anthropic" }

type cacheControl struct {
	Type string `json:"type"`
}

type anthropicRequest struct {
	Model     string             `json:"model"`
	MaxTokens int                `json:"max_tokens"`
	System    []anthropicBlock   `json:"system,omitempty"`
	Messages  []anthropicMessage `json:"messages"`
	Tools     []anthropicTool    `json:"tools,omitempty"`
	Stream    bool               `json:"stream"`
}

type anthropicMessage struct {
	Role    string `json:"role"`
	Content any    `json:"content"`
}

type anthropicBlock struct {
	Type         string        `json:"type"`
	Text         string        `json:"text,omitempty"`
	ID           string        `json:"id,omitempty"`
	Name         string        `json:"name,omitempty"`
	Input        any           `json:"input,omitempty"`
	ToolUseID    string        `json:"tool_use_id,omitempty"`
	Content      string        `json:"content,omitempty"`
	IsError      bool          `json:"is_error,omitempty"`
	CacheControl *cacheControl `json:"cache_control,omitempty"`
}

type anthropicTool struct {
	Name         string         `json:"name"`
	Description  string         `json:"description,omitempty"`
	InputSchema  map[string]any `json:"input_schema"`
	CacheControl *cacheControl  `json:"cache_control,omitempty"`
}

func (c *AnthropicClient) Stream(ctx context.Context, req Request, onEvent func(StreamEvent)) (Response, error) {
	tok := c.APIKey
	if c.TokenSource != nil {
		if t, err := c.TokenSource(ctx); err != nil {
			return Response{}, fmt.Errorf("anthropic auth: %w", err)
		} else if t != "" {
			tok = t
		}
	}
	if tok == "" {
		return Response{}, fmt.Errorf("anthropic: missing API key or OAuth token")
	}
	maxTokens := req.MaxTokens
	if maxTokens <= 0 {
		maxTokens = 8192
	}

	var sysBlocks []anthropicBlock
	if req.System != "" {
		sysBlocks = []anthropicBlock{{
			Type:         "text",
			Text:         req.System,
			CacheControl: &cacheControl{Type: "ephemeral"},
		}}
	}

	payload := anthropicRequest{
		Model:     req.Model,
		MaxTokens: maxTokens,
		System:    sysBlocks,
		Messages:  toAnthropicMessages(req.Messages),
		Tools:     toAnthropicTools(req.Tools),
		Stream:    true,
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return Response{}, fmt.Errorf("anthropic: marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/v1/messages", bytes.NewReader(body))
	if err != nil {
		return Response{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	for k, v := range c.Headers {
		httpReq.Header.Set(k, v)
	}
	if c.UseBearer {
		httpReq.Header.Set("Authorization", "Bearer "+tok)
	} else {
		httpReq.Header.Set("x-api-key", tok)
	}
	httpReq.Header.Set("anthropic-version", "2023-06-01")

	httpResp, err := c.HTTP.Do(httpReq)
	if err != nil {
		return Response{}, fmt.Errorf("anthropic: request failed: %w", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(httpResp.Body, 4096))
		return Response{}, fmt.Errorf("anthropic: HTTP %d: %s", httpResp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	streamBody := newIdleTimeoutReader(ctx, httpResp.Body, defaultStreamIdleTimeout)
	defer streamBody.Close()

	return parseAnthropicSSE(streamBody, onEvent)
}

func toAnthropicTools(tools []ToolSpec) []anthropicTool {
	out := make([]anthropicTool, 0, len(tools))
	for i, t := range tools {
		at := anthropicTool{
			Name:        t.Name,
			Description: t.Description,
			InputSchema: t.Parameters,
		}
		// Mark the last tool definition as a cache breakpoint so tools + system stay cached.
		if i == len(tools)-1 {
			at.CacheControl = &cacheControl{Type: "ephemeral"}
		}
		out = append(out, at)
	}
	return out
}

// toAnthropicMessages converts harness messages into Anthropic's alternating user/assistant format.
func toAnthropicMessages(msgs []Message) []anthropicMessage {
	var out []anthropicMessage
	for i := 0; i < len(msgs); i++ {
		m := msgs[i]
		switch m.Role {
		case RoleSystem:
			// Notice/compaction system messages inside the transcript become user-side context blocks.
			appendAnthropicUserBlock(&out, anthropicBlock{Type: "text", Text: m.Content})
		case RoleUser:
			appendAnthropicUserBlock(&out, anthropicBlock{Type: "text", Text: m.Content})
		case RoleTool:
			appendAnthropicUserBlock(&out, anthropicBlock{
				Type:      "tool_result",
				ToolUseID: m.ToolCallID,
				Content:   m.Content,
				IsError:   m.IsError,
			})
		case RoleAssistant:
			var blocks []anthropicBlock
			if m.Content != "" {
				blocks = append(blocks, anthropicBlock{Type: "text", Text: m.Content})
			}
			for _, tc := range m.ToolCalls {
				var inputObj any = map[string]any{}
				if len(tc.Arguments) > 0 {
					_ = json.Unmarshal(tc.Arguments, &inputObj)
				}
				blocks = append(blocks, anthropicBlock{
					Type:  "tool_use",
					ID:    tc.ID,
					Name:  tc.Name,
					Input: inputObj,
				})
			}
			if len(blocks) == 0 {
				blocks = append(blocks, anthropicBlock{Type: "text", Text: ""})
			}
			out = append(out, anthropicMessage{Role: "assistant", Content: blocks})
		}
	}
	// Place a rolling cache breakpoint on the final message block so multi-turn conversations
	// and forked subagents hit Anthropic's prompt cache on the entire shared prefix.
	if len(out) > 0 {
		if blocks, ok := out[len(out)-1].Content.([]anthropicBlock); ok && len(blocks) > 0 {
			blocks[len(blocks)-1].CacheControl = &cacheControl{Type: "ephemeral"}
			out[len(out)-1].Content = blocks
		}
	}
	return out
}

func appendAnthropicUserBlock(out *[]anthropicMessage, block anthropicBlock) {
	if len(*out) > 0 && (*out)[len(*out)-1].Role == "user" {
		if existing, ok := (*out)[len(*out)-1].Content.([]anthropicBlock); ok {
			(*out)[len(*out)-1].Content = append(existing, block)
			return
		}
	}
	*out = append(*out, anthropicMessage{
		Role:    "user",
		Content: []anthropicBlock{block},
	})
}

type toolCallBuilder struct {
	id   string
	name string
	args strings.Builder
}

func parseAnthropicSSE(r io.Reader, onEvent func(StreamEvent)) (Response, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	var textBuf strings.Builder
	var thinkingBuf strings.Builder
	var usage Usage
	builders := make(map[int]*toolCallBuilder)
	var toolOrder []int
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
			Type         string `json:"type"`
			Index        int    `json:"index"`
			Message      *struct {
				Usage Usage `json:"usage"`
			} `json:"message"`
			ContentBlock *struct {
				Type string `json:"type"`
				ID   string `json:"id"`
				Name string `json:"name"`
			} `json:"content_block"`
			Delta *struct {
				Type        string `json:"type"`
				Text        string `json:"text"`
				Thinking    string `json:"thinking"`
				PartialJSON string `json:"partial_json"`
				StopReason  string `json:"stop_reason"`
			} `json:"delta"`
			Usage *Usage `json:"usage"`
			Error *struct {
				Type    string `json:"type"`
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &ev); err != nil {
			continue
		}

		switch ev.Type {
		case "error":
			if ev.Error != nil {
				return Response{}, fmt.Errorf("anthropic stream error (%s): %s", ev.Error.Type, ev.Error.Message)
			}
			return Response{}, fmt.Errorf("anthropic stream error")
		case "message_start":
			if ev.Message != nil {
				usage.InputTokens += ev.Message.Usage.InputTokens
				usage.CacheWriteTokens += ev.Message.Usage.CacheWriteTokens
				usage.CacheReadTokens += ev.Message.Usage.CacheReadTokens
				usage.PromptTokens = usage.InputTokens + usage.CacheWriteTokens + usage.CacheReadTokens
			}
		case "content_block_start":
			if ev.ContentBlock != nil && ev.ContentBlock.Type == "tool_use" {
				builders[ev.Index] = &toolCallBuilder{
					id:   ev.ContentBlock.ID,
					name: ev.ContentBlock.Name,
				}
				toolOrder = append(toolOrder, ev.Index)
			}
		case "content_block_delta":
			if ev.Delta == nil {
				continue
			}
			switch ev.Delta.Type {
			case "thinking_delta":
				if ev.Delta.Thinking != "" {
					thinkingBuf.WriteString(ev.Delta.Thinking)
					if onEvent != nil {
						onEvent(StreamEvent{ThinkingDelta: ev.Delta.Thinking})
					}
				}
			case "text_delta":
				textBuf.WriteString(ev.Delta.Text)
				if onEvent != nil && ev.Delta.Text != "" {
					onEvent(StreamEvent{TextDelta: ev.Delta.Text})
				}
			case "input_json_delta":
				if b, ok := builders[ev.Index]; ok {
					b.args.WriteString(ev.Delta.PartialJSON)
				}
			}
		case "message_delta":
			if ev.Delta != nil && ev.Delta.StopReason != "" {
				completed = true
			}
			if ev.Usage != nil {
				usage.OutputTokens = ev.Usage.OutputTokens
			}
		case "message_stop":
			completed = true
		}
	}

	if err := scanner.Err(); err != nil {
		return Response{}, fmt.Errorf("anthropic: read stream: %w", err)
	}
	if !completed {
		return Response{}, fmt.Errorf("anthropic: stream ended before completion")
	}

	msg := Message{
		Role:     RoleAssistant,
		Content:  textBuf.String(),
		Thinking: strings.TrimSpace(thinkingBuf.String()),
	}
	for _, idx := range toolOrder {
		b := builders[idx]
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
