package llm

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
)

// OpenAIClient streams responses from any OpenAI-compatible Chat Completions endpoint
// (OpenAI, OpenRouter, local vLLM, llama.cpp, OAuth endpoints, etc.).
type OpenAIClient struct {
	BaseURL     string
	APIKey      string
	Headers     map[string]string
	TokenSource func(ctx context.Context) (string, error)
	HTTP        *http.Client
}

func NewOpenAIClient(baseURL, apiKey string) *OpenAIClient {
	if baseURL == "" {
		baseURL = "https://api.openai.com/v1"
	}
	return &OpenAIClient{
		BaseURL: strings.TrimRight(baseURL, "/"),
		APIKey:  apiKey,
		HTTP:    newStreamHTTPClient(),
	}
}

func (c *OpenAIClient) Name() string { return "openai" }

type openAIRequest struct {
	Model         string          `json:"model"`
	Messages      []openAIMessage `json:"messages"`
	Tools         []openAITool    `json:"tools,omitempty"`
	MaxTokens     int             `json:"max_tokens,omitempty"`
	Stream        bool            `json:"stream"`
	StreamOptions *struct {
		IncludeUsage bool `json:"include_usage"`
	} `json:"stream_options,omitempty"`
}

type openAIMessage struct {
	Role       string           `json:"role"`
	Content    any              `json:"content"`
	ToolCalls  []openAIToolCall `json:"tool_calls,omitempty"`
	ToolCallID string           `json:"tool_call_id,omitempty"`
}

type openAIToolCall struct {
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type openAITool struct {
	Type     string `json:"type"`
	Function struct {
		Name        string         `json:"name"`
		Description string         `json:"description,omitempty"`
		Parameters  map[string]any `json:"parameters"`
	} `json:"function"`
}

func (c *OpenAIClient) Stream(ctx context.Context, req Request, onEvent func(StreamEvent)) (Response, error) {
	payload := openAIRequest{
		Model:     req.Model,
		Messages:  toOpenAIMessages(req.System, req.Messages),
		Tools:     toOpenAITools(req.Tools),
		MaxTokens: req.MaxTokens,
		Stream:    true,
		StreamOptions: &struct {
			IncludeUsage bool `json:"include_usage"`
		}{IncludeUsage: true},
	}

	body, err := json.Marshal(payload)
	if err != nil {
		return Response{}, fmt.Errorf("openai: marshal request: %w", err)
	}

	httpReq, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/chat/completions", bytes.NewReader(body))
	if err != nil {
		return Response{}, err
	}
	httpReq.Header.Set("Content-Type", "application/json")
	for k, v := range c.Headers {
		httpReq.Header.Set(k, v)
	}
	tok := c.APIKey
	if c.TokenSource != nil {
		if t, err := c.TokenSource(ctx); err != nil {
			return Response{}, fmt.Errorf("openai auth: %w", err)
		} else if t != "" {
			tok = t
		}
	}
	if tok != "" {
		httpReq.Header.Set("Authorization", "Bearer "+tok)
	}

	httpResp, err := c.HTTP.Do(httpReq)
	if err != nil {
		return Response{}, fmt.Errorf("openai: request failed: %w", err)
	}
	defer httpResp.Body.Close()

	if httpResp.StatusCode < 200 || httpResp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(httpResp.Body, 4096))
		return Response{}, fmt.Errorf("openai: HTTP %d: %s", httpResp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	streamBody := newIdleTimeoutReader(ctx, httpResp.Body, defaultStreamIdleTimeout)
	defer streamBody.Close()

	return parseOpenAISSE(streamBody, onEvent)
}

func toOpenAITools(tools []ToolSpec) []openAITool {
	out := make([]openAITool, 0, len(tools))
	for _, t := range tools {
		var ot openAITool
		ot.Type = "function"
		ot.Function.Name = t.Name
		ot.Function.Description = t.Description
		ot.Function.Parameters = t.Parameters
		out = append(out, ot)
	}
	return out
}

func toOpenAIMessages(system string, msgs []Message) []openAIMessage {
	out := make([]openAIMessage, 0, len(msgs)+1)
	if system != "" {
		out = append(out, openAIMessage{Role: "system", Content: system})
	}
	for _, m := range msgs {
		switch m.Role {
		case RoleSystem:
			out = append(out, openAIMessage{Role: "system", Content: m.Content})
		case RoleUser:
			out = append(out, openAIMessage{Role: "user", Content: m.Content})
		case RoleTool:
			out = append(out, openAIMessage{
				Role:       "tool",
				ToolCallID: m.ToolCallID,
				Content:    m.Content,
			})
		case RoleAssistant:
			om := openAIMessage{Role: "assistant"}
			if m.Content != "" {
				om.Content = m.Content
			}
			for _, tc := range m.ToolCalls {
				var otc openAIToolCall
				otc.ID = tc.ID
				otc.Type = "function"
				otc.Function.Name = tc.Name
				otc.Function.Arguments = string(tc.Arguments)
				om.ToolCalls = append(om.ToolCalls, otc)
			}
			out = append(out, om)
		}
	}
	return out
}

func parseOpenAISSE(r io.Reader, onEvent func(StreamEvent)) (Response, error) {
	scanner := bufio.NewScanner(r)
	scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)

	var textBuf strings.Builder
	var thinkingBuf strings.Builder
	var usage Usage
	builders := make(map[int]*toolCallBuilder)
	completed := false

	for scanner.Scan() {
		line := scanner.Text()
		if !strings.HasPrefix(line, "data:") {
			continue
		}
		data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
		if data == "" {
			continue
		}
		if data == "[DONE]" {
			completed = true
			continue
		}

		var chunk struct {
			Choices []struct {
				FinishReason string `json:"finish_reason"`
				Delta        struct {
					Content          string `json:"content"`
					ReasoningContent string `json:"reasoning_content"`
					Reasoning        string `json:"reasoning"`
					ToolCalls        []struct {
						Index    int    `json:"index"`
						ID       string `json:"id"`
						Function struct {
							Name      string `json:"name"`
							Arguments string `json:"arguments"`
						} `json:"function"`
					} `json:"tool_calls"`
				} `json:"delta"`
			} `json:"choices"`
			Usage *struct {
				PromptTokens        int `json:"prompt_tokens"`
				CompletionTokens    int `json:"completion_tokens"`
				PromptTokensDetails *struct {
					CachedTokens int `json:"cached_tokens"`
				} `json:"prompt_tokens_details"`
			} `json:"usage"`
			Error *struct {
				Message string `json:"message"`
			} `json:"error"`
		}
		if err := json.Unmarshal([]byte(data), &chunk); err != nil {
			continue
		}
		if chunk.Error != nil && chunk.Error.Message != "" {
			return Response{}, fmt.Errorf("openai stream error: %s", chunk.Error.Message)
		}
		if chunk.Usage != nil {
			usage.InputTokens = chunk.Usage.PromptTokens
			usage.PromptTokens = chunk.Usage.PromptTokens
			usage.OutputTokens = chunk.Usage.CompletionTokens
			if chunk.Usage.PromptTokensDetails != nil {
				usage.CacheReadTokens = chunk.Usage.PromptTokensDetails.CachedTokens
			}
		}
		if len(chunk.Choices) == 0 {
			continue
		}
		if chunk.Choices[0].FinishReason != "" {
			completed = true
		}
		delta := chunk.Choices[0].Delta
		reasonDelta := delta.ReasoningContent
		if reasonDelta == "" {
			reasonDelta = delta.Reasoning
		}
		if reasonDelta != "" {
			thinkingBuf.WriteString(reasonDelta)
			if onEvent != nil {
				onEvent(StreamEvent{ThinkingDelta: reasonDelta})
			}
		}
		if delta.Content != "" {
			textBuf.WriteString(delta.Content)
			if onEvent != nil {
				onEvent(StreamEvent{TextDelta: delta.Content})
			}
		}
		for _, tc := range delta.ToolCalls {
			b, ok := builders[tc.Index]
			if !ok {
				b = &toolCallBuilder{}
				builders[tc.Index] = b
			}
			if tc.ID != "" {
				b.id = tc.ID
			}
			if tc.Function.Name != "" {
				b.name = tc.Function.Name
			}
			if tc.Function.Arguments != "" {
				b.args.WriteString(tc.Function.Arguments)
			}
		}
	}

	if err := scanner.Err(); err != nil {
		return Response{}, fmt.Errorf("openai: read stream: %w", err)
	}
	if !completed {
		return Response{}, fmt.Errorf("openai: stream ended before completion")
	}

	msg := Message{
		Role:     RoleAssistant,
		Content:  textBuf.String(),
		Thinking: strings.TrimSpace(thinkingBuf.String()),
	}
	indices := make([]int, 0, len(builders))
	for idx := range builders {
		indices = append(indices, idx)
	}
	sort.Ints(indices)
	for _, idx := range indices {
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
