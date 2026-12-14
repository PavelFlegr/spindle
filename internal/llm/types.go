package llm

import (
	"context"
	"encoding/json"
)

// Role identifies the speaker of a conversation message.
type Role string

const (
	RoleSystem    Role = "system"
	RoleUser      Role = "user"
	RoleAssistant Role = "assistant"
	RoleTool      Role = "tool"
)

// ToolCall represents a single model-initiated tool invocation.
type ToolCall struct {
	ID        string          `json:"id"`
	Name      string          `json:"name"`
	Arguments json.RawMessage `json:"arguments"`
}

// Message is the provider-agnostic conversation message stored in sessions and sent to LLMs.
type Message struct {
	Role       Role       `json:"role"`
	Content    string     `json:"content,omitempty"`
	Thinking   string     `json:"thinking,omitempty"`
	ToolCalls  []ToolCall `json:"tool_calls,omitempty"`
	ToolCallID string     `json:"tool_call_id,omitempty"`
	ToolName   string     `json:"tool_name,omitempty"`
	IsError    bool       `json:"is_error,omitempty"`
}

// ToolSpec defines a tool exposed to the LLM. In this harness, only the codemode tool is exposed.
type ToolSpec struct {
	Name        string         `json:"name"`
	Description string         `json:"description"`
	Parameters  map[string]any `json:"parameters"`
}

// Usage tracks token counts reported by the provider.
type Usage struct {
	// PromptTokens is the normalized total prompt token count (including cached tokens).
	PromptTokens     int `json:"prompt_tokens,omitempty"`
	InputTokens      int `json:"input_tokens,omitempty"`
	OutputTokens     int `json:"output_tokens,omitempty"`
	CacheWriteTokens int `json:"cache_creation_input_tokens,omitempty"`
	CacheReadTokens  int `json:"cache_read_input_tokens,omitempty"`
}

// TotalPromptTokens returns the normalized prompt token count, falling back to
// InputTokens + CacheWriteTokens + CacheReadTokens when PromptTokens is unset.
func (u Usage) TotalPromptTokens() int {
	if u.PromptTokens > 0 {
		return u.PromptTokens
	}
	return u.InputTokens + u.CacheWriteTokens + u.CacheReadTokens
}

// Request is a single streaming completion request.
type Request struct {
	Model     string
	System    string
	Messages  []Message
	Tools     []ToolSpec
	MaxTokens int
}

// StreamEvent is emitted incrementally while a provider streams a response.
type StreamEvent struct {
	TextDelta     string
	ThinkingDelta string
	Usage         *Usage
}

// Response is the assembled assistant message and usage returned when streaming completes.
type Response struct {
	Message Message
	Usage   Usage
}

// Provider is implemented by Anthropic and OpenAI-compatible clients.
type Provider interface {
	Name() string
	Stream(ctx context.Context, req Request, onEvent func(StreamEvent)) (Response, error)
}
