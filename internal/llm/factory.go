package llm

import (
	"fmt"

	"github.com/PavelFlegr/spindle/internal/config"
)

// NewProvider constructs the configured LLM provider.
func NewProvider(cfg config.Config) (Provider, error) {
	protocol, baseURL, apiKey := cfg.EffectiveCredentials()
	switch protocol {
	case "anthropic":
		return NewAnthropicClient(baseURL, apiKey), nil
	case "openai":
		return NewOpenAIClient(baseURL, apiKey), nil
	default:
		return nil, fmt.Errorf("unsupported provider %q (expected anthropic, openai, or openrouter)", cfg.Provider)
	}
}
