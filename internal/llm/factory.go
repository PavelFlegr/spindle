package llm

import (
	"fmt"

	"github.com/PavelFlegr/spindle/internal/config"
)

// NewProvider constructs the configured LLM provider.
func NewProvider(cfg config.Config) (Provider, error) {
	switch cfg.Provider {
	case "anthropic":
		return NewAnthropicClient(cfg.BaseURL, cfg.APIKey), nil
	case "openai":
		return NewOpenAIClient(cfg.BaseURL, cfg.APIKey), nil
	default:
		return nil, fmt.Errorf("unsupported provider %q (expected anthropic or openai)", cfg.Provider)
	}
}
