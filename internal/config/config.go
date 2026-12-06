package config

import (
	"encoding/json"
	"errors"
	"os"
	"path/filepath"
	"strings"
)

// MCPServerConfig configures a single MCP server (either stdio command or HTTP URL).
type MCPServerConfig struct {
	Command string            `json:"command,omitempty"`
	Args    []string          `json:"args,omitempty"`
	Env     map[string]string `json:"env,omitempty"`
	URL     string            `json:"url,omitempty"`
	Headers map[string]string `json:"headers,omitempty"`
}

// Config holds runtime settings for the agent harness.
type Config struct {
	HomeDir            string                     `json:"home_dir,omitempty"`
	WorkDir            string                     `json:"work_dir,omitempty"`
	Provider           string                     `json:"provider,omitempty"` // "anthropic", "openai", or "openrouter"
	Model              string                     `json:"model,omitempty"`
	BaseURL            string                     `json:"base_url,omitempty"`
	APIKey             string                     `json:"api_key,omitempty"`
	AnthropicAPIKey    string                     `json:"anthropic_api_key,omitempty"`
	AnthropicBaseURL   string                     `json:"anthropic_base_url,omitempty"`
	OpenAIAPIKey       string                     `json:"openai_api_key,omitempty"`
	OpenAIBaseURL      string                     `json:"openai_base_url,omitempty"`
	OpenRouterAPIKey   string                     `json:"openrouter_api_key,omitempty"`
	MaxTokens          int                        `json:"max_tokens,omitempty"`
	ContextLimit       int                        `json:"context_limit,omitempty"`
	KeepRecentMessages int                        `json:"keep_recent_messages,omitempty"`
	MaxStepsPerTurn    int                        `json:"max_steps_per_turn,omitempty"`
	MCPServers         map[string]MCPServerConfig `json:"mcp_servers,omitempty"`
}

// DefaultHomeDir returns ~/.spindle unless SPINDLE_HOME is set.
func DefaultHomeDir() string {
	if v := strings.TrimSpace(os.Getenv("SPINDLE_HOME")); v != "" {
		return v
	}
	home, err := os.UserHomeDir()
	if err != nil {
		return ".spindle"
	}
	return filepath.Join(home, ".spindle")
}

// Load reads ~/.spindle/config.json (if present) and overlays environment variables and defaults.
func Load() (Config, error) {
	cfg := Config{
		HomeDir:            DefaultHomeDir(),
		MaxTokens:          8192,
		ContextLimit:       128000,
		KeepRecentMessages: 16,
		MaxStepsPerTurn:    40,
	}

	if wd, err := os.Getwd(); err == nil {
		cfg.WorkDir = wd
	}

	cfgPath := filepath.Join(cfg.HomeDir, "config.json")
	if data, err := os.ReadFile(cfgPath); err == nil {
		if err := json.Unmarshal(data, &cfg); err != nil {
			return cfg, err
		}
	} else if !errors.Is(err, os.ErrNotExist) {
		return cfg, err
	}

	// Environment overrides
	if v := os.Getenv("SPINDLE_PROVIDER"); v != "" {
		cfg.Provider = strings.ToLower(strings.TrimSpace(v))
	}
	if v := os.Getenv("SPINDLE_MODEL"); v != "" {
		cfg.Model = strings.TrimSpace(v)
	}
	if v := os.Getenv("SPINDLE_BASE_URL"); v != "" {
		cfg.BaseURL = strings.TrimSpace(v)
	}
	if v := os.Getenv("SPINDLE_API_KEY"); v != "" {
		cfg.APIKey = strings.TrimSpace(v)
	}

	cfg.ResolveDefaults()
	return cfg, nil
}

// ApplyModelSpec parses either "provider/model" or a bare model name and updates Provider/Model.
func (c *Config) ApplyModelSpec(spec string) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return
	}
	if idx := strings.Index(spec, "/"); idx > 0 {
		prefix := strings.ToLower(spec[:idx])
		if prefix == "anthropic" || prefix == "openai" || prefix == "openrouter" {
			c.Provider = prefix
			c.Model = spec[idx+1:]
			c.APIKey = ""
			c.BaseURL = ""
			c.ResolveDefaults()
			return
		}
	}
	c.Model = spec
	lower := strings.ToLower(spec)
	if strings.HasPrefix(lower, "claude") {
		c.Provider = "anthropic"
		c.APIKey = ""
		c.BaseURL = ""
	} else if c.Provider == "" {
		c.Provider = "openai"
	}
	c.ResolveDefaults()
}

// EffectiveCredentials returns the resolved (protocol, baseURL, apiKey) for the active provider.
func (c Config) EffectiveCredentials() (protocol, baseURL, apiKey string) {
	switch c.Provider {
	case "anthropic":
		base := firstNonEmpty(c.BaseURL, c.AnthropicBaseURL, os.Getenv("ANTHROPIC_BASE_URL"), "https://api.anthropic.com")
		key := firstNonEmpty(c.APIKey, c.AnthropicAPIKey, os.Getenv("ANTHROPIC_API_KEY"))
		return "anthropic", base, key
	case "openrouter":
		base := firstNonEmpty(c.BaseURL, "https://openrouter.ai/api/v1")
		key := firstNonEmpty(c.APIKey, c.OpenRouterAPIKey, os.Getenv("OPENROUTER_API_KEY"))
		return "openai", base, key
	default:
		base := firstNonEmpty(c.BaseURL, c.OpenAIBaseURL, os.Getenv("OPENAI_BASE_URL"))
		key := firstNonEmpty(c.APIKey, c.OpenAIAPIKey, os.Getenv("OPENAI_API_KEY"))
		if base == "" && key == "" && firstNonEmpty(c.OpenRouterAPIKey, os.Getenv("OPENROUTER_API_KEY")) != "" {
			base = "https://openrouter.ai/api/v1"
			key = firstNonEmpty(c.OpenRouterAPIKey, os.Getenv("OPENROUTER_API_KEY"))
		}
		if base == "" {
			base = "https://api.openai.com/v1"
		}
		return "openai", base, key
	}
}

// ResolveDefaults infers provider, model, base URL, and API key from environment when unset.
func (c *Config) ResolveDefaults() {
	if c.HomeDir == "" {
		c.HomeDir = DefaultHomeDir()
	}
	if c.MaxTokens <= 0 {
		c.MaxTokens = 8192
	}
	if c.ContextLimit <= 0 {
		c.ContextLimit = 128000
	}
	if c.KeepRecentMessages <= 0 {
		c.KeepRecentMessages = 16
	}
	if c.MaxStepsPerTurn <= 0 {
		c.MaxStepsPerTurn = 40
	}

	if c.Provider == "" {
		switch {
		case strings.HasPrefix(strings.ToLower(c.Model), "claude"):
			c.Provider = "anthropic"
		case firstNonEmpty(c.AnthropicAPIKey, os.Getenv("ANTHROPIC_API_KEY")) != "":
			c.Provider = "anthropic"
		case firstNonEmpty(c.OpenAIAPIKey, os.Getenv("OPENAI_API_KEY")) != "":
			c.Provider = "openai"
		case firstNonEmpty(c.OpenRouterAPIKey, os.Getenv("OPENROUTER_API_KEY")) != "":
			c.Provider = "openrouter"
		default:
			c.Provider = "openai"
		}
	}

	if c.Model == "" {
		switch c.Provider {
		case "anthropic":
			c.Model = "claude-sonnet-4-20250514"
		case "openrouter":
			c.Model = "anthropic/claude-sonnet-4"
		default:
			c.Model = "gpt-4.1"
		}
	}

	_, base, key := c.EffectiveCredentials()
	c.BaseURL = base
	c.APIKey = key
}

// Save writes persistent user settings to ~/.spindle/config.json (0600).
func (c Config) Save() error {
	home := c.HomeDir
	if home == "" {
		home = DefaultHomeDir()
	}
	if err := os.MkdirAll(home, 0o700); err != nil {
		return err
	}
	// Strip ephemeral resolved APIKey/BaseURL so per-provider fields & env vars stay clean.
	toSave := c
	toSave.HomeDir = ""
	toSave.APIKey = ""
	toSave.BaseURL = ""
	data, err := json.MarshalIndent(toSave, "", "  ")
	if err != nil {
		return err
	}
	data = append(data, '\n')
	path := filepath.Join(home, "config.json")
	tmp := path + ".tmp"
	if err := os.WriteFile(tmp, data, 0o600); err != nil {
		return err
	}
	return os.Rename(tmp, path)
}

func firstNonEmpty(vals ...string) string {
	for _, v := range vals {
		if s := strings.TrimSpace(v); s != "" {
			return s
		}
	}
	return ""
}

func (c Config) MemoriesDir() string {
	return filepath.Join(c.HomeDir, "memories")
}

func (c Config) SessionsDir() string {
	return filepath.Join(c.HomeDir, "sessions")
}
