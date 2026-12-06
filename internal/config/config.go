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
	Provider           string                     `json:"provider,omitempty"` // "anthropic" or "openai"
	Model              string                     `json:"model,omitempty"`
	BaseURL            string                     `json:"base_url,omitempty"`
	APIKey             string                     `json:"api_key,omitempty"`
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
		if prefix == "anthropic" || prefix == "openai" {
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
	} else if c.Provider == "" {
		c.Provider = "openai"
	}
	c.ResolveDefaults()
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
		case os.Getenv("ANTHROPIC_API_KEY") != "":
			c.Provider = "anthropic"
		default:
			c.Provider = "openai"
		}
	}

	switch c.Provider {
	case "anthropic":
		if c.Model == "" {
			c.Model = "claude-sonnet-4-20250514"
		}
		if c.BaseURL == "" {
			if v := os.Getenv("ANTHROPIC_BASE_URL"); v != "" {
				c.BaseURL = v
			} else {
				c.BaseURL = "https://api.anthropic.com"
			}
		}
		if c.APIKey == "" {
			c.APIKey = os.Getenv("ANTHROPIC_API_KEY")
		}
	case "openai":
		if c.Model == "" {
			c.Model = "gpt-4.1"
		}
		if c.BaseURL == "" {
			switch {
			case os.Getenv("OPENAI_BASE_URL") != "":
				c.BaseURL = os.Getenv("OPENAI_BASE_URL")
			case os.Getenv("OPENAI_API_KEY") == "" && os.Getenv("OPENROUTER_API_KEY") != "":
				c.BaseURL = "https://openrouter.ai/api/v1"
			default:
				c.BaseURL = "https://api.openai.com/v1"
			}
		}
		if c.APIKey == "" {
			if v := os.Getenv("OPENAI_API_KEY"); v != "" {
				c.APIKey = v
			} else if v := os.Getenv("OPENROUTER_API_KEY"); v != "" {
				c.APIKey = v
			}
		}
	}
}

func (c Config) MemoriesDir() string {
	return filepath.Join(c.HomeDir, "memories")
}

func (c Config) SessionsDir() string {
	return filepath.Join(c.HomeDir, "sessions")
}
