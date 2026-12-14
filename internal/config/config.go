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

// ProviderConfig describes a dynamically registered LLM provider endpoint.
type ProviderConfig struct {
	ID         string            `json:"id"`
	Name       string            `json:"name"`
	Protocol   string            `json:"protocol"` // "anthropic" or "openai"
	BaseURL    string            `json:"base_url,omitempty"`
	AuthType   string            `json:"auth_type,omitempty"` // "api_key" (default), "oauth", or "none"
	APIKey     string            `json:"api_key,omitempty"`
	APIKeyEnv  string            `json:"api_key_env,omitempty"`
	Headers       map[string]string `json:"headers,omitempty"`
	Models        []string          `json:"models,omitempty"`
	ModelContexts map[string]int    `json:"model_contexts,omitempty"` // advertised max context window per model ID
	AutoDetect    bool              `json:"auto_detect,omitempty"`

	// OAuth 2.0 PKCE fields (used when AuthType == "oauth").
	OAuthAuthorizeURL string `json:"oauth_authorize_url,omitempty"`
	OAuthTokenURL     string `json:"oauth_token_url,omitempty"`
	OAuthRedirectURI  string `json:"oauth_redirect_uri,omitempty"`
	OAuthClientID     string `json:"oauth_client_id,omitempty"`
	OAuthScopes       string `json:"oauth_scopes,omitempty"`
	OAuthAccessToken  string `json:"oauth_access_token,omitempty"`
	OAuthRefreshToken string `json:"oauth_refresh_token,omitempty"`
	OAuthExpiresAt    int64  `json:"oauth_expires_at,omitempty"`
}

// HasAuth reports whether this provider is ready to authenticate (or needs no auth).
func (p ProviderConfig) HasAuth() bool {
	switch p.AuthType {
	case "none":
		return true
	case "oauth":
		return strings.TrimSpace(p.OAuthAccessToken) != "" || strings.TrimSpace(p.OAuthRefreshToken) != ""
	default:
		if strings.TrimSpace(p.APIKey) != "" {
			return true
		}
		if p.APIKeyEnv != "" && strings.TrimSpace(os.Getenv(p.APIKeyEnv)) != "" {
			return true
		}
		return false
	}
}

// EffectiveToken returns the API key or OAuth access token for this provider.
func (p ProviderConfig) EffectiveToken() string {
	switch p.AuthType {
	case "none":
		return ""
	case "oauth":
		return strings.TrimSpace(p.OAuthAccessToken)
	default:
		if k := strings.TrimSpace(p.APIKey); k != "" {
			return k
		}
		if p.APIKeyEnv != "" {
			return strings.TrimSpace(os.Getenv(p.APIKeyEnv))
		}
		return ""
	}
}

// OpenAICodexProvider returns the built-in one-click OpenAI Codex (ChatGPT OAuth) provider.
func OpenAICodexProvider() ProviderConfig {
	return ProviderConfig{
		ID:                "openai-codex",
		Name:              "OpenAI Codex (ChatGPT)",
		Protocol:          "openai-codex",
		BaseURL:           "https://chatgpt.com/backend-api",
		AuthType:          "oauth",
		AutoDetect:        true,
		OAuthAuthorizeURL: "https://auth.openai.com/oauth/authorize",
		OAuthTokenURL:     "https://auth.openai.com/oauth/token",
		OAuthRedirectURI:  "http://localhost:1455/auth/callback",
		OAuthClientID:     "app_EMoamEEZ73f0CkXaXp7hrann",
		OAuthScopes:       "openid profile email offline_access",
		Models: []string{
			"gpt-6.3-astra",
			"gpt-6.2-astra",
			"gpt-6.2-sol",
			"gpt-6.1-terra",
			"gpt-5.6-terra",
			"gpt-5.6-luna",
			"gpt-5.5",
			"gpt-5.4",
		},
		ModelContexts: map[string]int{
			"gpt-6.3-astra":       272000,
			"gpt-6.2-astra":       272000,
			"gpt-6.2-sol":         272000,
			"gpt-6.1-terra":       272000,
			"gpt-6-luna":          272000,
			"gpt-5.6-terra":       272000,
			"gpt-5.6-luna":        272000,
			"gpt-5.5":             272000,
			"gpt-5.4":             272000,
			"gpt-5.4-mini":        272000,
			"gpt-5.3-codex-spark": 128000,
		},
	}
}

// DefaultProviders returns the built-in starter providers.
func DefaultProviders() []ProviderConfig {
	return []ProviderConfig{
		OpenAICodexProvider(),
		{
			ID:        "anthropic",
			Name:      "Anthropic",
			Protocol:  "anthropic",
			BaseURL:   "https://api.anthropic.com",
			AuthType:  "api_key",
			APIKeyEnv: "ANTHROPIC_API_KEY",
			Models: []string{
				"claude-sonnet-4-20250514",
				"claude-opus-4-20250514",
				"claude-3-7-sonnet-latest",
				"claude-3-5-haiku-latest",
			},
		},
		{
			ID:        "openai",
			Name:      "OpenAI",
			Protocol:  "openai",
			BaseURL:   "https://api.openai.com/v1",
			AuthType:  "api_key",
			APIKeyEnv: "OPENAI_API_KEY",
			Models: []string{
				"gpt-4.1",
				"gpt-4.1-mini",
				"o3",
				"o4-mini",
			},
		},
		{
			ID:        "openrouter",
			Name:      "OpenRouter",
			Protocol:  "openai",
			BaseURL:   "https://openrouter.ai/api/v1",
			AuthType:  "api_key",
			APIKeyEnv: "OPENROUTER_API_KEY",
			Models: []string{
				"anthropic/claude-sonnet-4",
				"openai/gpt-4.1",
				"google/gemini-2.5-pro",
				"deepseek/deepseek-r1",
			},
		},
	}
}

// Config holds runtime settings for the agent harness.
type Config struct {
	HomeDir            string                     `json:"home_dir,omitempty"`
	WorkDir            string                     `json:"work_dir,omitempty"`
	Provider           string                     `json:"provider,omitempty"`
	Model              string                     `json:"model,omitempty"`
	BaseURL            string                     `json:"base_url,omitempty"`
	APIKey             string                     `json:"api_key,omitempty"`
	Providers          []ProviderConfig           `json:"providers,omitempty"`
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

// Clone returns a deep copy of the Config, including all provider slices/maps and MCP server configs.
func (c Config) Clone() Config {
	out := c
	if c.Providers != nil {
		out.Providers = make([]ProviderConfig, len(c.Providers))
		for i, p := range c.Providers {
			p.Models = cloneStringSlice(p.Models)
			p.Headers = cloneStringMap(p.Headers)
			if p.ModelContexts != nil {
				mc := make(map[string]int, len(p.ModelContexts))
				for k, v := range p.ModelContexts {
					mc[k] = v
				}
				p.ModelContexts = mc
			}
			out.Providers[i] = p
		}
	}
	if c.MCPServers != nil {
		out.MCPServers = make(map[string]MCPServerConfig, len(c.MCPServers))
		for name, s := range c.MCPServers {
			s.Args = cloneStringSlice(s.Args)
			s.Env = cloneStringMap(s.Env)
			s.Headers = cloneStringMap(s.Headers)
			out.MCPServers[name] = s
		}
	}
	return out
}

func cloneStringSlice(src []string) []string {
	if src == nil {
		return nil
	}
	dst := make([]string, len(src))
	copy(dst, src)
	return dst
}

func cloneStringMap(src map[string]string) map[string]string {
	if src == nil {
		return nil
	}
	dst := make(map[string]string, len(src))
	for k, v := range src {
		dst[k] = v
	}
	return dst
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

// FindProvider returns the registered provider matching id (case-insensitive).
func (c Config) FindProvider(id string) (ProviderConfig, bool) {
	want := strings.ToLower(strings.TrimSpace(id))
	for _, p := range c.Providers {
		if strings.ToLower(p.ID) == want {
			return p, true
		}
	}
	return ProviderConfig{}, false
}

// UpsertProvider adds or replaces a provider entry by ID.
func (c *Config) UpsertProvider(p ProviderConfig) {
	p.ID = strings.ToLower(strings.TrimSpace(p.ID))
	if p.Name == "" {
		p.Name = p.ID
	}
	if p.Protocol == "" {
		p.Protocol = "openai"
	}
	if p.Protocol == "openai-codex" {
		def := OpenAICodexProvider()
		p.AuthType = "oauth"
		if p.BaseURL == "" {
			p.BaseURL = def.BaseURL
		}
		if p.OAuthAuthorizeURL == "" {
			p.OAuthAuthorizeURL = def.OAuthAuthorizeURL
		}
		if p.OAuthTokenURL == "" {
			p.OAuthTokenURL = def.OAuthTokenURL
		}
		if p.OAuthRedirectURI == "" {
			p.OAuthRedirectURI = def.OAuthRedirectURI
		}
		if p.OAuthClientID == "" {
			p.OAuthClientID = def.OAuthClientID
		}
		if p.OAuthScopes == "" {
			p.OAuthScopes = def.OAuthScopes
		}
		if len(p.Models) == 0 {
			p.Models = def.Models
		}
	}
	if p.AuthType == "" {
		p.AuthType = "api_key"
	}
	for i := range c.Providers {
		if strings.ToLower(c.Providers[i].ID) == p.ID {
			c.Providers[i] = p
			return
		}
	}
	c.Providers = append(c.Providers, p)
}

// RemoveProvider deletes a provider by ID.
func (c *Config) RemoveProvider(id string) bool {
	want := strings.ToLower(strings.TrimSpace(id))
	for i := range c.Providers {
		if strings.ToLower(c.Providers[i].ID) == want {
			c.Providers = append(c.Providers[:i], c.Providers[i+1:]...)
			return true
		}
	}
	return false
}

// ApplyModelSpec parses either "<provider_id>/<model>" or a bare model name and updates Provider/Model.
func (c *Config) ApplyModelSpec(spec string) {
	spec = strings.TrimSpace(spec)
	if spec == "" {
		return
	}
	c.ensureProviders()
	if idx := strings.Index(spec, "/"); idx > 0 {
		prefix := strings.ToLower(spec[:idx])
		if _, ok := c.FindProvider(prefix); ok {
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
		if _, ok := c.FindProvider("anthropic"); ok && c.Provider == "" {
			c.Provider = "anthropic"
		}
	} else if c.Provider == "" {
		c.Provider = "openai"
	}
	c.ResolveDefaults()
}

// ActiveProvider returns the ProviderConfig for the currently selected provider.
func (c Config) ActiveProvider() ProviderConfig {
	if p, ok := c.FindProvider(c.Provider); ok {
		if c.BaseURL != "" {
			p.BaseURL = c.BaseURL
		}
		if c.APIKey != "" {
			p.APIKey = c.APIKey
		}
		return p
	}
	proto := "openai"
	if c.Provider == "anthropic" {
		proto = "anthropic"
	}
	return ProviderConfig{
		ID:       c.Provider,
		Name:     c.Provider,
		Protocol: proto,
		BaseURL:  c.BaseURL,
		AuthType: "api_key",
		APIKey:   c.APIKey,
	}
}

// EffectiveContextLimit returns the max context window (in tokens) for the
// active provider and model: provider-advertised limit first, then known model
// defaults, falling back to Config.ContextLimit (default 128000).
func (c Config) EffectiveContextLimit() int {
	if p, ok := c.FindProvider(c.Provider); ok && len(p.ModelContexts) > 0 {
		if n := p.ModelContexts[c.Model]; n > 0 {
			return n
		}
	}
	if n := inferModelContextLimit(c.Model); n > 0 {
		return n
	}
	if c.ContextLimit > 0 {
		return c.ContextLimit
	}
	return 128000
}

func inferModelContextLimit(model string) int {
	m := strings.ToLower(strings.TrimSpace(model))
	if idx := strings.LastIndex(m, "/"); idx >= 0 {
		m = m[idx+1:]
	}
	switch {
	case strings.HasPrefix(m, "claude-"):
		return 200000
	case strings.HasPrefix(m, "gpt-4.1"):
		return 1047576
	case strings.HasPrefix(m, "gpt-5.3-codex-spark"):
		return 128000
	case strings.HasPrefix(m, "gpt-5."), strings.HasPrefix(m, "gpt-6"):
		return 272000
	case strings.HasPrefix(m, "o3"), strings.HasPrefix(m, "o4-"):
		return 200000
	case strings.HasPrefix(m, "gemini-2.5"), strings.HasPrefix(m, "gemini-3"), strings.HasPrefix(m, "gemini-4"):
		return 1000000
	default:
		return 0
	}
}

// EffectiveCredentials returns the resolved (protocol, baseURL, token) for the active provider.
func (c Config) EffectiveCredentials() (protocol, baseURL, apiKey string) {
	p := c.ActiveProvider()
	protocol = p.Protocol
	if protocol == "" {
		protocol = "openai"
	}
	baseURL = p.BaseURL
	if baseURL == "" {
		switch protocol {
		case "anthropic":
			baseURL = firstNonEmpty(os.Getenv("ANTHROPIC_BASE_URL"), "https://api.anthropic.com")
		case "openai-codex":
			baseURL = "https://chatgpt.com/backend-api"
		default:
			baseURL = firstNonEmpty(os.Getenv("OPENAI_BASE_URL"), "https://api.openai.com/v1")
		}
	}
	apiKey = p.EffectiveToken()
	return protocol, baseURL, apiKey
}

func (c *Config) ensureProviders() {
	if len(c.Providers) == 0 {
		c.Providers = DefaultProviders()
	}
	// Migrate legacy top-level per-provider keys/URLs into provider entries.
	for i := range c.Providers {
		switch c.Providers[i].ID {
		case "anthropic":
			if c.AnthropicAPIKey != "" && c.Providers[i].APIKey == "" {
				c.Providers[i].APIKey = c.AnthropicAPIKey
			}
			if c.AnthropicBaseURL != "" {
				c.Providers[i].BaseURL = c.AnthropicBaseURL
			}
		case "openai":
			if c.OpenAIAPIKey != "" && c.Providers[i].APIKey == "" {
				c.Providers[i].APIKey = c.OpenAIAPIKey
			}
			if c.OpenAIBaseURL != "" {
				c.Providers[i].BaseURL = c.OpenAIBaseURL
			}
		case "openrouter":
			if c.OpenRouterAPIKey != "" && c.Providers[i].APIKey == "" {
				c.Providers[i].APIKey = c.OpenRouterAPIKey
			}
		}
	}
}

// ResolveDefaults infers provider, model, base URL, and API key from config/env when unset.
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

	c.ensureProviders()

	if c.Provider == "" {
		if strings.HasPrefix(strings.ToLower(c.Model), "claude") {
			c.Provider = "anthropic"
		} else {
			// Pick the first registered provider that has credentials configured.
			for _, p := range c.Providers {
				if p.HasAuth() {
					c.Provider = p.ID
					break
				}
			}
			if c.Provider == "" && len(c.Providers) > 0 {
				c.Provider = c.Providers[0].ID
			}
		}
	}

	if c.Model == "" {
		if p, ok := c.FindProvider(c.Provider); ok && len(p.Models) > 0 {
			c.Model = p.Models[0]
		} else if c.Provider == "anthropic" {
			c.Model = "claude-sonnet-4-20250514"
		} else {
			c.Model = "gpt-4.1"
		}
	}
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
	toSave := c
	toSave.HomeDir = ""
	toSave.APIKey = ""
	toSave.BaseURL = ""
	toSave.AnthropicAPIKey = ""
	toSave.AnthropicBaseURL = ""
	toSave.OpenAIAPIKey = ""
	toSave.OpenAIBaseURL = ""
	toSave.OpenRouterAPIKey = ""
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
