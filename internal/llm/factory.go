package llm

import (
	"context"
	"fmt"
	"strings"
	"sync"
	"time"

	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/oauth"
)

var oauthPersistMu sync.Mutex

// ResolveProviderToken returns a valid bearer/API token for p, refreshing expired OAuth
// tokens and persisting updated credentials back to config.json without clobbering other fields.
func ResolveProviderToken(ctx context.Context, p *config.ProviderConfig) (string, error) {
	if p == nil {
		return "", fmt.Errorf("missing provider config")
	}
	if p.AuthType != "oauth" {
		return p.EffectiveToken(), nil
	}

	access := strings.TrimSpace(p.OAuthAccessToken)
	refresh := strings.TrimSpace(p.OAuthRefreshToken)
	now := time.Now().Unix()
	if access != "" && (p.OAuthExpiresAt == 0 || p.OAuthExpiresAt-60 > now) {
		return access, nil
	}
	if refresh == "" {
		if access != "" {
			return access, nil
		}
		return "", fmt.Errorf("provider %q is not signed in via OAuth (open Settings to sign in)", p.ID)
	}

	tok, err := oauth.RefreshToken(ctx, *p)
	if err != nil {
		return "", err
	}
	p.OAuthAccessToken = tok.AccessToken
	if tok.RefreshToken != "" {
		p.OAuthRefreshToken = tok.RefreshToken
	}
	if tok.ExpiresIn > 0 {
		p.OAuthExpiresAt = time.Now().Unix() + tok.ExpiresIn
	}
	persistRefreshedOAuthToken(*p)
	return p.OAuthAccessToken, nil
}

func persistRefreshedOAuthToken(updated config.ProviderConfig) {
	id := strings.ToLower(strings.TrimSpace(updated.ID))
	if id == "" {
		return
	}
	oauthPersistMu.Lock()
	defer oauthPersistMu.Unlock()

	loaded, err := config.Load()
	if err != nil {
		return
	}
	for i := range loaded.Providers {
		if strings.ToLower(strings.TrimSpace(loaded.Providers[i].ID)) == id {
			loaded.Providers[i].OAuthAccessToken = updated.OAuthAccessToken
			if updated.OAuthRefreshToken != "" {
				loaded.Providers[i].OAuthRefreshToken = updated.OAuthRefreshToken
			}
			loaded.Providers[i].OAuthExpiresAt = updated.OAuthExpiresAt
			_ = loaded.Save()
			return
		}
	}
}

// NewProvider constructs the configured LLM provider (supporting dynamic endpoints and OAuth refresh).
func NewProvider(cfg config.Config) (Provider, error) {
	p := cfg.ActiveProvider()
	protocol, baseURL, apiKey := cfg.EffectiveCredentials()

	var tokenSource func(ctx context.Context) (string, error)
	if p.AuthType == "oauth" {
		var mu sync.Mutex
		cur := p
		tokenSource = func(ctx context.Context) (string, error) {
			mu.Lock()
			defer mu.Unlock()
			return ResolveProviderToken(ctx, &cur)
		}
	}

	switch protocol {
	case "anthropic":
		c := NewAnthropicClient(baseURL, apiKey)
		c.Headers = p.Headers
		c.UseBearer = p.AuthType == "oauth"
		c.TokenSource = tokenSource
		return c, nil
	case "openai-codex":
		c := NewCodexClient(baseURL, apiKey)
		c.Headers = p.Headers
		c.TokenSource = tokenSource
		return c, nil
	case "openai":
		c := NewOpenAIClient(baseURL, apiKey)
		c.Headers = p.Headers
		c.TokenSource = tokenSource
		return c, nil
	default:
		return nil, fmt.Errorf("unsupported protocol %q for provider %q (expected anthropic, openai, or openai-codex)", protocol, p.ID)
	}
}
