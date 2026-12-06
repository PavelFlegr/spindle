package llm

import (
	"context"
	"fmt"
	"sync"
	"time"

	"github.com/PavelFlegr/spindle/internal/config"
	"github.com/PavelFlegr/spindle/internal/oauth"
)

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
			now := time.Now().Unix()
			if cur.OAuthAccessToken != "" && (cur.OAuthExpiresAt == 0 || cur.OAuthExpiresAt-60 > now) {
				return cur.OAuthAccessToken, nil
			}
			if cur.OAuthRefreshToken == "" {
				if cur.OAuthAccessToken != "" {
					return cur.OAuthAccessToken, nil
				}
				return "", fmt.Errorf("provider %q is not signed in via OAuth (open Settings to sign in)", cur.ID)
			}
			tok, err := oauth.RefreshToken(ctx, cur)
			if err != nil {
				return "", err
			}
			cur.OAuthAccessToken = tok.AccessToken
			if tok.RefreshToken != "" {
				cur.OAuthRefreshToken = tok.RefreshToken
			}
			if tok.ExpiresIn > 0 {
				cur.OAuthExpiresAt = time.Now().Unix() + tok.ExpiresIn
			}
			// Persist refreshed token back to config.json if possible.
			if loaded, err := config.Load(); err == nil {
				loaded.UpsertProvider(cur)
				_ = loaded.Save()
			}
			return cur.OAuthAccessToken, nil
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
