package oauth

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"net/url"
	"testing"
	"time"

	"github.com/PavelFlegr/spindle/internal/config"
)

func TestStartPKCEFlowAndRefresh(t *testing.T) {
	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if err := r.ParseForm(); err != nil {
			http.Error(w, err.Error(), http.StatusBadRequest)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		switch r.Form.Get("grant_type") {
		case "authorization_code":
			if r.Form.Get("code") != "code-xyz" || r.Form.Get("code_verifier") == "" {
				http.Error(w, "bad code/verifier", http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(TokenResponse{
				AccessToken:  "access-1",
				RefreshToken: "refresh-1",
				ExpiresIn:    3600,
			})
		case "refresh_token":
			if r.Form.Get("refresh_token") != "refresh-1" {
				http.Error(w, "bad refresh", http.StatusBadRequest)
				return
			}
			_ = json.NewEncoder(w).Encode(TokenResponse{
				AccessToken:  "access-2",
				RefreshToken: "refresh-2",
				ExpiresIn:    3600,
			})
		}
	}))
	defer tokenSrv.Close()

	p := config.ProviderConfig{
		ID:                "openai-oauth",
		AuthType:          "oauth",
		OAuthAuthorizeURL: "https://example.test/oauth/authorize",
		OAuthTokenURL:     tokenSrv.URL,
		OAuthClientID:     "spindle-client",
		OAuthScopes:       "openid offline_access",
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// Simulate the browser hitting the loopback redirect_uri with code + state.
	tok, err := StartPKCEFlow(ctx, p, func(authURL string) {
		go func() {
			u, _ := url.Parse(authURL)
			q := u.Query()
			cb := q.Get("redirect_uri") + "?code=code-xyz&state=" + url.QueryEscape(q.Get("state"))
			resp, err := http.Get(cb)
			if err == nil {
				_ = resp.Body.Close()
			}
		}()
	})
	if err != nil {
		t.Fatalf("StartPKCEFlow: %v", err)
	}
	if tok.AccessToken != "access-1" || tok.RefreshToken != "refresh-1" {
		t.Fatalf("unexpected token: %+v", tok)
	}

	p.OAuthRefreshToken = tok.RefreshToken
	refreshed, err := RefreshToken(ctx, p)
	if err != nil {
		t.Fatalf("RefreshToken: %v", err)
	}
	if refreshed.AccessToken != "access-2" {
		t.Fatalf("unexpected refreshed token: %+v", refreshed)
	}
}
