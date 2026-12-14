package oauth

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"net/url"
	"strings"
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

func TestStartPKCEFlowIgnoresMismatchedStateAndEscapesErrorHTML(t *testing.T) {
	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(TokenResponse{
			AccessToken:  "access-ok",
			RefreshToken: "refresh-ok",
			ExpiresIn:    3600,
		})
	}))
	defer tokenSrv.Close()

	p := config.ProviderConfig{
		ID:                "openai-oauth",
		AuthType:          "oauth",
		OAuthAuthorizeURL: "https://example.test/oauth/authorize",
		OAuthTokenURL:     tokenSrv.URL,
		OAuthClientID:     "spindle-client",
	}

	ctx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()

	// 1. Mismatched state (including with an error query param) must return 400 and be ignored
	// so the pending login still completes when the real callback arrives.
	badStatusCh := make(chan int, 2)
	tok, err := StartPKCEFlow(ctx, p, func(authURL string) {
		go func() {
			u, _ := url.Parse(authURL)
			q := u.Query()
			redirect := q.Get("redirect_uri")

			for _, badURL := range []string{
				redirect + "?state=wrong&error=access_denied&error_description=forged",
				redirect + "?state=also-wrong&code=forged-code",
			} {
				resp, err := http.Get(badURL)
				if err == nil {
					badStatusCh <- resp.StatusCode
					_ = resp.Body.Close()
				}
			}

			goodURL := redirect + "?code=real-code&state=" + url.QueryEscape(q.Get("state"))
			resp, err := http.Get(goodURL)
			if err == nil {
				_ = resp.Body.Close()
			}
		}()
	})
	if err != nil {
		t.Fatalf("StartPKCEFlow should succeed after ignored bad state callbacks: %v", err)
	}
	if tok.AccessToken != "access-ok" {
		t.Fatalf("unexpected token: %+v", tok)
	}
	for i := 0; i < 2; i++ {
		if code := <-badStatusCh; code != http.StatusBadRequest {
			t.Fatalf("bad state callback %d status = %d, want %d", i, code, http.StatusBadRequest)
		}
	}

	// 2. Error response with matching state must HTML-escape error and error_description.
	bodyCh := make(chan string, 1)
	_, err = StartPKCEFlow(ctx, p, func(authURL string) {
		go func() {
			u, _ := url.Parse(authURL)
			q := u.Query()
			errURL := q.Get("redirect_uri") +
				"?state=" + url.QueryEscape(q.Get("state")) +
				"&error=" + url.QueryEscape("<b>bad</b>") +
				"&error_description=" + url.QueryEscape("<script>alert(1)</script>")
			resp, err := http.Get(errURL)
			if err == nil {
				raw, _ := io.ReadAll(resp.Body)
				_ = resp.Body.Close()
				bodyCh <- string(raw)
			}
		}()
	})
	if err == nil {
		t.Fatalf("expected OAuth error from error callback")
	}
	body := <-bodyCh
	if strings.Contains(body, "<script>") || strings.Contains(body, "<b>bad</b>") {
		t.Fatalf("callback HTML was not escaped: %q", body)
	}
	if !strings.Contains(body, "&lt;script&gt;alert(1)&lt;/script&gt;") || !strings.Contains(body, "&lt;b&gt;bad&lt;/b&gt;") {
		t.Fatalf("expected escaped error strings in HTML, got: %q", body)
	}
}
