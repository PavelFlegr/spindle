package oauth

import (
	"context"
	"crypto/rand"
	"crypto/sha256"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"html"
	"io"
	"net"
	"net/http"
	"net/url"
	"strings"
	"time"

	"github.com/PavelFlegr/spindle/internal/config"
)

// TokenResponse is returned by an OAuth 2.0 token exchange or refresh.
type TokenResponse struct {
	AccessToken  string `json:"access_token"`
	RefreshToken string `json:"refresh_token"`
	ExpiresIn    int64  `json:"expires_in"`
	TokenType    string `json:"token_type"`
}

// StartPKCEFlow runs an RFC 8252 loopback OAuth 2.0 Authorization Code + PKCE (S256) flow.
// It calls openURL with the authorization URL and waits for the browser callback or ctx cancellation.
func StartPKCEFlow(ctx context.Context, p config.ProviderConfig, openURL func(string)) (TokenResponse, error) {
	if strings.TrimSpace(p.OAuthAuthorizeURL) == "" || strings.TrimSpace(p.OAuthTokenURL) == "" || strings.TrimSpace(p.OAuthClientID) == "" {
		return TokenResponse{}, fmt.Errorf("oauth requires oauth_authorize_url, oauth_token_url, and oauth_client_id")
	}

	verifier, err := randomURLSafe(32)
	if err != nil {
		return TokenResponse{}, err
	}
	state, err := randomURLSafe(16)
	if err != nil {
		return TokenResponse{}, err
	}
	sum := sha256.Sum256([]byte(verifier))
	challenge := base64.RawURLEncoding.EncodeToString(sum[:])

	listenAddr := "127.0.0.1:0"
	callbackPath := "/auth/callback"
	fixedRedirect := strings.TrimSpace(p.OAuthRedirectURI)
	if fixedRedirect != "" {
		if u, err := url.Parse(fixedRedirect); err == nil {
			if port := u.Port(); port != "" {
				listenAddr = "127.0.0.1:" + port
			}
			if u.Path != "" {
				callbackPath = u.Path
			}
		}
	}

	ln, err := net.Listen("tcp", listenAddr)
	if err != nil {
		return TokenResponse{}, fmt.Errorf("oauth loopback listen (%s): %w", listenAddr, err)
	}
	defer ln.Close()

	redirectURI := fixedRedirect
	if redirectURI == "" {
		redirectURI = fmt.Sprintf("http://%s%s", ln.Addr().String(), callbackPath)
	}

	type cbResult struct {
		code string
		err  error
	}
	cbCh := make(chan cbResult, 1)

	mux := http.NewServeMux()
	mux.HandleFunc(callbackPath, func(w http.ResponseWriter, r *http.Request) {
		q := r.URL.Query()
		// Validate state before handling errors or signaling cbCh so stray or forged
		// callbacks cannot abort an in-progress login.
		if q.Get("state") != state {
			http.Error(w, "invalid OAuth state", http.StatusBadRequest)
			return
		}
		if errMsg := q.Get("error"); errMsg != "" {
			desc := q.Get("error_description")
			w.Header().Set("Content-Type", "text/html; charset=utf-8")
			_, _ = fmt.Fprintf(
				w,
				"<h3>Sign-in failed: %s</h3><p>%s</p><p>You can close this tab.</p>",
				html.EscapeString(errMsg),
				html.EscapeString(desc),
			)
			select {
			case cbCh <- cbResult{err: fmt.Errorf("oauth error %s: %s", errMsg, desc)}:
			default:
			}
			return
		}
		code := q.Get("code")
		if code == "" {
			http.Error(w, "missing authorization code", http.StatusBadRequest)
			select {
			case cbCh <- cbResult{err: fmt.Errorf("oauth callback missing code")}:
			default:
			}
			return
		}
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		_, _ = fmt.Fprint(w, "<h3>Spindle sign-in complete</h3><p>You can close this tab and return to Spindle.</p>")
		select {
		case cbCh <- cbResult{code: code}:
		default:
		}
	})

	srv := &http.Server{Handler: mux}
	go func() {
		_ = srv.Serve(ln)
	}()
	defer func() {
		shutCtx, cancel := context.WithTimeout(context.Background(), time.Second)
		defer cancel()
		_ = srv.Shutdown(shutCtx)
	}()

	authURL, err := url.Parse(p.OAuthAuthorizeURL)
	if err != nil {
		return TokenResponse{}, fmt.Errorf("invalid oauth_authorize_url: %w", err)
	}
	q := authURL.Query()
	q.Set("response_type", "code")
	q.Set("client_id", p.OAuthClientID)
	q.Set("redirect_uri", redirectURI)
	q.Set("state", state)
	q.Set("code_challenge", challenge)
	q.Set("code_challenge_method", "S256")
	if strings.TrimSpace(p.OAuthScopes) != "" {
		q.Set("scope", strings.TrimSpace(p.OAuthScopes))
	}
	if p.Protocol == "openai-codex" {
		q.Set("id_token_add_organizations", "true")
		q.Set("codex_cli_simplified_flow", "true")
		q.Set("originator", "spindle")
	}
	authURL.RawQuery = q.Encode()

	if openURL != nil {
		openURL(authURL.String())
	}

	var code string
	select {
	case <-ctx.Done():
		return TokenResponse{}, ctx.Err()
	case res := <-cbCh:
		if res.err != nil {
			return TokenResponse{}, res.err
		}
		code = res.code
	}

	form := url.Values{}
	form.Set("grant_type", "authorization_code")
	form.Set("client_id", p.OAuthClientID)
	form.Set("code", code)
	form.Set("redirect_uri", redirectURI)
	form.Set("code_verifier", verifier)

	return postTokenForm(ctx, p.OAuthTokenURL, form)
}

// RefreshToken exchanges a refresh token for a fresh access token.
func RefreshToken(ctx context.Context, p config.ProviderConfig) (TokenResponse, error) {
	if strings.TrimSpace(p.OAuthTokenURL) == "" || strings.TrimSpace(p.OAuthRefreshToken) == "" {
		return TokenResponse{}, fmt.Errorf("oauth refresh requires oauth_token_url and oauth_refresh_token")
	}
	form := url.Values{}
	form.Set("grant_type", "refresh_token")
	form.Set("refresh_token", p.OAuthRefreshToken)
	if strings.TrimSpace(p.OAuthClientID) != "" {
		form.Set("client_id", p.OAuthClientID)
	}
	return postTokenForm(ctx, p.OAuthTokenURL, form)
}

func postTokenForm(ctx context.Context, tokenURL string, form url.Values) (TokenResponse, error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, tokenURL, strings.NewReader(form.Encode()))
	if err != nil {
		return TokenResponse{}, err
	}
	req.Header.Set("Content-Type", "application/x-www-form-urlencoded")
	req.Header.Set("Accept", "application/json")

	resp, err := (&http.Client{Timeout: 30 * time.Second}).Do(req)
	if err != nil {
		return TokenResponse{}, fmt.Errorf("oauth token request: %w", err)
	}
	defer resp.Body.Close()

	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 16384))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return TokenResponse{}, fmt.Errorf("oauth token HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(raw)))
	}
	var tok TokenResponse
	if err := json.Unmarshal(raw, &tok); err != nil {
		return TokenResponse{}, fmt.Errorf("decode oauth token response: %w", err)
	}
	if tok.AccessToken == "" {
		return TokenResponse{}, fmt.Errorf("oauth token response missing access_token")
	}
	return tok, nil
}

func randomURLSafe(n int) (string, error) {
	b := make([]byte, n)
	if _, err := rand.Read(b); err != nil {
		return "", err
	}
	return base64.RawURLEncoding.EncodeToString(b), nil
}
