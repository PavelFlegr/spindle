package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"
	"time"

	"github.com/PavelFlegr/spindle/internal/config"
)

func TestDiscoverModelsOpenAICompatible(t *testing.T) {
	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path != "/v1/models" {
			http.NotFound(w, r)
			return
		}
		if r.Header.Get("Authorization") != "Bearer test-tok" {
			http.Error(w, "unauthorized", http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]any{
				{"id": "qwen2.5-coder-32b", "max_model_len": 32768},
				{"id": "llama-3.3-70b", "context_length": 131072},
				{"id": "qwen2.5-coder-32b"},
			},
		})
	}))
	defer srv.Close()

	models, contexts, err := DiscoverModelsWithContext(context.Background(), config.ProviderConfig{
		ID:       "local",
		Protocol: "openai",
		BaseURL:  srv.URL + "/v1",
		AuthType: "api_key",
		APIKey:   "test-tok",
	})
	if err != nil {
		t.Fatalf("DiscoverModelsWithContext: %v", err)
	}
	want := []string{"llama-3.3-70b", "qwen2.5-coder-32b"}
	if !reflect.DeepEqual(models, want) {
		t.Fatalf("got %v, want %v", models, want)
	}
	if contexts["qwen2.5-coder-32b"] != 32768 || contexts["llama-3.3-70b"] != 131072 {
		t.Fatalf("unexpected contexts: %+v", contexts)
	}
}

func TestDiscoverModelsRefreshesExpiredOAuthAndPreservesConfigFields(t *testing.T) {
	home := t.TempDir()
	t.Setenv("SPINDLE_HOME", home)

	var refreshed bool
	tokenSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		refreshed = true
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"access_token":  "fresh-access",
			"refresh_token": "fresh-refresh",
			"expires_in":    3600,
		})
	}))
	defer tokenSrv.Close()

	modelsSrv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if r.Header.Get("Authorization") != "Bearer fresh-access" {
			http.Error(w, "expected refreshed token", http.StatusUnauthorized)
			return
		}
		w.Header().Set("Content-Type", "application/json")
		_ = json.NewEncoder(w).Encode(map[string]any{
			"data": []map[string]string{{"id": "oauth-model-1"}},
		})
	}))
	defer modelsSrv.Close()

	cfg := config.Config{
		HomeDir: home,
		Providers: []config.ProviderConfig{{
			ID:                "custom-oauth",
			Name:              "Keep This Name",
			Protocol:          "openai",
			BaseURL:           modelsSrv.URL,
			AuthType:          "oauth",
			Headers:           map[string]string{"X-Keep": "yes"},
			Models:            []string{"existing-model"},
			OAuthTokenURL:     tokenSrv.URL,
			OAuthClientID:     "client-1",
			OAuthAccessToken:  "stale-access",
			OAuthRefreshToken: "old-refresh",
			OAuthExpiresAt:    time.Now().Add(-time.Hour).Unix(),
		}},
	}
	if err := cfg.Save(); err != nil {
		t.Fatalf("Save config: %v", err)
	}

	// Pass a copy with modified Name/Models to verify persistence only updates OAuth token fields.
	callProvider := cfg.Providers[0]
	callProvider.Name = "Ephemeral Name"
	callProvider.Models = nil

	models, err := DiscoverModels(context.Background(), callProvider)
	if err != nil {
		t.Fatalf("DiscoverModels: %v", err)
	}
	if !refreshed {
		t.Fatalf("expected expired OAuth token to be refreshed")
	}
	if !reflect.DeepEqual(models, []string{"oauth-model-1"}) {
		t.Fatalf("unexpected models: %v", models)
	}

	reloaded, err := config.Load()
	if err != nil {
		t.Fatalf("Load config: %v", err)
	}
	got, ok := reloaded.FindProvider("custom-oauth")
	if !ok {
		t.Fatalf("custom-oauth missing after reload")
	}
	if got.OAuthAccessToken != "fresh-access" || got.OAuthRefreshToken != "fresh-refresh" {
		t.Fatalf("refreshed tokens not persisted: %+v", got)
	}
	if got.Name != "Keep This Name" || got.Headers["X-Keep"] != "yes" || !reflect.DeepEqual(got.Models, []string{"existing-model"}) {
		t.Fatalf("other provider fields were clobbered: %+v", got)
	}
}
