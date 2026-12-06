package llm

import (
	"context"
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"reflect"
	"testing"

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
			"data": []map[string]string{
				{"id": "qwen2.5-coder-32b"},
				{"id": "llama-3.3-70b"},
				{"id": "qwen2.5-coder-32b"},
			},
		})
	}))
	defer srv.Close()

	models, err := DiscoverModels(context.Background(), config.ProviderConfig{
		ID:       "local",
		Protocol: "openai",
		BaseURL:  srv.URL + "/v1",
		AuthType: "api_key",
		APIKey:   "test-tok",
	})
	if err != nil {
		t.Fatalf("DiscoverModels: %v", err)
	}
	want := []string{"llama-3.3-70b", "qwen2.5-coder-32b"}
	if !reflect.DeepEqual(models, want) {
		t.Fatalf("got %v, want %v", models, want)
	}
}
