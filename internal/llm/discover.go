package llm

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"sort"
	"strings"
	"time"

	"github.com/PavelFlegr/spindle/internal/config"
)

// DiscoverModels queries the provider's /models endpoint and returns sorted/ordered model IDs.
func DiscoverModels(ctx context.Context, p config.ProviderConfig) ([]string, error) {
	ids, _, err := DiscoverModelsWithContext(ctx, p)
	return ids, err
}

// DiscoverModelsWithContext queries the provider's /models (or /codex/models) endpoint
// and returns both the model IDs and any advertised per-model context window limits.
func DiscoverModelsWithContext(ctx context.Context, p config.ProviderConfig) ([]string, map[string]int, error) {
	base := strings.TrimRight(strings.TrimSpace(p.BaseURL), "/")
	if base == "" {
		switch p.Protocol {
		case "anthropic":
			base = "https://api.anthropic.com"
		case "openai-codex":
			base = "https://chatgpt.com/backend-api"
		default:
			base = "https://api.openai.com/v1"
		}
	}

	endpoint := base + "/models"
	switch p.Protocol {
	case "anthropic":
		if !strings.HasSuffix(base, "/v1") {
			endpoint = base + "/v1/models"
		}
	case "openai-codex":
		if strings.HasSuffix(base, "/codex/responses") {
			base = strings.TrimSuffix(base, "/codex/responses")
		}
		endpoint = base + "/codex/models?client_version=0.99.0"
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return nil, nil, err
	}
	req.Header.Set("Accept", "application/json")
	for k, v := range p.Headers {
		req.Header.Set(k, v)
	}

	tok, err := ResolveProviderToken(ctx, &p)
	if err != nil {
		return nil, nil, err
	}
	switch p.Protocol {
	case "anthropic":
		req.Header.Set("anthropic-version", "2023-06-01")
		if tok != "" {
			if p.AuthType == "oauth" {
				req.Header.Set("Authorization", "Bearer "+tok)
			} else {
				req.Header.Set("x-api-key", tok)
			}
		}
	case "openai-codex":
		if tok == "" {
			return nil, nil, fmt.Errorf("openai-codex is not signed in; click Sign in with ChatGPT first")
		}
		req.Header.Set("Authorization", "Bearer "+tok)
		req.Header.Set("originator", "spindle")
		if acctID := extractChatGPTAccountID(tok); acctID != "" {
			req.Header.Set("chatgpt-account-id", acctID)
		}
	default:
		if tok != "" {
			req.Header.Set("Authorization", "Bearer "+tok)
		}
	}

	client := &http.Client{Timeout: 15 * time.Second}
	resp, err := client.Do(req)
	if err != nil {
		return nil, nil, fmt.Errorf("detect models from %s: %w", endpoint, err)
	}
	defer resp.Body.Close()

	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, nil, fmt.Errorf("detect models HTTP %d from %s: %s", resp.StatusCode, endpoint, strings.TrimSpace(string(raw)))
	}

	// Standard OpenAI/Anthropic/OpenRouter/vLLM/llama.cpp shape: {"data": [{"id": "...", "context_length": ..., "max_model_len": ..., "meta": {"n_ctx_train": ...}}]}
	// Codex shape: {"models": [{"slug": "...", "context_window": ..., "visibility": "list"}]}
	var wrapped struct {
		Data []struct {
			ID            string `json:"id"`
			ContextLength int    `json:"context_length"`
			ContextWindow int    `json:"context_window"`
			MaxModelLen   int    `json:"max_model_len"`
			Meta          *struct {
				NCtxTrain int `json:"n_ctx_train"`
			} `json:"meta"`
		} `json:"data"`
		Models []struct {
			Slug          string `json:"slug"`
			ID            string `json:"id"`
			Name          string `json:"name"`
			Visibility    string `json:"visibility"`
			ContextWindow int    `json:"context_window"`
			ContextLength int    `json:"context_length"`
			MaxModelLen   int    `json:"max_model_len"`
		} `json:"models"`
	}
	if err := json.Unmarshal(raw, &wrapped); err != nil {
		return nil, nil, fmt.Errorf("parse models response: %w", err)
	}

	seen := make(map[string]struct{})
	contexts := make(map[string]int)
	var ids []string
	add := func(id string, ctxLen int) {
		id = strings.TrimSpace(id)
		if id == "" {
			return
		}
		if ctxLen > 0 {
			contexts[id] = ctxLen
		}
		if _, ok := seen[id]; !ok {
			seen[id] = struct{}{}
			ids = append(ids, id)
		}
	}
	firstPos := func(vals ...int) int {
		for _, v := range vals {
			if v > 0 {
				return v
			}
		}
		return 0
	}
	for _, m := range wrapped.Data {
		nCtx := 0
		if m.Meta != nil {
			nCtx = m.Meta.NCtxTrain
		}
		add(m.ID, firstPos(m.ContextWindow, m.ContextLength, m.MaxModelLen, nCtx))
	}
	for _, m := range wrapped.Models {
		if m.Visibility == "hide" {
			continue
		}
		ctxLen := firstPos(m.ContextWindow, m.ContextLength, m.MaxModelLen)
		switch {
		case m.Slug != "":
			add(m.Slug, ctxLen)
		case m.ID != "":
			add(m.ID, ctxLen)
		default:
			add(m.Name, ctxLen)
		}
	}
	if p.Protocol != "openai-codex" {
		sort.Strings(ids)
	}
	return ids, contexts, nil
}
