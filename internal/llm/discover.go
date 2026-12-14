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

// DiscoverModels queries the provider's /models endpoint (OpenAI-compatible or Anthropic)
// and returns a sorted, deduplicated list of model IDs.
func DiscoverModels(ctx context.Context, p config.ProviderConfig) ([]string, error) {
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
		return nil, err
	}
	req.Header.Set("Accept", "application/json")
	for k, v := range p.Headers {
		req.Header.Set(k, v)
	}

	tok, err := ResolveProviderToken(ctx, &p)
	if err != nil {
		return nil, err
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
			return nil, fmt.Errorf("openai-codex is not signed in; click Sign in with ChatGPT first")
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
		return nil, fmt.Errorf("detect models from %s: %w", endpoint, err)
	}
	defer resp.Body.Close()

	raw, _ := io.ReadAll(io.LimitReader(resp.Body, 4*1024*1024))
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return nil, fmt.Errorf("detect models HTTP %d from %s: %s", resp.StatusCode, endpoint, strings.TrimSpace(string(raw)))
	}

	// Standard OpenAI/Anthropic shape: {"data": [{"id": "..."}]}
	// Codex shape: {"models": [{"slug": "...", "visibility": "list"}]}
	var wrapped struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
		Models []struct {
			Slug       string `json:"slug"`
			ID         string `json:"id"`
			Name       string `json:"name"`
			Visibility string `json:"visibility"`
		} `json:"models"`
	}
	if err := json.Unmarshal(raw, &wrapped); err != nil {
		return nil, fmt.Errorf("parse models response: %w", err)
	}

	seen := make(map[string]struct{})
	var ids []string
	add := func(id string) {
		id = strings.TrimSpace(id)
		if id == "" {
			return
		}
		if _, ok := seen[id]; !ok {
			seen[id] = struct{}{}
			ids = append(ids, id)
		}
	}
	for _, m := range wrapped.Data {
		add(m.ID)
	}
	for _, m := range wrapped.Models {
		if m.Visibility == "hide" {
			continue
		}
		switch {
		case m.Slug != "":
			add(m.Slug)
		case m.ID != "":
			add(m.ID)
		default:
			add(m.Name)
		}
	}
	if p.Protocol != "openai-codex" {
		sort.Strings(ids)
	}
	return ids, nil
}
