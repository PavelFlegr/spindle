package mcp

import (
	"bufio"
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"os"
	"os/exec"
	"sort"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/PavelFlegr/spindle/internal/config"
)

// ServerInfo describes a configured MCP server.
type ServerInfo struct {
	Name      string `json:"name"`
	Transport string `json:"transport"` // "stdio" or "http"
	Connected bool   `json:"connected"`
}

// ToolInfo is an MCP tool descriptor returned by tools/list.
type ToolInfo struct {
	Server      string         `json:"server"`
	Name        string         `json:"name"`
	Description string         `json:"description,omitempty"`
	InputSchema map[string]any `json:"inputSchema,omitempty"`
}

// CallResult is the normalized result of tools/call.
type CallResult struct {
	Text    string `json:"text,omitempty"`
	Content []any  `json:"content,omitempty"`
	IsError bool   `json:"isError,omitempty"`
}

type rpcRequest struct {
	JSONRPC string `json:"jsonrpc"`
	ID      int64  `json:"id,omitempty"`
	Method  string `json:"method"`
	Params  any    `json:"params,omitempty"`
}

type rpcResponse struct {
	JSONRPC string          `json:"jsonrpc"`
	ID      int64           `json:"id,omitempty"`
	Result  json.RawMessage `json:"result,omitempty"`
	Error   *struct {
		Code    int    `json:"code"`
		Message string `json:"message"`
	} `json:"error,omitempty"`
}

type client interface {
	call(ctx context.Context, method string, params any) (json.RawMessage, error)
	notify(ctx context.Context, method string, params any) error
	close() error
}

// Manager lazily connects to configured MCP servers (stdio or Streamable HTTP)
// and exposes them to codemode without bloating the LLM's tool schema list.
type Manager struct {
	mu      sync.Mutex
	configs map[string]config.MCPServerConfig
	clients map[string]client
	tools   map[string][]ToolInfo
}

func NewManager(servers map[string]config.MCPServerConfig) *Manager {
	cp := make(map[string]config.MCPServerConfig, len(servers))
	for k, v := range servers {
		cp[k] = v
	}
	return &Manager{
		configs: cp,
		clients: make(map[string]client),
		tools:   make(map[string][]ToolInfo),
	}
}

// ServerNames returns sorted configured server names.
func (m *Manager) ServerNames() []string {
	m.mu.Lock()
	defer m.mu.Unlock()
	names := make([]string, 0, len(m.configs))
	for name := range m.configs {
		names = append(names, name)
	}
	sort.Strings(names)
	return names
}

// Servers returns metadata about all configured MCP servers.
func (m *Manager) Servers() []ServerInfo {
	m.mu.Lock()
	defer m.mu.Unlock()
	out := make([]ServerInfo, 0, len(m.configs))
	for name, cfg := range m.configs {
		transport := "stdio"
		if cfg.URL != "" {
			transport = "http"
		}
		_, connected := m.clients[name]
		out = append(out, ServerInfo{
			Name:      name,
			Transport: transport,
			Connected: connected,
		})
	}
	sort.Slice(out, func(i, j int) bool { return out[i].Name < out[j].Name })
	return out
}

// ListTools returns tools for a specific server, or all servers if serverName is empty.
func (m *Manager) ListTools(ctx context.Context, serverName string) ([]ToolInfo, error) {
	if serverName != "" {
		return m.listServerTools(ctx, serverName)
	}
	var all []ToolInfo
	for _, name := range m.ServerNames() {
		tools, err := m.listServerTools(ctx, name)
		if err != nil {
			return nil, err
		}
		all = append(all, tools...)
	}
	return all, nil
}

func (m *Manager) listServerTools(ctx context.Context, serverName string) ([]ToolInfo, error) {
	m.mu.Lock()
	if cached, ok := m.tools[serverName]; ok {
		cp := make([]ToolInfo, len(cached))
		copy(cp, cached)
		m.mu.Unlock()
		return cp, nil
	}
	m.mu.Unlock()

	c, err := m.getClient(ctx, serverName)
	if err != nil {
		return nil, err
	}

	const maxToolListPages = 50
	var out []ToolInfo
	cursor := ""
	seenCursors := make(map[string]struct{})
	for page := 0; page < maxToolListPages; page++ {
		params := map[string]any{}
		if cursor != "" {
			params["cursor"] = cursor
		}
		raw, err := c.call(ctx, "tools/list", params)
		if err != nil {
			return nil, fmt.Errorf("mcp %s tools/list: %w", serverName, err)
		}
		var parsed struct {
			Tools []struct {
				Name        string         `json:"name"`
				Description string         `json:"description"`
				InputSchema map[string]any `json:"inputSchema"`
			} `json:"tools"`
			NextCursor string `json:"nextCursor"`
		}
		if err := json.Unmarshal(raw, &parsed); err != nil {
			return nil, fmt.Errorf("mcp %s decode tools/list: %w", serverName, err)
		}
		for _, t := range parsed.Tools {
			out = append(out, ToolInfo{
				Server:      serverName,
				Name:        t.Name,
				Description: t.Description,
				InputSchema: t.InputSchema,
			})
		}
		next := strings.TrimSpace(parsed.NextCursor)
		if next == "" {
			break
		}
		if _, dup := seenCursors[next]; dup {
			break
		}
		seenCursors[next] = struct{}{}
		cursor = next
	}

	m.mu.Lock()
	m.tools[serverName] = out
	m.mu.Unlock()
	cp := make([]ToolInfo, len(out))
	copy(cp, out)
	return cp, nil
}

// Call invokes tools/call on the named MCP server.
func (m *Manager) Call(ctx context.Context, serverName, toolName string, args map[string]any) (CallResult, error) {
	if args == nil {
		args = map[string]any{}
	}
	c, err := m.getClient(ctx, serverName)
	if err != nil {
		return CallResult{}, err
	}
	raw, err := c.call(ctx, "tools/call", map[string]any{
		"name":      toolName,
		"arguments": args,
	})
	if err != nil {
		return CallResult{}, fmt.Errorf("mcp %s/%s: %w", serverName, toolName, err)
	}
	var parsed struct {
		Content []map[string]any `json:"content"`
		IsError bool             `json:"isError"`
	}
	if err := json.Unmarshal(raw, &parsed); err != nil {
		return CallResult{Text: string(raw)}, nil
	}

	var texts []string
	var content []any
	for _, item := range parsed.Content {
		content = append(content, item)
		if t, ok := item["text"].(string); ok {
			texts = append(texts, t)
		}
	}
	return CallResult{
		Text:    strings.Join(texts, "\n"),
		Content: content,
		IsError: parsed.IsError,
	}, nil
}

// Close shuts down all connected MCP clients.
func (m *Manager) Close() {
	m.mu.Lock()
	defer m.mu.Unlock()
	for name, c := range m.clients {
		_ = c.close()
		delete(m.clients, name)
	}
}

func (m *Manager) getClient(ctx context.Context, serverName string) (client, error) {
	m.mu.Lock()
	if c, ok := m.clients[serverName]; ok {
		m.mu.Unlock()
		return c, nil
	}
	cfg, ok := m.configs[serverName]
	m.mu.Unlock()
	if !ok {
		return nil, fmt.Errorf("mcp server %q not configured", serverName)
	}

	var c client
	var err error
	if cfg.URL != "" {
		c = newHTTPClient(cfg)
	} else if cfg.Command != "" {
		c, err = newStdioClient(cfg)
	} else {
		err = fmt.Errorf("mcp server %q must specify either command or url", serverName)
	}
	if err != nil {
		return nil, err
	}

	// MCP initialize handshake.
	_, err = c.call(ctx, "initialize", map[string]any{
		"protocolVersion": "2025-03-26",
		"capabilities":    map[string]any{},
		"clientInfo": map[string]any{
			"name":    "spindle",
			"version": "0.1.0",
		},
	})
	if err != nil {
		_ = c.close()
		return nil, fmt.Errorf("mcp %s initialize: %w", serverName, err)
	}
	if err := c.notify(ctx, "notifications/initialized", map[string]any{}); err != nil {
		_ = c.close()
		return nil, fmt.Errorf("mcp %s notifications/initialized: %w", serverName, err)
	}

	m.mu.Lock()
	if existing, ok := m.clients[serverName]; ok {
		m.mu.Unlock()
		_ = c.close()
		return existing, nil
	}
	m.clients[serverName] = c
	m.mu.Unlock()
	return c, nil
}

// --- Stdio JSON-RPC transport ---

type stdioClient struct {
	cmd     *exec.Cmd
	stdin   io.WriteCloser
	stdout  *bufio.Reader
	writeMu sync.Mutex
	mu      sync.Mutex
	pending map[int64]chan rpcResponse
	readErr error
	closed  bool
	done    chan struct{}
	nextID  atomic.Int64
}

func newStdioClient(cfg config.MCPServerConfig) (*stdioClient, error) {
	cmd := exec.Command(cfg.Command, cfg.Args...)
	if len(cfg.Env) > 0 {
		env := os.Environ()
		for k, v := range cfg.Env {
			env = append(env, k+"="+v)
		}
		cmd.Env = env
	}
	stdin, err := cmd.StdinPipe()
	if err != nil {
		return nil, err
	}
	stdout, err := cmd.StdoutPipe()
	if err != nil {
		return nil, err
	}
	cmd.Stderr = io.Discard
	if err := cmd.Start(); err != nil {
		return nil, fmt.Errorf("start mcp server %q: %w", cfg.Command, err)
	}
	c := &stdioClient{
		cmd:     cmd,
		stdin:   stdin,
		stdout:  bufio.NewReaderSize(stdout, 256*1024),
		pending: make(map[int64]chan rpcResponse),
		done:    make(chan struct{}),
	}
	go c.readLoop()
	return c, nil
}

// readLoop owns stdout exclusively and routes each JSON-RPC response to its waiting call,
// so cancelling a call never leaves competing readers on stdout.
func (c *stdioClient) readLoop() {
	defer close(c.done)
	for {
		raw, err := c.stdout.ReadBytes('\n')
		if err != nil {
			c.mu.Lock()
			c.readErr = err
			c.closed = true
			for id, ch := range c.pending {
				delete(c.pending, id)
				close(ch)
			}
			c.mu.Unlock()
			return
		}
		raw = bytes.TrimSpace(raw)
		if len(raw) == 0 {
			continue
		}
		var resp rpcResponse
		if err := json.Unmarshal(raw, &resp); err != nil {
			continue
		}
		if resp.ID == 0 {
			continue
		}
		c.mu.Lock()
		ch, ok := c.pending[resp.ID]
		if ok {
			delete(c.pending, resp.ID)
		}
		c.mu.Unlock()
		if ok {
			ch <- resp
		}
	}
}

func (c *stdioClient) call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	id := c.nextID.Add(1)
	req := rpcRequest{JSONRPC: "2.0", ID: id, Method: method, Params: params}
	line, err := json.Marshal(req)
	if err != nil {
		return nil, err
	}
	line = append(line, '\n')

	ch := make(chan rpcResponse, 1)
	c.mu.Lock()
	if c.closed {
		readErr := c.readErr
		c.mu.Unlock()
		if readErr != nil {
			return nil, readErr
		}
		return nil, io.EOF
	}
	c.pending[id] = ch
	c.mu.Unlock()

	c.writeMu.Lock()
	_, err = c.stdin.Write(line)
	c.writeMu.Unlock()
	if err != nil {
		c.mu.Lock()
		delete(c.pending, id)
		c.mu.Unlock()
		return nil, err
	}

	select {
	case <-ctx.Done():
		c.mu.Lock()
		delete(c.pending, id)
		c.mu.Unlock()
		return nil, ctx.Err()
	case resp, ok := <-ch:
		if !ok {
			c.mu.Lock()
			readErr := c.readErr
			c.mu.Unlock()
			if readErr != nil {
				return nil, readErr
			}
			return nil, io.EOF
		}
		if resp.Error != nil {
			return nil, fmt.Errorf("rpc error %d: %s", resp.Error.Code, resp.Error.Message)
		}
		return resp.Result, nil
	}
}

func (c *stdioClient) notify(_ context.Context, method string, params any) error {
	req := rpcRequest{JSONRPC: "2.0", Method: method, Params: params}
	line, err := json.Marshal(req)
	if err != nil {
		return err
	}
	c.writeMu.Lock()
	defer c.writeMu.Unlock()
	_, err = c.stdin.Write(append(line, '\n'))
	return err
}

func (c *stdioClient) close() error {
	_ = c.stdin.Close()
	if c.cmd.Process != nil {
		_ = c.cmd.Process.Kill()
	}
	_ = c.cmd.Wait()
	<-c.done
	return nil
}

// --- Streamable HTTP JSON-RPC transport ---

type httpClient struct {
	url       string
	headers   map[string]string
	http      *http.Client
	mu        sync.Mutex
	sessionID string
	nextID    atomic.Int64
}

func newHTTPClient(cfg config.MCPServerConfig) *httpClient {
	return &httpClient{
		url:     cfg.URL,
		headers: cfg.Headers,
		http:    &http.Client{},
	}
}

func (c *httpClient) call(ctx context.Context, method string, params any) (json.RawMessage, error) {
	id := c.nextID.Add(1)
	body, err := json.Marshal(rpcRequest{JSONRPC: "2.0", ID: id, Method: method, Params: params})
	if err != nil {
		return nil, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.url, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	for k, v := range c.headers {
		req.Header.Set(k, v)
	}
	c.mu.Lock()
	if c.sessionID != "" {
		req.Header.Set("Mcp-Session-Id", c.sessionID)
	}
	c.mu.Unlock()

	resp, err := c.http.Do(req)
	if err != nil {
		return nil, err
	}
	defer resp.Body.Close()

	if sid := resp.Header.Get("Mcp-Session-Id"); sid != "" {
		c.mu.Lock()
		c.sessionID = sid
		c.mu.Unlock()
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return nil, fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(errBody)))
	}

	ct := resp.Header.Get("Content-Type")
	if strings.Contains(ct, "text/event-stream") {
		scanner := bufio.NewScanner(resp.Body)
		scanner.Buffer(make([]byte, 0, 64*1024), 4*1024*1024)
		for scanner.Scan() {
			line := scanner.Text()
			if !strings.HasPrefix(line, "data:") {
				continue
			}
			data := strings.TrimSpace(strings.TrimPrefix(line, "data:"))
			var rpcResp rpcResponse
			if err := json.Unmarshal([]byte(data), &rpcResp); err == nil && rpcResp.ID == id {
				if rpcResp.Error != nil {
					return nil, fmt.Errorf("rpc error %d: %s", rpcResp.Error.Code, rpcResp.Error.Message)
				}
				return rpcResp.Result, nil
			}
		}
		return nil, fmt.Errorf("no matching JSON-RPC response in SSE stream")
	}

	raw, err := io.ReadAll(resp.Body)
	if err != nil {
		return nil, err
	}
	var rpcResp rpcResponse
	if err := json.Unmarshal(raw, &rpcResp); err != nil {
		return nil, err
	}
	if rpcResp.Error != nil {
		return nil, fmt.Errorf("rpc error %d: %s", rpcResp.Error.Code, rpcResp.Error.Message)
	}
	return rpcResp.Result, nil
}

func (c *httpClient) notify(ctx context.Context, method string, params any) error {
	body, err := json.Marshal(rpcRequest{JSONRPC: "2.0", Method: method, Params: params})
	if err != nil {
		return err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.url, bytes.NewReader(body))
	if err != nil {
		return err
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json, text/event-stream")
	for k, v := range c.headers {
		req.Header.Set(k, v)
	}
	c.mu.Lock()
	if c.sessionID != "" {
		req.Header.Set("Mcp-Session-Id", c.sessionID)
	}
	c.mu.Unlock()
	resp, err := c.http.Do(req)
	if err != nil {
		return err
	}
	defer resp.Body.Close()

	if sid := resp.Header.Get("Mcp-Session-Id"); sid != "" {
		c.mu.Lock()
		c.sessionID = sid
		c.mu.Unlock()
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		errBody, _ := io.ReadAll(io.LimitReader(resp.Body, 2048))
		return fmt.Errorf("HTTP %d: %s", resp.StatusCode, strings.TrimSpace(string(errBody)))
	}
	_, _ = io.Copy(io.Discard, io.LimitReader(resp.Body, 4096))
	return nil
}

func (c *httpClient) close() error { return nil }
