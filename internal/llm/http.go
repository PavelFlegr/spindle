package llm

import (
	"context"
	"fmt"
	"io"
	"net"
	"net/http"
	"sync/atomic"
	"time"
)

const (
	defaultResponseHeaderTimeout = 60 * time.Second
	defaultStreamIdleTimeout     = 90 * time.Second
)

// newStreamHTTPClient returns an HTTP client configured with finite connect,
// TLS handshake, and response-header timeouts so stalled upstream sockets
// never hang indefinitely.
func newStreamHTTPClient() *http.Client {
	return &http.Client{
		Transport: &http.Transport{
			Proxy: http.ProxyFromEnvironment,
			DialContext: (&net.Dialer{
				Timeout:   15 * time.Second,
				KeepAlive: 30 * time.Second,
			}).DialContext,
			ForceAttemptHTTP2:     true,
			MaxIdleConns:          32,
			IdleConnTimeout:       90 * time.Second,
			TLSHandshakeTimeout:   15 * time.Second,
			ResponseHeaderTimeout: defaultResponseHeaderTimeout,
			ExpectContinueTimeout: 1 * time.Second,
		},
	}
}

// idleTimeoutReader wraps an SSE response body and closes it if no bytes arrive
// for idleTimeout, turning silent stalled TCP/HTTP2 streams into a clean error.
type idleTimeoutReader struct {
	body     io.ReadCloser
	timeout  time.Duration
	timer    *time.Timer
	timedOut atomic.Bool
	done     chan struct{}
}

func newIdleTimeoutReader(ctx context.Context, body io.ReadCloser, timeout time.Duration) *idleTimeoutReader {
	if timeout <= 0 {
		timeout = defaultStreamIdleTimeout
	}
	r := &idleTimeoutReader{
		body:    body,
		timeout: timeout,
		done:    make(chan struct{}),
	}
	r.timer = time.AfterFunc(timeout, func() {
		r.timedOut.Store(true)
		_ = body.Close()
	})
	go func() {
		select {
		case <-ctx.Done():
			_ = body.Close()
		case <-r.done:
		}
	}()
	return r
}

func (r *idleTimeoutReader) Read(p []byte) (int, error) {
	n, err := r.body.Read(p)
	if n > 0 {
		r.timer.Reset(r.timeout)
	}
	if err != nil && r.timedOut.Load() {
		return n, fmt.Errorf("stream stalled: no data received for %s", r.timeout)
	}
	return n, err
}

func (r *idleTimeoutReader) Close() error {
	r.timer.Stop()
	select {
	case <-r.done:
	default:
		close(r.done)
	}
	return r.body.Close()
}
