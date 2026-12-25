package zuimclient

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

type Client struct {
	base, token string
	http        *http.Client
}
type APIError struct{ Status int }

func (e *APIError) Error() string { return fmt.Sprintf("ZUIM HTTP %d", e.Status) }
func New(base, token string, timeout time.Duration) (*Client, error) {
	u, e := url.Parse(base)
	if e != nil {
		return nil, e
	}
	host := u.Hostname()
	if u.User != nil || u.RawQuery != "" || u.Fragment != "" || (u.Path != "" && u.Path != "/") || host == "" || !(u.Scheme == "https" || (u.Scheme == "http" && (host == "localhost" || host == "127.0.0.1" || host == "::1"))) {
		return nil, fmt.Errorf("require HTTPS or loopback HTTP")
	}
	if strings.TrimSpace(token) == "" || timeout <= 0 {
		return nil, fmt.Errorf("token and positive timeout required")
	}
	return &Client{strings.TrimSuffix(base, "/"), token, &http.Client{Timeout: timeout, CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }}}, nil
}
func (c *Client) Request(ctx context.Context, route string, payload any) (json.RawMessage, error) {
	switch route {
	case "health", "capabilities":
		if payload != nil {
			return nil, fmt.Errorf("GET requires no payload")
		}
	case "embed", "classify", "rank", "select-tool", "extract", "generate", "analyze":
		if payload == nil {
			return nil, fmt.Errorf("POST requires payload")
		}
	default:
		return nil, fmt.Errorf("unknown route")
	}
	method := "GET"
	var body []byte
	var err error
	if payload != nil {
		method = "POST"
		body, err = json.Marshal(payload)
		if err != nil {
			return nil, err
		}
	}
	req, err := http.NewRequestWithContext(ctx, method, c.base+"/v1/"+route, bytes.NewReader(body))
	if err != nil {
		return nil, err
	}
	req.Header.Set("Authorization", "Bearer "+c.token)
	req.Header.Set("Content-Type", "application/json")
	res, err := c.http.Do(req)
	if err != nil {
		return nil, err
	}
	defer res.Body.Close()
	if res.StatusCode < 200 || res.StatusCode >= 300 {
		return nil, &APIError{res.StatusCode}
	}
	raw, err := io.ReadAll(io.LimitReader(res.Body, 4*1024*1024+1))
	if err != nil {
		return nil, err
	}
	if len(raw) > 4*1024*1024 || !json.Valid(raw) {
		return nil, fmt.Errorf("invalid or oversized response")
	}
	return raw, nil
}
func (c *Client) Health(ctx context.Context) (json.RawMessage, error) {
	return c.Request(ctx, "health", nil)
}
func (c *Client) Capabilities(ctx context.Context) (json.RawMessage, error) {
	return c.Request(ctx, "capabilities", nil)
}
func (c *Client) Embed(ctx context.Context, texts []string) (json.RawMessage, error) {
	return c.Request(ctx, "embed", map[string]any{"texts": texts})
}
