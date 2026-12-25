package zuimclient

import (
	"context"
	"errors"
	"os"
	"strings"
	"testing"
	"time"
)

func TestInterop(t *testing.T) {
	base := os.Getenv("ZUIM_TEST_URL")
	if base == "" {
		t.Skip("run scripts/test_interop.py")
	}
	c, e := New(base, os.Getenv("ZUIM_API_TOKEN"), 10*time.Second)
	if e != nil {
		t.Fatal(e)
	}
	ctx := context.Background()
	r, e := c.Health(ctx)
	if e != nil || !strings.Contains(string(r), "ok") {
		t.Fatalf("health %s %v", r, e)
	}
	r, e = c.Capabilities(ctx)
	if e != nil || !strings.Contains(string(r), "synthetic_test") {
		t.Fatalf("capabilities %s %v", r, e)
	}
	r, e = c.Embed(ctx, []string{"မြန်မာ"})
	if e != nil || !strings.Contains(string(r), "မြန်မာ") {
		t.Fatalf("embed %s %v", r, e)
	}
	_, e = c.Embed(ctx, []string{})
	var ae *APIError
	if !errors.As(e, &ae) || ae.Status != 400 {
		t.Fatalf("expected 400: %v", e)
	}
	bad, _ := New(base, "wrong", 10*time.Second)
	_, e = bad.Health(ctx)
	if !errors.As(e, &ae) || ae.Status != 401 {
		t.Fatalf("expected 401: %v", e)
	}
}
