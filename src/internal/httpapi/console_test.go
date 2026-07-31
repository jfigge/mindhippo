// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"encoding/json"
	"net/http"
	"strings"
	"testing"

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/model"
)

func TestConsoleIsServed(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))

	status, body := get(t, srv, "/ui")
	if status != http.StatusOK {
		t.Fatalf("GET /ui: status %d", status)
	}
	for _, want := range []string{"mindhippo", "draw-canvas", "/ui/scripts/app.js"} {
		if !strings.Contains(string(body), want) {
			t.Errorf("the console page should contain %q", want)
		}
	}
}

func TestConsoleAssetsAreServedWithTheRightTypes(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	for path, wantType := range map[string]string{
		"/ui/styles/app.css":    "text/css",
		"/ui/styles/theme.css":  "text/css",
		"/ui/scripts/app.js":    "text/javascript",
		"/ui/scripts/canvas.js": "text/javascript",
		"/ui/scripts/stroke.js": "text/javascript",
		"/ui/scripts/format.js": "text/javascript",
		"/ui/scripts/views.js":  "text/javascript",
		"/ui/scripts/api.js":    "text/javascript",
	} {
		resp, err := srv.Client().Get(srv.URL + path)
		if err != nil {
			t.Fatalf("GET %s: %v", path, err)
		}
		_ = resp.Body.Close()

		if resp.StatusCode != http.StatusOK {
			t.Errorf("GET %s: status %d", path, resp.StatusCode)
			continue
		}
		if got := resp.Header.Get("Content-Type"); !strings.HasPrefix(got, wantType) {
			t.Errorf("GET %s: content type %q, want %q", path, got, wantType)
		}
	}
}

func TestConsoleRejectsPathTraversal(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	for _, path := range []string{
		"/ui/../../etc/passwd",
		"/ui/%2e%2e%2f%2e%2e%2fetc%2fpasswd",
		"/ui/nonexistent.js",
		"/ui/scripts/",
	} {
		status, _ := get(t, srv, path)
		if status == http.StatusOK {
			t.Errorf("GET %s returned 200; it should not resolve to anything", path)
		}
	}
}

func TestConsoleCarriesAStrictCSP(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	resp, err := srv.Client().Get(srv.URL + "/ui")
	if err != nil {
		t.Fatalf("GET /ui: %v", err)
	}
	_ = resp.Body.Close()

	csp := resp.Header.Get("Content-Security-Policy")
	for _, want := range []string{"default-src 'self'", "connect-src 'self'", "base-uri 'none'"} {
		if !strings.Contains(csp, want) {
			t.Errorf("CSP %q should contain %q", csp, want)
		}
	}
}

func TestRootRedirectsToTheConsole(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	client := &http.Client{
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	resp, err := client.Get(srv.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	_ = resp.Body.Close()

	if got := resp.Header.Get("Location"); got != "/ui" {
		t.Errorf("GET / redirects to %q, want %q", got, "/ui")
	}
}

// TestPredictReturnsActivations covers what the console's hidden-layer strip
// needs: the outputs of the layer before the final one.
func TestPredictReturnsActivations(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))
	pixels, _ := pixelsOf(t, 0)

	body, err := json.Marshal(predictRequest{
		Pixels:              pixels,
		IncludeActivations:  true,
		IncludePreprocessed: true,
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	status, out := post(t, srv, "/v1/models/digits/predict", "application/json", body)
	if status != http.StatusOK {
		t.Fatalf("status %d\n%s", status, out)
	}

	got := decodePrediction(t, out)
	// The fixture model's hidden layer is 24 units wide.
	if len(got.Activations) != 24 {
		t.Fatalf("%d activations, want 24", len(got.Activations))
	}

	// After a ReLU, activations are non-negative and typically sparse — roughly
	// half the units silent. Both properties are worth asserting: a negative
	// value would mean the strip is reading the wrong layer.
	silent := 0
	for i, v := range got.Activations {
		if v < 0 {
			t.Errorf("activation %d is %v; a post-ReLU value cannot be negative", i, v)
		}
		if v == 0 {
			silent++
		}
	}
	if silent == 0 {
		t.Error("no unit is silent — that is not what a ReLU layer looks like")
	}
	if silent == len(got.Activations) {
		t.Error("every unit is silent — the layer is dead")
	}

	if len(got.Preprocessed) != data.MNISTPixels {
		t.Errorf("%d preprocessed values, want %d", len(got.Preprocessed), data.MNISTPixels)
	}
}

func TestActivationsAreOmittedUnlessAsked(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))
	pixels, _ := pixelsOf(t, 0)

	body, err := json.Marshal(predictRequest{Pixels: pixels})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	_, out := post(t, srv, "/v1/models/digits/predict", "application/json", body)

	if got := decodePrediction(t, out); got.Activations != nil {
		t.Errorf("activations should be omitted by default, got %d", len(got.Activations))
	}
}

func TestContentTypeOf(t *testing.T) {
	for name, want := range map[string]string{
		"a.css":  "text/css; charset=utf-8",
		"a.js":   "text/javascript; charset=utf-8",
		"a.html": "text/html; charset=utf-8",
		"a.svg":  "image/svg+xml",
		"a.png":  "image/png",
		"a.bin":  "application/octet-stream",
		"a":      "application/octet-stream",
	} {
		if got := contentTypeOf(name); got != want {
			t.Errorf("contentTypeOf(%q) = %q, want %q", name, got, want)
		}
	}
}
