// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io"
	"log/slog"
	"math/rand/v2"
	"net"
	"net/http"
	"net/http/httptest"
	"os"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/train"
	"github.com/jfigge/mindhippo/web"
)

const subsetDir = "../../testdata/mnist-subset"

var (
	trainOnce      sync.Once
	sharedModule   nn.Module
	sharedCfg      model.Config
	trainedErr     error
	sharedClasses  []string
	trainedModelMu sync.Mutex
)

// trainDigitModel trains a small digit classifier exactly once per package run.
//
// A real model rather than random weights: several tests below only mean
// something if the thing behind the endpoint actually classifies. Training it
// once keeps the suite quick.
func trainDigitModel() (nn.Module, model.Config, []string, error) {
	trainedModelMu.Lock()
	defer trainedModelMu.Unlock()

	trainOnce.Do(func() {
		trainSet, err := data.LoadMNIST(subsetDir, data.Train)
		if err != nil {
			trainedErr = err
			return
		}

		sharedCfg = model.Config{
			Inputs: data.MNISTPixels, Outputs: data.MNISTClasses, Hidden: []int{24},
		}
		module, err := model.Build("mlp", sharedCfg, rand.New(rand.NewPCG(42, 7)))
		if err != nil {
			trainedErr = err
			return
		}

		trainer := &train.Trainer{Model: module, Optimizer: nn.NewAdam(module.Parameters(), 0.003)}
		if _, err := trainer.Fit(trainSet, trainSet,
			train.Config{Epochs: 30, BatchSize: 16, Seed: 1}); err != nil {
			trainedErr = err
			return
		}

		sharedClasses = make([]string, data.MNISTClasses)
		for i := range sharedClasses {
			sharedClasses[i] = fmt.Sprint(i)
		}
		sharedModule = module
	})
	return sharedModule, sharedCfg, sharedClasses, trainedErr
}

// trainedStore returns a **fresh** store holding the shared trained model, so a
// test that adds a broken entry cannot affect any other test.
func trainedStore(t *testing.T) *model.Store {
	t.Helper()

	module, cfg, classes, err := trainDigitModel()
	if err != nil {
		t.Fatalf("training the fixture model: %v", err)
	}

	store := model.NewStore()
	store.Add(&model.Loaded{
		Name:   "digits",
		Path:   "digits.mh",
		Module: module,
		Header: &model.Header{
			Architecture: "mlp",
			Config:       cfg,
			Transform:    data.TransformScale255,
			Classes:      classes,
			Provenance:   model.Provenance{Dataset: "mnist-train", TestAccuracy: 0.9},
			Tensors: []model.TensorEntry{
				{Name: "layer0.weight", Shape: []int{784, 24}, Length: 784 * 24},
			},
		},
	})
	return store
}

func newTestServer(t *testing.T, store *model.Store) *httptest.Server {
	t.Helper()

	srv := httptest.NewServer(New(store, Config{}).Handler())
	t.Cleanup(srv.Close)
	return srv
}

// envelope unwraps a response into its data and errors.
func envelope(t *testing.T, body []byte) (data json.RawMessage, errs []string) {
	t.Helper()

	var parsed struct {
		Data   json.RawMessage `json:"data"`
		Errors []string        `json:"errors"`
	}
	if err := json.Unmarshal(body, &parsed); err != nil {
		t.Fatalf("response is not JSON: %v\n%s", err, body)
	}
	return parsed.Data, parsed.Errors
}

func get(t *testing.T, srv *httptest.Server, path string) (int, []byte) {
	t.Helper()

	resp, err := srv.Client().Get(srv.URL + path)
	if err != nil {
		t.Fatalf("GET %s: %v", path, err)
	}
	defer func() { _ = resp.Body.Close() }()

	body := new(bytes.Buffer)
	if _, err := body.ReadFrom(resp.Body); err != nil {
		t.Fatalf("reading body: %v", err)
	}
	return resp.StatusCode, body.Bytes()
}

func post(t *testing.T, srv *httptest.Server, path, contentType string, body []byte) (int, []byte) {
	t.Helper()

	resp, err := srv.Client().Post(srv.URL+path, contentType, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST %s: %v", path, err)
	}
	defer func() { _ = resp.Body.Close() }()

	out := new(bytes.Buffer)
	if _, err := out.ReadFrom(resp.Body); err != nil {
		t.Fatalf("reading body: %v", err)
	}
	return resp.StatusCode, out.Bytes()
}

// --- health and readiness ---

func TestHealthIsUpEvenWithNoModels(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	status, body := get(t, srv, "/v1/health")
	if status != http.StatusOK {
		t.Errorf("status %d, want 200", status)
	}
	payload, _ := envelope(t, body)
	if !strings.Contains(string(payload), "ok") {
		t.Errorf("health payload: %s", payload)
	}
}

func TestReadyDistinguishesUpFromUsable(t *testing.T) {
	// Up with zero models is *not* ready. Conflating the two is how a load
	// balancer routes traffic to a server that can do nothing.
	empty := newTestServer(t, model.NewStore())
	if status, _ := get(t, empty, "/v1/ready"); status != http.StatusServiceUnavailable {
		t.Errorf("empty server ready status %d, want 503", status)
	}
	if status, _ := get(t, empty, "/v1/health"); status != http.StatusOK {
		t.Errorf("empty server health status %d, want 200 — the process is up", status)
	}

	loaded := newTestServer(t, trainedStore(t))
	if status, _ := get(t, loaded, "/v1/ready"); status != http.StatusOK {
		t.Errorf("loaded server ready status %d, want 200", status)
	}
}

// --- model discovery ---

func TestListModels(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))

	status, body := get(t, srv, "/v1/models")
	if status != http.StatusOK {
		t.Fatalf("status %d, want 200", status)
	}

	payload, _ := envelope(t, body)
	var parsed struct {
		Models []modelSummary `json:"models"`
	}
	if err := json.Unmarshal(payload, &parsed); err != nil {
		t.Fatalf("decoding: %v", err)
	}
	if len(parsed.Models) != 1 {
		t.Fatalf("%d models, want 1", len(parsed.Models))
	}

	m := parsed.Models[0]
	if m.Name != "digits" || m.Architecture != "mlp" || m.Status != "ready" {
		t.Errorf("model summary = %+v", m)
	}
	if m.Transform != data.TransformScale255 {
		t.Errorf("transform %q — the server must report how inputs are preprocessed", m.Transform)
	}
	if len(m.Classes) != 10 {
		t.Errorf("%d classes, want 10", len(m.Classes))
	}
	if m.Provenance == nil || m.Provenance.Dataset == "" {
		t.Error("provenance should be reported")
	}
}

func TestGetModel(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))

	status, body := get(t, srv, "/v1/models/digits")
	if status != http.StatusOK {
		t.Fatalf("status %d, want 200", status)
	}
	payload, _ := envelope(t, body)
	if !strings.Contains(string(payload), `"mlp"`) {
		t.Errorf("payload: %s", payload)
	}

	status, body = get(t, srv, "/v1/models/nope")
	if status != http.StatusNotFound {
		t.Errorf("status %d for an unknown model, want 404", status)
	}
	_, errs := envelope(t, body)
	if len(errs) == 0 || !strings.Contains(errs[0], "nope") {
		t.Errorf("errors %v should name the model", errs)
	}
}

func TestABrokenModelIsReportedNotHidden(t *testing.T) {
	store := trainedStore(t)
	store.Add(&model.Loaded{Name: "broken", Path: "broken.mh", Err: os.ErrInvalid})

	srv := newTestServer(t, store)

	status, body := get(t, srv, "/v1/models")
	if status != http.StatusOK {
		t.Fatalf("status %d — one broken model must not fail the listing", status)
	}
	payload, _ := envelope(t, body)
	if !strings.Contains(string(payload), `"error"`) {
		t.Errorf("the broken model should appear with an error status: %s", payload)
	}
	if !strings.Contains(string(payload), `"digits"`) {
		t.Errorf("the working model should still be listed: %s", payload)
	}

	// And predicting against it is 503, not 404 or a panic.
	status, _ = post(t, srv, "/v1/models/broken/predict", "application/json",
		[]byte(`{"pixels":[]}`))
	if status != http.StatusServiceUnavailable {
		t.Errorf("status %d for a broken model, want 503", status)
	}
}

// --- prediction ---

// pixelsOf returns example i of the committed test fixture.
func pixelsOf(t *testing.T, i int) ([]float32, int) {
	t.Helper()

	ds, err := data.LoadMNIST(subsetDir, data.Test)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}
	x, label := ds.Example(i)
	return append([]float32(nil), x.Data()...), label
}

// pngOf renders pixels as a 10x-scale PNG, the way a drawing canvas would.
func pngOf(t *testing.T, pixels []float32) []byte {
	t.Helper()

	const scale = 10
	img := image.NewGray(image.Rect(0, 0, data.MNISTWidth*scale, data.MNISTHeight*scale))
	for row := range data.MNISTHeight {
		for col := range data.MNISTWidth {
			v := uint8(pixels[row*data.MNISTWidth+col] * 255)
			for dy := range scale {
				for dx := range scale {
					img.SetGray(col*scale+dx, row*scale+dy, color.Gray{Y: v})
				}
			}
		}
	}

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}
	return buf.Bytes()
}

func decodePrediction(t *testing.T, body []byte) predictResponse {
	t.Helper()

	payload, errs := envelope(t, body)
	if len(errs) > 0 {
		t.Fatalf("unexpected errors: %v", errs)
	}
	var got predictResponse
	if err := json.Unmarshal(payload, &got); err != nil {
		t.Fatalf("decoding prediction: %v\n%s", err, payload)
	}
	return got
}

// TestAllThreeInputEncodingsAgree is the test that matters most in this file.
//
// Three ways in, one answer. If the JSON pixel path and the image paths ever
// disagree, preprocessing has been implemented twice — the exact failure the
// project's single-implementation rule exists to prevent, and one that would
// otherwise show up only in the browser.
func TestAllThreeInputEncodingsAgree(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))
	pixels, label := pixelsOf(t, 0)
	rendered := pngOf(t, pixels)

	viaPixels := func() predictResponse {
		body, err := json.Marshal(predictRequest{Pixels: pixels})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		status, out := post(t, srv, "/v1/models/digits/predict", "application/json", body)
		if status != http.StatusOK {
			t.Fatalf("pixels: status %d\n%s", status, out)
		}
		return decodePrediction(t, out)
	}()

	viaRawPNG := func() predictResponse {
		status, out := post(t, srv, "/v1/models/digits/predict", "image/png", rendered)
		if status != http.StatusOK {
			t.Fatalf("raw png: status %d\n%s", status, out)
		}
		return decodePrediction(t, out)
	}()

	viaDataURL := func() predictResponse {
		body, err := json.Marshal(predictRequest{
			Image: "data:image/png;base64," + base64.StdEncoding.EncodeToString(rendered),
		})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		status, out := post(t, srv, "/v1/models/digits/predict", "application/json", body)
		if status != http.StatusOK {
			t.Fatalf("data url: status %d\n%s", status, out)
		}
		return decodePrediction(t, out)
	}()

	if viaPixels.Class != viaRawPNG.Class || viaPixels.Class != viaDataURL.Class {
		t.Errorf("the encodings disagree: pixels %d, raw PNG %d, data URL %d — "+
			"the preprocessing paths have diverged",
			viaPixels.Class, viaRawPNG.Class, viaDataURL.Class)
	}
	t.Logf("true label %d; all three encodings said %d (%.1f%%)",
		label, viaPixels.Class, 100*viaPixels.Confidence)
}

func TestPredictReturnsTheWholeDistribution(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))
	pixels, _ := pixelsOf(t, 0)

	body, err := json.Marshal(predictRequest{Pixels: pixels, IncludePreprocessed: true})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	status, out := post(t, srv, "/v1/models/digits/predict", "application/json", body)
	if status != http.StatusOK {
		t.Fatalf("status %d\n%s", status, out)
	}

	got := decodePrediction(t, out)
	if len(got.Probability) != 10 {
		t.Fatalf("%d probabilities, want 10", len(got.Probability))
	}

	var sum float64
	for i, p := range got.Probability {
		if p < 0 || p > 1 {
			t.Errorf("probability %d is %v, outside [0, 1]", i, p)
		}
		sum += p
	}
	if sum < 0.999 || sum > 1.001 {
		t.Errorf("probabilities sum to %v, want 1", sum)
	}
	if got.Confidence != got.Probability[got.Class] {
		t.Errorf("confidence %v does not match the winning probability %v",
			got.Confidence, got.Probability[got.Class])
	}
	if got.Label != fmt.Sprint(got.Class) {
		t.Errorf("label %q does not match class %d", got.Label, got.Class)
	}
	if len(got.Preprocessed) != data.MNISTPixels {
		t.Errorf("include_preprocessed returned %d values, want %d",
			len(got.Preprocessed), data.MNISTPixels)
	}
	if got.Model != "digits" {
		t.Errorf("model %q", got.Model)
	}
}

func TestPredictOmitsPreprocessedUnlessAsked(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))
	pixels, _ := pixelsOf(t, 0)

	body, err := json.Marshal(predictRequest{Pixels: pixels})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	_, out := post(t, srv, "/v1/models/digits/predict", "application/json", body)

	if got := decodePrediction(t, out); got.Preprocessed != nil {
		t.Errorf("preprocessed should be omitted by default, got %d values", len(got.Preprocessed))
	}
}

func TestPredictErrorCases(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))
	valid, _ := pixelsOf(t, 0)

	for _, tc := range []struct {
		name        string
		path        string
		contentType string
		body        []byte
		want        int
	}{
		{"unknown model", "/v1/models/absent/predict", "application/json", []byte(`{"pixels":[0]}`), http.StatusNotFound},
		{"malformed JSON", "/v1/models/digits/predict", "application/json", []byte(`{not json`), http.StatusBadRequest},
		{"empty body", "/v1/models/digits/predict", "application/json", []byte(`{}`), http.StatusBadRequest},
		{"both fields", "/v1/models/digits/predict", "application/json", []byte(`{"pixels":[0.5],"image":"x"}`), http.StatusBadRequest},
		{"wrong pixel count", "/v1/models/digits/predict", "application/json", []byte(`{"pixels":[0.1,0.2]}`), http.StatusUnprocessableEntity},
		{"unsupported type", "/v1/models/digits/predict", "text/plain", []byte(`hello`), http.StatusUnsupportedMediaType},
		{"undecodable image", "/v1/models/digits/predict", "image/png", []byte(`not a png`), http.StatusBadRequest},
		{"bad base64", "/v1/models/digits/predict", "application/json", []byte(`{"image":"!!!not base64!!!"}`), http.StatusBadRequest},
		{"data url without a comma", "/v1/models/digits/predict", "application/json", []byte(`{"image":"data:image/png;base64"}`), http.StatusBadRequest},
	} {
		t.Run(tc.name, func(t *testing.T) {
			status, body := post(t, srv, tc.path, tc.contentType, tc.body)
			if status != tc.want {
				t.Errorf("status %d, want %d\n%s", status, tc.want, body)
			}
			if _, errs := envelope(t, body); len(errs) == 0 {
				t.Errorf("a failure should carry an error message: %s", body)
			}
		})
	}

	// Values outside the range the model was trained on.
	outOfRange := append([]float32(nil), valid...)
	outOfRange[0] = 5
	body, err := json.Marshal(predictRequest{Pixels: outOfRange})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	if status, out := post(t, srv, "/v1/models/digits/predict", "application/json", body); status != http.StatusUnprocessableEntity {
		t.Errorf("out-of-range pixel: status %d, want 422\n%s", status, out)
	}

	// A blank image is a user mistake, not a malformed request.
	blank := pngOf(t, make([]float32, data.MNISTPixels))
	if status, _ := post(t, srv, "/v1/models/digits/predict", "image/png", blank); status != http.StatusUnprocessableEntity {
		t.Errorf("blank image: status %d, want 422", status)
	}
}

func TestPredictRejectsNonFinitePixels(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))

	// NaN cannot be expressed in JSON, so it arrives as a string the decoder
	// rejects — but Inf via a huge literal reaches the range check.
	pixels := make([]string, data.MNISTPixels)
	for i := range pixels {
		pixels[i] = "0.1"
	}
	pixels[0] = "1e400" // overflows float32 and float64 alike
	body := []byte(`{"pixels":[` + strings.Join(pixels, ",") + `]}`)

	status, out := post(t, srv, "/v1/models/digits/predict", "application/json", body)
	if status == http.StatusOK {
		t.Errorf("a non-finite pixel should be rejected, got 200\n%s", out)
	}
}

func TestBodySizeLimit(t *testing.T) {
	srv := httptest.NewServer(New(trainedStore(t), Config{MaxBytes: 512}).Handler())
	t.Cleanup(srv.Close)

	huge := bytes.Repeat([]byte("a"), 4096)
	status, _ := post(t, srv, "/v1/models/digits/predict", "application/json", huge)

	if status != http.StatusRequestEntityTooLarge {
		t.Errorf("status %d for an oversized body, want 413", status)
	}
}

// --- concurrency ---

// TestConcurrentPredictionsAreIdentical asserts the property the whole serving
// design rests on: models are immutable after load, and every tensor operation
// allocates its output rather than writing into its inputs, so a forward pass is
// safe from any number of goroutines at once.
//
// Run under -race, a failure here is a bug in internal/tensor, and it is much
// better found now than in production.
func TestConcurrentPredictionsAreIdentical(t *testing.T) {
	srv := newTestServer(t, trainedStore(t))
	pixels, _ := pixelsOf(t, 0)

	body, err := json.Marshal(predictRequest{Pixels: pixels})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	const workers = 25
	results := make([]predictResponse, workers)

	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()

			resp, postErr := srv.Client().Post(srv.URL+"/v1/models/digits/predict",
				"application/json", bytes.NewReader(body))
			if postErr != nil {
				t.Errorf("worker %d: %v", i, postErr)
				return
			}
			defer func() { _ = resp.Body.Close() }()

			out := new(bytes.Buffer)
			if _, err := out.ReadFrom(resp.Body); err != nil {
				t.Errorf("worker %d: %v", i, err)
				return
			}

			var parsed struct {
				Data predictResponse `json:"data"`
			}
			if err := json.Unmarshal(out.Bytes(), &parsed); err != nil {
				t.Errorf("worker %d: %v", i, err)
				return
			}
			results[i] = parsed.Data
		}()
	}
	wg.Wait()

	for i, got := range results {
		if got.Class != results[0].Class || got.Confidence != results[0].Confidence {
			t.Errorf("worker %d got class %d at %v, worker 0 got class %d at %v — "+
				"concurrent forward passes must be identical",
				i, got.Class, got.Confidence, results[0].Class, results[0].Confidence)
		}
	}
}

// --- documentation ---

// TestEveryRouteIsDocumented enforces the rule that the OpenAPI spec is part of
// the API rather than documentation of it. Add an endpoint without describing
// it and this fails.
func TestEveryRouteIsDocumented(t *testing.T) {
	text := string(web.OpenAPI())

	// Documentation pages describe themselves; the /v1 API is what the spec
	// must cover.
	for _, route := range New(model.NewStore(), Config{}).Routes() {
		method, pattern, found := strings.Cut(route, " ")
		if !found || !strings.HasPrefix(pattern, "/v1/") {
			continue
		}
		if !strings.Contains(text, "\n  "+pattern+":") {
			t.Errorf("route %s %s is not described in openapi.yaml", method, pattern)
		}
		if !strings.Contains(text, strings.ToLower(method)+":") {
			t.Errorf("the spec never mentions the %s method", method)
		}
	}
}

func TestDocsAndSpecAreServed(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	for _, path := range []string{"/docs", "/swagger"} {
		status, body := get(t, srv, path)
		if status != http.StatusOK {
			t.Errorf("GET %s: status %d", path, status)
		}
		if !bytes.Contains(body, []byte("mindhippo API")) {
			t.Errorf("GET %s did not return the reference page", path)
		}
	}

	status, body := get(t, srv, "/openapi.yaml")
	if status != http.StatusOK {
		t.Fatalf("GET /openapi.yaml: status %d", status)
	}
	if !bytes.Contains(body, []byte("openapi: 3.0")) {
		t.Errorf("the spec does not look like OpenAPI:\n%s", body[:min(200, len(body))])
	}
}

func TestDocsCarryAStrictCSP(t *testing.T) {
	// No analytics, no CDN, no outbound requests — enforced, not promised.
	srv := newTestServer(t, model.NewStore())

	resp, err := srv.Client().Get(srv.URL + "/docs")
	if err != nil {
		t.Fatalf("GET /docs: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	csp := resp.Header.Get("Content-Security-Policy")
	for _, want := range []string{"default-src 'self'", "connect-src 'self'"} {
		if !strings.Contains(csp, want) {
			t.Errorf("CSP %q should contain %q", csp, want)
		}
	}
}

func TestRootRedirectsAndUnknownPathsAre404(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	client := &http.Client{
		CheckRedirect: func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse },
	}
	resp, err := client.Get(srv.URL + "/")
	if err != nil {
		t.Fatalf("GET /: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusFound {
		t.Errorf("GET / status %d, want a redirect", resp.StatusCode)
	}

	if status, _ := get(t, srv, "/no/such/thing"); status != http.StatusNotFound {
		t.Errorf("an unknown path returned %d, want 404", status)
	}
}

// --- store ---

func TestBanner(t *testing.T) {
	loaded := New(trainedStore(t), Config{}).Banner()
	for _, want := range []string{"127.0.0.1:8300", "digits", "mlp", "18816"} {
		if !strings.Contains(loaded, want) {
			t.Errorf("banner should mention %q:\n%s", want, loaded)
		}
	}

	empty := New(model.NewStore(), Config{}).Banner()
	if !strings.Contains(empty, "no models loaded") {
		t.Errorf("an empty server should say so:\n%s", empty)
	}

	// Binding a public address must warn: there is no authentication.
	public := New(model.NewStore(), Config{Addr: "0.0.0.0:8300"}).Banner()
	if !strings.Contains(public, "WARNING") {
		t.Errorf("binding a non-loopback address should warn:\n%s", public)
	}

	broken := model.NewStore()
	broken.Add(&model.Loaded{Name: "broken", Err: os.ErrInvalid})
	if got := New(broken, Config{}).Banner(); !strings.Contains(got, "FAILED") {
		t.Errorf("a failed model should be reported in the banner:\n%s", got)
	}
}

func TestIsLoopbackAddr(t *testing.T) {
	for addr, want := range map[string]bool{
		"127.0.0.1:8300": true,
		"localhost:8300": true,
		"[::1]:8300":     true,
		"0.0.0.0:8300":   false,
		":8300":          false,
		"10.0.0.5:8300":  false,
		"127.0.0.1":      true,
	} {
		if got := isLoopbackAddr(addr); got != want {
			t.Errorf("isLoopbackAddr(%q) = %v, want %v", addr, got, want)
		}
	}
}

func TestLoopbackCORS(t *testing.T) {
	srv := newTestServer(t, model.NewStore())

	for origin, allowed := range map[string]bool{
		"http://localhost:8300": true,
		"http://127.0.0.1:5173": true,
		"https://evil.example":  false,
		"http://evil.example":   false,
	} {
		req, err := http.NewRequest(http.MethodGet, srv.URL+"/v1/health", nil)
		if err != nil {
			t.Fatalf("request: %v", err)
		}
		req.Header.Set("Origin", origin)

		resp, err := srv.Client().Do(req)
		if err != nil {
			t.Fatalf("GET: %v", err)
		}
		_ = resp.Body.Close()

		got := resp.Header.Get("Access-Control-Allow-Origin") != ""
		if got != allowed {
			t.Errorf("origin %q allowed=%v, want %v", origin, got, allowed)
		}
	}
}

func TestPanicsBecome500(t *testing.T) {
	// A panic in one handler must not take the server down. Registering a
	// deliberately broken route is the only way to prove the recovery works.
	mux := http.NewServeMux()
	mux.HandleFunc("GET /boom", func(http.ResponseWriter, *http.Request) {
		panic("deliberate")
	})
	handler := recoverPanics(discardLogger(), mux)

	srv := httptest.NewServer(handler)
	t.Cleanup(srv.Close)

	status, body := get(t, srv, "/boom")
	if status != http.StatusInternalServerError {
		t.Errorf("status %d after a panic, want 500", status)
	}
	if _, errs := envelope(t, body); len(errs) == 0 {
		t.Errorf("a recovered panic should still produce an error envelope: %s", body)
	}
}

// discardLogger is a logger that writes nowhere, for tests that only care about
// the response.
func discardLogger() *slog.Logger {
	return slog.New(slog.NewTextHandler(io.Discard, nil))
}

// --- server lifecycle ---

func TestServeShutsDownOnContextCancel(t *testing.T) {
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}

	srv := New(trainedStore(t), Config{Addr: listener.Addr().String()})
	ctx, cancel := context.WithCancel(context.Background())

	done := make(chan error, 1)
	go func() { done <- srv.Serve(ctx, listener) }()

	base := "http://" + listener.Addr().String()
	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		resp, getErr := http.Get(base + "/v1/health")
		if getErr == nil {
			_ = resp.Body.Close()
			break
		}
		time.Sleep(20 * time.Millisecond)
	}

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("Serve returned %v after cancellation, want nil", err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("Serve did not return after its context was cancelled")
	}

	// In-flight requests were drained and the port is released.
	if _, err := http.Get(base + "/v1/health"); err == nil {
		t.Error("the server still answers after shutdown")
	}
}

func TestListenAndServeReportsABadAddress(t *testing.T) {
	srv := New(model.NewStore(), Config{Addr: "not-an-address"})

	if err := srv.ListenAndServe(context.Background()); err == nil {
		t.Error("an unbindable address should be an error")
	}
}

func TestListenAndServeShutsDown(t *testing.T) {
	srv := New(model.NewStore(), Config{Addr: "127.0.0.1:0"})

	ctx, cancel := context.WithTimeout(context.Background(), 300*time.Millisecond)
	defer cancel()

	if err := srv.ListenAndServe(ctx); err != nil {
		t.Errorf("ListenAndServe returned %v, want nil after the context expired", err)
	}
}

// --- small helpers ---

func TestLabelForFallsBackToTheIndex(t *testing.T) {
	header := &model.Header{Classes: []string{"cat", "dog"}}

	if got := labelFor(header, 1); got != "dog" {
		t.Errorf("labelFor(1) = %q, want %q", got, "dog")
	}
	// A class beyond the label list should still name something.
	if got := labelFor(header, 7); got != "7" {
		t.Errorf("labelFor(7) = %q, want %q", got, "7")
	}
	if got := labelFor(header, -1); got != "-1" {
		t.Errorf("labelFor(-1) = %q, want %q", got, "-1")
	}
}

func TestInputErrorCarriesItsStatusAndCause(t *testing.T) {
	cause := errors.New("underlying")
	err := &inputError{status: http.StatusTeapot, err: cause}

	if got := statusForInputError(err); got != http.StatusTeapot {
		t.Errorf("status = %d, want %d", got, http.StatusTeapot)
	}
	if !errors.Is(err, cause) {
		t.Error("the cause should be unwrappable")
	}
	// A plain error defaults to 400.
	if got := statusForInputError(errors.New("plain")); got != http.StatusBadRequest {
		t.Errorf("plain error status = %d, want 400", got)
	}
}

func TestWriteJSONReportsAnUnencodableValue(t *testing.T) {
	// A channel cannot be marshalled. The response must still be a well-formed
	// error envelope rather than a 200 with a truncated body.
	rec := httptest.NewRecorder()
	writeJSON(rec, http.StatusOK, make(chan int))

	if rec.Code != http.StatusInternalServerError {
		t.Errorf("status %d, want 500", rec.Code)
	}
	if !strings.Contains(rec.Body.String(), "errors") {
		t.Errorf("body should be an error envelope: %s", rec.Body.String())
	}
}
