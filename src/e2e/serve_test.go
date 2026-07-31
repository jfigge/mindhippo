//go:build e2e

// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package e2e

import (
	"bytes"
	"context"
	"encoding/base64"
	"encoding/json"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"math/rand/v2"
	"net"
	"net/http"
	"path/filepath"
	"testing"
	"time"

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/httpapi"
	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models"
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/train"
)

// The end-to-end suite: the whole stack, the way a user drives it.
//
// Train a model on the committed fixture, write it to a real .mh file, start a
// real server on a real port, and classify over real HTTP through every
// supported input encoding — then assert the answers match the in-process model
// exactly.
//
// Everything here is also covered by unit tests somewhere. The point of running
// it again through the front door is that unit tests can all pass while the
// pieces fail to fit together.

const subsetDir = "../testdata/mnist-subset"

// trainAndSave produces a real model file, the way `mindhippo train` does.
func trainAndSave(t *testing.T, dir string) (nn.Module, string) {
	t.Helper()

	trainSet, err := data.LoadMNIST(subsetDir, data.Train)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}

	cfg := model.Config{Inputs: data.MNISTPixels, Outputs: data.MNISTClasses, Hidden: []int{24}}
	module, err := model.Build("mlp", cfg, rand.New(rand.NewPCG(42, 7)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	trainer := &train.Trainer{Model: module, Optimizer: nn.NewAdam(module.Parameters(), 0.003)}
	if _, err := trainer.Fit(trainSet, trainSet,
		train.Config{Epochs: 25, BatchSize: 16, Seed: 1}); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	classes := make([]string, data.MNISTClasses)
	for i := range classes {
		classes[i] = fmt.Sprint(i)
	}

	path := filepath.Join(dir, "digits.mh")
	if err := model.SaveFile(path, module, model.Header{
		Architecture: "mlp",
		Config:       cfg,
		Transform:    data.TransformScale255,
		Classes:      classes,
		Provenance:   model.Provenance{Dataset: "mnist-train", Seed: 1, TestAccuracy: 0.9},
	}); err != nil {
		t.Fatalf("SaveFile: %v", err)
	}
	return module, path
}

// startServer runs a real server on a free port and returns its base URL.
func startServer(t *testing.T, modelsDir string) string {
	t.Helper()

	store, err := model.LoadDir(modelsDir)
	if err != nil {
		t.Fatalf("LoadDir: %v", err)
	}
	if store.Usable() != 1 {
		t.Fatalf("expected one usable model, got %d of %d", store.Usable(), store.Len())
	}

	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}

	srv := httpapi.New(store, httpapi.Config{Addr: listener.Addr().String()})
	ctx, cancel := context.WithCancel(context.Background())

	done := make(chan error, 1)
	go func() { done <- srv.Serve(ctx, listener) }()

	t.Cleanup(func() {
		cancel()
		select {
		case err := <-done:
			if err != nil {
				t.Errorf("server stopped with: %v", err)
			}
		case <-time.After(15 * time.Second):
			t.Error("server did not shut down within 15 seconds")
		}
	})

	base := "http://" + listener.Addr().String()
	waitReady(t, base)
	return base
}

func waitReady(t *testing.T, base string) {
	t.Helper()

	deadline := time.Now().Add(10 * time.Second)
	for time.Now().Before(deadline) {
		resp, err := http.Get(base + "/v1/ready")
		if err == nil {
			_ = resp.Body.Close()
			if resp.StatusCode == http.StatusOK {
				return
			}
		}
		time.Sleep(20 * time.Millisecond)
	}
	t.Fatal("server never became ready")
}

type prediction struct {
	Class       int       `json:"class"`
	Label       string    `json:"label"`
	Confidence  float64   `json:"confidence"`
	Probability []float64 `json:"probabilities"`
}

func predict(t *testing.T, base, contentType string, body []byte) prediction {
	t.Helper()

	resp, err := http.Post(base+"/v1/models/digits/predict", contentType, bytes.NewReader(body))
	if err != nil {
		t.Fatalf("POST predict: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	out := new(bytes.Buffer)
	if _, err := out.ReadFrom(resp.Body); err != nil {
		t.Fatalf("reading body: %v", err)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("status %d: %s", resp.StatusCode, out)
	}

	var envelope struct {
		Data prediction `json:"data"`
	}
	if err := json.Unmarshal(out.Bytes(), &envelope); err != nil {
		t.Fatalf("decoding: %v\n%s", err, out)
	}
	return envelope.Data
}

func TestTrainServePredict(t *testing.T) {
	dir := t.TempDir()
	module, _ := trainAndSave(t, dir)
	base := startServer(t, dir)

	testSet, err := data.LoadMNIST(subsetDir, data.Test)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}

	agreed, correct := 0, 0
	for i := range 20 {
		x, label := testSet.Example(i)
		pixels := append([]float32(nil), x.Data()...)

		// What the in-process model says.
		inProcess := module.Forward(x.Reshape(1, x.Len())).Argmax(1)[0]

		// What the server says, over HTTP.
		body, err := json.Marshal(map[string]any{"pixels": pixels})
		if err != nil {
			t.Fatalf("marshal: %v", err)
		}
		got := predict(t, base, "application/json", body)

		if got.Class == inProcess {
			agreed++
		} else {
			t.Errorf("example %d: server said %d, in-process model said %d",
				i, got.Class, inProcess)
		}
		if got.Class == label {
			correct++
		}
	}

	if agreed != 20 {
		t.Errorf("the server agreed with the in-process model on %d of 20", agreed)
	}
	// Sanity, not a benchmark: a model trained on 100 examples should still beat
	// the 10% chance line by a wide margin.
	if correct < 12 {
		t.Errorf("only %d of 20 correct — something is wrong end to end", correct)
	}
	t.Logf("server matched the in-process model on all 20; %d of 20 correct", correct)
}

func TestEveryInputEncodingOverHTTP(t *testing.T) {
	dir := t.TempDir()
	trainAndSave(t, dir)
	base := startServer(t, dir)

	testSet, err := data.LoadMNIST(subsetDir, data.Test)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}
	x, label := testSet.Example(0)
	pixels := append([]float32(nil), x.Data()...)

	// Render the same digit as a PNG at ten times its size, as a canvas would.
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
	var rendered bytes.Buffer
	if err := png.Encode(&rendered, img); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}

	pixelBody, err := json.Marshal(map[string]any{"pixels": pixels})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}
	dataURLBody, err := json.Marshal(map[string]any{
		"image": "data:image/png;base64," + base64.StdEncoding.EncodeToString(rendered.Bytes()),
	})
	if err != nil {
		t.Fatalf("marshal: %v", err)
	}

	viaPixels := predict(t, base, "application/json", pixelBody)
	viaRawPNG := predict(t, base, "image/png", rendered.Bytes())
	viaDataURL := predict(t, base, "application/json", dataURLBody)

	if viaPixels.Class != viaRawPNG.Class || viaPixels.Class != viaDataURL.Class {
		t.Errorf("encodings disagree over HTTP: pixels %d, raw PNG %d, data URL %d",
			viaPixels.Class, viaRawPNG.Class, viaDataURL.Class)
	}
	t.Logf("true label %d; all three encodings agreed on %d (%.1f%%)",
		label, viaPixels.Class, 100*viaPixels.Confidence)
}

func TestServerSurfacesModelMetadata(t *testing.T) {
	dir := t.TempDir()
	trainAndSave(t, dir)
	base := startServer(t, dir)

	resp, err := http.Get(base + "/v1/models")
	if err != nil {
		t.Fatalf("GET /v1/models: %v", err)
	}
	defer func() { _ = resp.Body.Close() }()

	var envelope struct {
		Data struct {
			Models []struct {
				Name       string   `json:"name"`
				Transform  string   `json:"transform"`
				Classes    []string `json:"classes"`
				Parameters int      `json:"parameters"`
				Status     string   `json:"status"`
			} `json:"models"`
		} `json:"data"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&envelope); err != nil {
		t.Fatalf("decoding: %v", err)
	}

	if len(envelope.Data.Models) != 1 {
		t.Fatalf("%d models, want 1", len(envelope.Data.Models))
	}
	m := envelope.Data.Models[0]
	if m.Name != "digits" || m.Status != "ready" {
		t.Errorf("model = %+v", m)
	}
	if m.Transform != data.TransformScale255 {
		t.Errorf("transform %q — a client needs to know how inputs are preprocessed", m.Transform)
	}
	if len(m.Classes) != 10 {
		t.Errorf("%d classes, want 10", len(m.Classes))
	}
	// 784*24 + 24 + 24*10 + 10
	if want := 784*24 + 24 + 24*10 + 10; m.Parameters != want {
		t.Errorf("parameters %d, want %d", m.Parameters, want)
	}
}

func TestGracefulShutdownDrains(t *testing.T) {
	dir := t.TempDir()
	trainAndSave(t, dir)

	store, err := model.LoadDir(dir)
	if err != nil {
		t.Fatalf("LoadDir: %v", err)
	}
	listener, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatalf("listen: %v", err)
	}

	srv := httpapi.New(store, httpapi.Config{Addr: listener.Addr().String()})
	ctx, cancel := context.WithCancel(context.Background())

	done := make(chan error, 1)
	go func() { done <- srv.Serve(ctx, listener) }()

	base := "http://" + listener.Addr().String()
	waitReady(t, base)

	cancel()
	select {
	case err := <-done:
		if err != nil {
			t.Errorf("shutdown returned %v, want nil", err)
		}
	case <-time.After(15 * time.Second):
		t.Fatal("server did not shut down")
	}

	// And it really is closed.
	if _, err := http.Get(base + "/v1/health"); err == nil {
		t.Error("the server still answers after shutdown")
	}
}
