// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"bytes"
	"encoding/json"
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/jfigge/mindhippo/internal/data"
)

// trainFixture trains a small model on the committed subset and returns its
// path. Two epochs is enough to exercise every step of the pipeline; accuracy
// is asserted properly in internal/train.
func trainFixture(t *testing.T) string {
	t.Helper()

	path := filepath.Join(t.TempDir(), "fixture.mh")
	out, err := run(t, "train", "mlp",
		"--data", subsetDir,
		"--epochs", "2",
		"--batch", "16",
		"--hidden", "16",
		"--seed", "42",
		"--out", path)
	if err != nil {
		t.Fatalf("train: %v\n%s", err, out)
	}
	return path
}

func TestTrainWritesAModel(t *testing.T) {
	path := filepath.Join(t.TempDir(), "m.mh")

	out, err := run(t, "train", "mlp",
		"--data", subsetDir, "--epochs", "2", "--batch", "16", "--hidden", "8",
		"--seed", "7", "--out", path)
	if err != nil {
		t.Fatalf("train: %v\n%s", err, out)
	}

	// The run should report what it built, what it did, and how it went.
	for _, want := range []string{
		"Dense(784, 8)", "ReLU", "Dense(8, 10)", "total",
		"training on 100 examples", "epoch   1", "epoch   2",
		"predicted", "actual", "wrote", "final: test accuracy",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("training output should contain %q:\n%s", want, out)
		}
	}

	info, err := os.Stat(path)
	if err != nil {
		t.Fatalf("model file: %v", err)
	}
	if info.Size() < 1000 {
		t.Errorf("model file is only %d bytes", info.Size())
	}
}

func TestTrainIsReproducible(t *testing.T) {
	extract := func(out string) string {
		i := strings.Index(out, "final: test accuracy")
		if i < 0 {
			t.Fatalf("no final line in:\n%s", out)
		}
		// Trim the trailing wall-clock time, which of course varies.
		line := out[i:]
		if j := strings.Index(line, ", "); j > 0 {
			return line[:j]
		}
		return line
	}

	dir := t.TempDir()
	first, err := run(t, "train", "mlp", "--data", subsetDir, "--epochs", "2",
		"--batch", "16", "--hidden", "8", "--seed", "99",
		"--out", filepath.Join(dir, "a.mh"))
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	second, err := run(t, "train", "mlp", "--data", subsetDir, "--epochs", "2",
		"--batch", "16", "--hidden", "8", "--seed", "99",
		"--out", filepath.Join(dir, "b.mh"))
	if err != nil {
		t.Fatalf("train: %v", err)
	}

	if extract(first) != extract(second) {
		t.Errorf("the same seed gave different results:\n %s\n %s",
			extract(first), extract(second))
	}
}

func TestTrainRejectsUnknownArchitecture(t *testing.T) {
	_, err := run(t, "train", "transformer-9000", "--data", subsetDir)
	if err == nil {
		t.Fatal("an unknown architecture should be an error")
	}
	if !strings.Contains(err.Error(), "mlp") {
		t.Errorf("error %q should list the known architectures", err)
	}
}

func TestTrainReportsAMissingDataset(t *testing.T) {
	_, err := run(t, "train", "mlp", "--data", t.TempDir(), "--epochs", "1")
	if err == nil {
		t.Fatal("training without data should be an error")
	}
	if !strings.Contains(err.Error(), "make dataset") {
		t.Errorf("error %q should name the command that fetches the data", err)
	}
}

func TestTrainLimitTrimsTheDataset(t *testing.T) {
	out, err := run(t, "train", "mlp", "--data", subsetDir, "--epochs", "1",
		"--batch", "8", "--hidden", "8", "--limit", "40",
		"--out", filepath.Join(t.TempDir(), "m.mh"))
	if err != nil {
		t.Fatalf("train: %v", err)
	}
	if !strings.Contains(out, "training on 40 examples") {
		t.Errorf("--limit should trim the dataset:\n%s", out)
	}
}

// --- model inspection ---

func TestModelInspect(t *testing.T) {
	path := trainFixture(t)

	out, err := run(t, "model", "inspect", path)
	if err != nil {
		t.Fatalf("model inspect: %v", err)
	}

	for _, want := range []string{
		"architecture:", "mlp", "784 inputs", "parameters:", "scale255",
		"seed:", "42", "train accuracy:", "test accuracy:",
		"layer0.weight", "layer0.bias",
	} {
		if !strings.Contains(out, want) {
			t.Errorf("inspect output should contain %q:\n%s", want, out)
		}
	}
}

func TestModelInspectJSON(t *testing.T) {
	path := trainFixture(t)

	out, err := run(t, "model", "inspect", path, "--format", "json")
	if err != nil {
		t.Fatalf("model inspect --format json: %v", err)
	}

	var header struct {
		Architecture string `json:"architecture"`
		Transform    string `json:"transform"`
		Provenance   struct {
			Seed    uint64 `json:"seed"`
			Dataset string `json:"dataset"`
		} `json:"provenance"`
		Tensors []struct {
			Name  string `json:"name"`
			Shape []int  `json:"shape"`
		} `json:"tensors"`
	}
	if err := json.Unmarshal([]byte(out), &header); err != nil {
		t.Fatalf("output is not JSON: %v\n%s", err, out)
	}

	if header.Architecture != "mlp" || header.Transform != "scale255" {
		t.Errorf("header = %+v", header)
	}
	if header.Provenance.Seed != 42 {
		t.Errorf("seed = %d, want 42", header.Provenance.Seed)
	}
	if len(header.Tensors) != 4 {
		t.Errorf("%d tensors, want 4", len(header.Tensors))
	}
}

func TestModelInspectRejectsRubbish(t *testing.T) {
	path := filepath.Join(t.TempDir(), "not-a-model.mh")
	if err := os.WriteFile(path, []byte("hello"), 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}

	if _, err := run(t, "model", "inspect", path); err == nil {
		t.Error("a file that is not a model should be an error")
	}
	if _, err := run(t, "model", "inspect", filepath.Join(t.TempDir(), "absent")); err == nil {
		t.Error("a missing file should be an error")
	}
}

func TestModelList(t *testing.T) {
	path := trainFixture(t)
	dir := filepath.Dir(path)

	out, err := run(t, "model", "list", dir)
	if err != nil {
		t.Fatalf("model list: %v", err)
	}
	for _, want := range []string{"MODEL", "ARCHITECTURE", "mlp", "fixture.mh"} {
		if !strings.Contains(out, want) {
			t.Errorf("list output should contain %q:\n%s", want, out)
		}
	}

	// An unreadable file must not hide the readable ones.
	if err := os.WriteFile(filepath.Join(dir, "broken.mh"), []byte("nope"), 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}
	out, err = run(t, "model", "list", dir)
	if err != nil {
		t.Fatalf("model list with a broken file: %v", err)
	}
	if !strings.Contains(out, "unreadable") {
		t.Errorf("a broken model should be reported, not hidden:\n%s", out)
	}
	if !strings.Contains(out, "fixture.mh") {
		t.Errorf("the readable model should still be listed:\n%s", out)
	}
}

func TestModelListEmptyDirectory(t *testing.T) {
	out, err := run(t, "model", "list", t.TempDir())
	if err != nil {
		t.Fatalf("model list: %v", err)
	}
	if !strings.Contains(out, "no .mh files") {
		t.Errorf("an empty directory should say so:\n%s", out)
	}
}

func TestModelArchitectures(t *testing.T) {
	out, err := run(t, "model", "architectures")
	if err != nil {
		t.Fatalf("model architectures: %v", err)
	}
	if !strings.Contains(out, "mlp") {
		t.Errorf("mlp should be listed:\n%s", out)
	}

	out, err = run(t, "model", "architectures", "--format", "json")
	if err != nil {
		t.Fatalf("model architectures --format json: %v", err)
	}
	var names []string
	if err := json.Unmarshal([]byte(out), &names); err != nil {
		t.Fatalf("output is not JSON: %v\n%s", err, out)
	}
	if len(names) == 0 {
		t.Error("no architectures listed")
	}
}

// --- prediction ---

func TestPredictFromDatasetIndex(t *testing.T) {
	path := trainFixture(t)

	out, err := run(t, "predict", "--model", path,
		"--dataset-index", "0", "--data", subsetDir, "--part", "test")
	if err != nil {
		t.Fatalf("predict: %v", err)
	}
	if !strings.Contains(out, "prediction:") || !strings.Contains(out, "confident") {
		t.Errorf("predict output:\n%s", out)
	}
}

func TestPredictJSONIsAFullDistribution(t *testing.T) {
	path := trainFixture(t)

	out, err := run(t, "predict", "--model", path,
		"--dataset-index", "0", "--data", subsetDir, "--format", "json")
	if err != nil {
		t.Fatalf("predict --format json: %v", err)
	}

	var got prediction
	if err := json.Unmarshal([]byte(out), &got); err != nil {
		t.Fatalf("output is not JSON: %v\n%s", err, out)
	}

	if len(got.Probability) != 10 {
		t.Fatalf("%d probabilities, want 10", len(got.Probability))
	}
	var sum float64
	for _, p := range got.Probability {
		if p < 0 || p > 1 {
			t.Errorf("probability %v outside [0, 1]", p)
		}
		sum += p
	}
	if sum < 0.999 || sum > 1.001 {
		t.Errorf("probabilities sum to %v, want 1", sum)
	}
	if got.Confidence != got.Probability[got.Class] {
		t.Errorf("confidence %v does not match the predicted class's probability %v",
			got.Confidence, got.Probability[got.Class])
	}
	if got.Micros < 0 {
		t.Errorf("inference took %d microseconds", got.Micros)
	}
}

// TestPredictFromAnImageEndToEnd covers the whole path a user takes: train,
// save, load, decode a PNG, preprocess it exactly as the training data was
// preprocessed, and classify.
func TestPredictFromAnImageEndToEnd(t *testing.T) {
	modelPath := trainFixture(t)

	// Render a real MNIST digit into a PNG at ten times its size, as a drawing
	// canvas would produce.
	ds, err := data.LoadMNIST(subsetDir, data.Test)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}
	example, label := ds.Example(0)

	const scale = 10
	canvas := image.NewGray(image.Rect(0, 0, data.MNISTWidth*scale, data.MNISTHeight*scale))
	for row := range data.MNISTHeight {
		for col := range data.MNISTWidth {
			v := uint8(example.Data()[row*data.MNISTWidth+col] * 255)
			for dy := range scale {
				for dx := range scale {
					canvas.SetGray(col*scale+dx, row*scale+dy, color.Gray{Y: v})
				}
			}
		}
	}

	imagePath := filepath.Join(t.TempDir(), "digit.png")
	f, err := os.Create(imagePath)
	if err != nil {
		t.Fatalf("create: %v", err)
	}
	if err := png.Encode(f, canvas); err != nil {
		_ = f.Close()
		t.Fatalf("encode: %v", err)
	}
	if err := f.Close(); err != nil {
		t.Fatalf("close: %v", err)
	}

	// Classify the image, and separately classify the same example straight from
	// the dataset. The two paths must agree — that is the train/serve skew check
	// made concrete, and the reason there is only one preprocessing
	// implementation.
	fromImage, err := run(t, "predict", "--model", modelPath, imagePath, "--format", "json")
	if err != nil {
		t.Fatalf("predict from image: %v", err)
	}
	fromDataset, err := run(t, "predict", "--model", modelPath,
		"--dataset-index", "0", "--data", subsetDir, "--part", "test", "--format", "json")
	if err != nil {
		t.Fatalf("predict from dataset: %v", err)
	}

	var viaImage, viaDataset prediction
	if err := json.Unmarshal([]byte(fromImage), &viaImage); err != nil {
		t.Fatalf("image result is not JSON: %v", err)
	}
	if err := json.Unmarshal([]byte(fromDataset), &viaDataset); err != nil {
		t.Fatalf("dataset result is not JSON: %v", err)
	}

	if viaImage.Class != viaDataset.Class {
		t.Errorf("the same digit classified as %d from a PNG and %d from the dataset — "+
			"the preprocessing paths have diverged", viaImage.Class, viaDataset.Class)
	}
	t.Logf("true label %d; from PNG %d (%.1f%%), from dataset %d (%.1f%%)",
		label, viaImage.Class, 100*viaImage.Confidence,
		viaDataset.Class, 100*viaDataset.Confidence)
}

func TestPredictFromStdin(t *testing.T) {
	modelPath := trainFixture(t)

	img := image.NewGray(image.Rect(0, 0, 100, 100))
	for y := 20; y < 80; y++ {
		for x := 40; x < 60; x++ {
			img.SetGray(x, y, color.Gray{Y: 255})
		}
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("encode: %v", err)
	}

	// Swap stdin for the encoded image.
	tmp, err := os.CreateTemp(t.TempDir(), "stdin")
	if err != nil {
		t.Fatalf("temp: %v", err)
	}
	if _, err := tmp.Write(buf.Bytes()); err != nil {
		t.Fatalf("write: %v", err)
	}
	if _, err := tmp.Seek(0, 0); err != nil {
		t.Fatalf("seek: %v", err)
	}

	original := os.Stdin
	t.Cleanup(func() { os.Stdin = original })
	os.Stdin = tmp

	if _, err := run(t, "predict", "--model", modelPath, "-"); err != nil {
		t.Fatalf("predict from stdin: %v", err)
	}
}

func TestPredictShowDrawsTheInput(t *testing.T) {
	path := trainFixture(t)

	out, err := run(t, "predict", "--model", path,
		"--dataset-index", "0", "--data", subsetDir, "--show")
	if err != nil {
		t.Fatalf("predict --show: %v", err)
	}
	if !strings.Contains(out, "@@") {
		t.Errorf("--show should draw the input:\n%s", out)
	}
}

func TestPredictRejectsBadInput(t *testing.T) {
	path := trainFixture(t)

	if _, err := run(t, "predict", "--model", path); err == nil {
		t.Error("predict with no input should be an error")
	}
	if _, err := run(t, "predict", "--model", path,
		"--dataset-index", "9999", "--data", subsetDir); err == nil {
		t.Error("an out-of-range index should be an error")
	}
	if _, err := run(t, "predict", "--model", path, "/no/such/image.png"); err == nil {
		t.Error("a missing image should be an error")
	}
	if _, err := run(t, "predict", "--model", filepath.Join(t.TempDir(), "absent.mh"),
		"--dataset-index", "0", "--data", subsetDir); err == nil {
		t.Error("a missing model should be an error")
	}
	if _, err := run(t, "predict", "--model", path, "--dataset-index", "0",
		"--data", subsetDir, "--format", "yaml"); err == nil {
		t.Error("an unknown format should be an error")
	}
}

func TestHumanBytes(t *testing.T) {
	for n, want := range map[int64]string{
		0:       "0 B",
		512:     "512 B",
		1024:    "1.0 KB",
		1536:    "1.5 KB",
		1 << 20: "1.0 MB",
		1 << 30: "1.0 GB",
	} {
		if got := humanBytes(n); got != want {
			t.Errorf("humanBytes(%d) = %q, want %q", n, got, want)
		}
	}
}

func TestBar(t *testing.T) {
	if got := bar(0); strings.Contains(got, "#") {
		t.Errorf("bar(0) = %q, want no filled cells", got)
	}
	if got := bar(1); strings.Contains(got, ".") {
		t.Errorf("bar(1) = %q, want no empty cells", got)
	}
	if got := len(bar(0.5)); got != 32 {
		t.Errorf("bar width = %d, want 32", got)
	}
	// Out-of-range input must not panic or produce a negative repeat count.
	_ = bar(-1)
	_ = bar(2)
}
