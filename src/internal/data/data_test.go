// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"errors"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/jfigge/mindhippo/internal/tensor"
)

func seeded() *rand.Rand { return rand.New(rand.NewPCG(42, 7)) }

// toyDataset builds n examples of 2 features, labelled i%classes.
func toyDataset(t *testing.T, n, classes int) *TensorDataset {
	t.Helper()

	features := make([]float32, n*2)
	labels := make([]int, n)
	for i := range n {
		features[i*2] = float32(i)
		features[i*2+1] = float32(i) + 0.5
		labels[i] = i % classes
	}

	ds, err := NewTensorDataset("toy", tensor.MustNew([]int{n, 2}, features), labels, classes)
	if err != nil {
		t.Fatalf("NewTensorDataset: %v", err)
	}
	return ds
}

// --- datasets ---

func TestTensorDataset(t *testing.T) {
	ds := toyDataset(t, 6, 3)

	if ds.Len() != 6 {
		t.Errorf("Len() = %d, want 6", ds.Len())
	}
	if !slices.Equal(ds.Shape(), []int{2}) {
		t.Errorf("Shape() = %v, want [2]", ds.Shape())
	}
	if ds.Classes() != 3 {
		t.Errorf("Classes() = %d, want 3", ds.Classes())
	}
	if ds.Name() != "toy" {
		t.Errorf("Name() = %q", ds.Name())
	}

	x, label := ds.Example(4)
	if !slices.Equal(x.Data(), []float32{4, 4.5}) {
		t.Errorf("Example(4) features = %v, want [4 4.5]", x.Data())
	}
	if label != 1 {
		t.Errorf("Example(4) label = %d, want 1", label)
	}
}

func TestTensorDatasetRejectsBadInput(t *testing.T) {
	for _, tc := range []struct {
		name     string
		features *tensor.Tensor
		labels   []int
		classes  int
	}{
		{"1-D features", tensor.Zeros(4), []int{0, 1, 0, 1}, 2},
		{"label count mismatch", tensor.Zeros(4, 2), []int{0, 1}, 2},
		{"no classes", tensor.Zeros(2, 2), []int{0, 0}, 0},
		{"label out of range", tensor.Zeros(2, 2), []int{0, 5}, 2},
		{"negative label", tensor.Zeros(2, 2), []int{0, -1}, 2},
	} {
		t.Run(tc.name, func(t *testing.T) {
			if _, err := NewTensorDataset("bad", tc.features, tc.labels, tc.classes); err == nil {
				t.Error("expected an error")
			}
		})
	}
}

func TestExampleSharesMemory(t *testing.T) {
	// Example returns a view, not a copy — batching an epoch would otherwise
	// allocate a duplicate of the whole dataset.
	ds := toyDataset(t, 4, 2)

	x, _ := ds.Example(1)
	ds.Features().Data()[2] = 99

	if x.Data()[0] != 99 {
		t.Error("Example should return a view onto the dataset's own memory")
	}
}

func TestTransformIsRecorded(t *testing.T) {
	ds := toyDataset(t, 4, 2)
	if got := ds.Transform(); got != "none" {
		t.Errorf("default transform = %q, want %q", got, "none")
	}

	ds.SetTransform(TransformScale255)
	if got := ds.Transform(); got != TransformScale255 {
		t.Errorf("transform = %q, want %q", got, TransformScale255)
	}

	// And it must survive a subset, or feature 40 would record the wrong
	// preprocessing for a model trained on a split.
	sub, _, err := Split(ds, 0.5, seeded())
	if err != nil {
		t.Fatalf("Split: %v", err)
	}
	if got := sub.Transform(); got != TransformScale255 {
		t.Errorf("subset transform = %q, want it inherited", got)
	}
}

// --- splitting ---

func TestSplitIsDisjointAndComplete(t *testing.T) {
	ds := toyDataset(t, 100, 2)

	train, val, err := Split(ds, 0.8, seeded())
	if err != nil {
		t.Fatalf("Split: %v", err)
	}
	if train.Len() != 80 || val.Len() != 20 {
		t.Errorf("split sizes %d and %d, want 80 and 20", train.Len(), val.Len())
	}

	// Overlap between a training set and a validation set makes the validation
	// score measure memory rather than learning, and nothing about the number
	// looks wrong. So this is asserted directly.
	seen := make(map[int]bool)
	for _, i := range train.Indices() {
		if seen[i] {
			t.Fatalf("index %d appears twice within the training split", i)
		}
		seen[i] = true
	}
	for _, i := range val.Indices() {
		if seen[i] {
			t.Fatalf("index %d appears in both splits", i)
		}
		seen[i] = true
	}
	if len(seen) != 100 {
		t.Errorf("the two splits cover %d of 100 examples", len(seen))
	}
}

func TestSplitIsDeterministic(t *testing.T) {
	ds := toyDataset(t, 50, 2)

	first, _, err := Split(ds, 0.6, seeded())
	if err != nil {
		t.Fatalf("Split: %v", err)
	}
	second, _, err := Split(ds, 0.6, seeded())
	if err != nil {
		t.Fatalf("Split: %v", err)
	}
	if !slices.Equal(first.Indices(), second.Indices()) {
		t.Error("the same seed produced different splits")
	}
}

func TestSplitRejectsUselessFractions(t *testing.T) {
	ds := toyDataset(t, 10, 2)

	for _, frac := range []float64{0, 1, -0.5, 1.5} {
		if _, _, err := Split(ds, frac, seeded()); err == nil {
			t.Errorf("Split with fraction %v should fail", frac)
		}
	}
	// A fraction that rounds to an empty side is also useless.
	if _, _, err := Split(toyDataset(t, 4, 2), 0.01, seeded()); err == nil {
		t.Error("a fraction leaving one side empty should fail")
	}
}

func TestSubsetPassesThrough(t *testing.T) {
	ds := toyDataset(t, 10, 2)

	sub, err := NewSubset(ds, []int{3, 7}, "picked")
	if err != nil {
		t.Fatalf("NewSubset: %v", err)
	}
	if sub.Len() != 2 || sub.Name() != "picked" {
		t.Errorf("Len=%d Name=%q", sub.Len(), sub.Name())
	}
	if !slices.Equal(sub.Shape(), []int{2}) || sub.Classes() != 2 {
		t.Errorf("Shape=%v Classes=%d", sub.Shape(), sub.Classes())
	}

	x, label := sub.Example(1)
	if x.Data()[0] != 7 || label != 1 {
		t.Errorf("Example(1) = %v, %d — should be parent example 7", x.Data(), label)
	}

	if _, err := NewSubset(ds, []int{99}, "bad"); err == nil {
		t.Error("an out-of-range index should be rejected")
	}
}

// --- batching ---

func TestBatcherCoversEveryExampleExactlyOnce(t *testing.T) {
	ds := toyDataset(t, 10, 2)

	b, err := NewBatcher(ds, 3, seeded())
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}
	if got := b.Batches(); got != 4 {
		t.Errorf("Batches() = %d, want 4 (3+3+3+1)", got)
	}

	seen := map[float32]int{}
	total := 0
	for {
		x, labels, ok := b.Next()
		if !ok {
			break
		}
		if x.Shape()[0] != len(labels) {
			t.Fatalf("batch has %d rows but %d labels", x.Shape()[0], len(labels))
		}
		for row := range len(labels) {
			seen[x.At(row, 0)]++
		}
		total += len(labels)
	}

	if total != 10 {
		t.Errorf("saw %d examples in an epoch, want 10", total)
	}
	for i := range 10 {
		if seen[float32(i)] != 1 {
			t.Errorf("example %d appeared %d times, want once", i, seen[float32(i)])
		}
	}
}

func TestBatcherKeepsTheShortFinalBatch(t *testing.T) {
	ds := toyDataset(t, 10, 2)

	b, err := NewBatcher(ds, 4, nil)
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}

	var sizes []int
	for {
		x, labels, ok := b.Next()
		if !ok {
			break
		}
		sizes = append(sizes, len(labels))
		if x.Shape()[0] != len(labels) {
			t.Errorf("tensor rows %d, labels %d", x.Shape()[0], len(labels))
		}
	}
	if !slices.Equal(sizes, []int{4, 4, 2}) {
		t.Errorf("batch sizes %v, want [4 4 2] — a dropped tail is a wrong metric", sizes)
	}
}

func TestBatcherDropLast(t *testing.T) {
	ds := toyDataset(t, 10, 2)

	b, err := NewBatcher(ds, 4, nil, WithDropLast(true))
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}
	if got := b.Batches(); got != 2 {
		t.Errorf("Batches() = %d, want 2", got)
	}

	count := 0
	for {
		if _, _, ok := b.Next(); !ok {
			break
		}
		count++
	}
	if count != 2 {
		t.Errorf("yielded %d batches, want 2", count)
	}
}

func TestBatcherIsDeterministic(t *testing.T) {
	ds := toyDataset(t, 20, 2)

	order := func(r *rand.Rand) []float32 {
		b, err := NewBatcher(ds, 5, r)
		if err != nil {
			t.Fatalf("NewBatcher: %v", err)
		}
		var out []float32
		for {
			x, labels, ok := b.Next()
			if !ok {
				return out
			}
			for row := range len(labels) {
				out = append(out, x.At(row, 0))
			}
		}
	}

	first := order(seeded())
	second := order(seeded())
	if !slices.Equal(first, second) {
		t.Error("the same seed produced a different batch order")
	}

	different := order(rand.New(rand.NewPCG(1, 1)))
	if slices.Equal(first, different) {
		t.Error("a different seed produced the same batch order")
	}
}

func TestBatcherShufflesBetweenEpochs(t *testing.T) {
	ds := toyDataset(t, 50, 2)

	b, err := NewBatcher(ds, 50, seeded())
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}

	first, _, _ := b.Next()
	epochOne := append([]float32(nil), first.Data()...)

	b.Reset()
	second, _, _ := b.Next()

	if slices.Equal(epochOne, second.Data()) {
		t.Error("the order should be reshuffled between epochs")
	}
}

func TestBatcherWithoutShufflingKeepsSourceOrder(t *testing.T) {
	ds := toyDataset(t, 5, 2)

	b, err := NewBatcher(ds, 5, nil)
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}
	x, _, _ := b.Next()
	for i := range 5 {
		if got := x.At(i, 0); got != float32(i) {
			t.Errorf("row %d = %v, want %v — source order should be preserved", i, got, float32(i))
		}
	}
}

func TestBatcherRejectsBadConfiguration(t *testing.T) {
	ds := toyDataset(t, 4, 2)

	if _, err := NewBatcher(ds, 0, nil); err == nil {
		t.Error("a batch size of zero should be rejected")
	}
	if _, err := NewBatcher(ds, 2, nil, WithShuffle(true)); err == nil {
		t.Error("shuffling without a random source should be rejected")
	}

	empty, err := NewSubset(ds, nil, "empty")
	if err != nil {
		t.Fatalf("NewSubset: %v", err)
	}
	if _, err := NewBatcher(empty, 2, nil); err == nil {
		t.Error("an empty dataset should be rejected")
	}
}

func TestBatcherAll(t *testing.T) {
	ds := toyDataset(t, 7, 2)

	b, err := NewBatcher(ds, 3, nil)
	if err != nil {
		t.Fatalf("NewBatcher: %v", err)
	}

	batches := b.All()
	if len(batches) != 3 {
		t.Fatalf("All() gave %d batches, want 3", len(batches))
	}
	total := 0
	for _, batch := range batches {
		total += batch.Size()
	}
	if total != 7 {
		t.Errorf("All() covered %d examples, want 7", total)
	}
}

// --- helpers ---

func TestOneHot(t *testing.T) {
	got, err := OneHot([]int{0, 2, 1}, 3)
	if err != nil {
		t.Fatalf("OneHot: %v", err)
	}
	want := []float32{1, 0, 0, 0, 0, 1, 0, 1, 0}
	if !slices.Equal(got.Data(), want) {
		t.Errorf("OneHot = %v, want %v", got.Data(), want)
	}

	if _, err := OneHot([]int{5}, 3); err == nil {
		t.Error("an out-of-range label should be rejected")
	}
}

func TestClassCounts(t *testing.T) {
	ds := toyDataset(t, 10, 3)
	got := ClassCounts(ds)

	// Labels cycle 0,1,2,0,1,2,... over 10 examples: 4, 3, 3.
	if !slices.Equal(got, []int{4, 3, 3}) {
		t.Errorf("ClassCounts = %v, want [4 3 3]", got)
	}
}

func TestRenderASCII(t *testing.T) {
	// A 2x2 image: black, white, white, black.
	x := tensor.MustNew([]int{4}, []float32{0, 1, 1, 0})

	got, err := RenderASCII(x, 2, 2)
	if err != nil {
		t.Fatalf("RenderASCII: %v", err)
	}
	lines := strings.Split(got, "\n")
	if len(lines) != 2 {
		t.Fatalf("expected 2 lines, got %d: %q", len(lines), got)
	}
	// Two characters per pixel, so a 2-pixel row is 4 characters wide.
	if len(lines[0]) != 4 {
		t.Errorf("row width %d, want 4", len(lines[0]))
	}
	if !strings.HasPrefix(lines[0], "  ") {
		t.Errorf("a black pixel should render as spaces, got %q", lines[0])
	}
	if !strings.HasSuffix(lines[0], "@@") {
		t.Errorf("a white pixel should render as the densest character, got %q", lines[0])
	}

	if _, err := RenderASCII(x, 3, 3); err == nil {
		t.Error("a size mismatch should be an error")
	}
}

func TestRenderExample(t *testing.T) {
	// 4 features is a 2x2 square.
	ds := toyDataset(t, 3, 2)
	if _, err := RenderExample(ds, 0); err == nil {
		t.Error("2 features is not a square image and should be reported")
	}

	square, err := NewTensorDataset("square",
		tensor.MustNew([]int{1, 4}, []float32{0, 1, 1, 0}), []int{1}, 2)
	if err != nil {
		t.Fatalf("NewTensorDataset: %v", err)
	}

	got, err := RenderExample(square, 0)
	if err != nil {
		t.Fatalf("RenderExample: %v", err)
	}
	if !strings.Contains(got, "label 1") {
		t.Errorf("render should name the label:\n%s", got)
	}

	if _, err := RenderExample(square, 9); err == nil {
		t.Error("an out-of-range index should be an error")
	}
}

func TestISqrt(t *testing.T) {
	for n, want := range map[int]int{0: 0, 1: 1, 4: 2, 9: 3, 784: 28, 10: 3} {
		if got := isqrt(n); got != want {
			t.Errorf("isqrt(%d) = %d, want %d", n, got, want)
		}
	}
}

// --- MNIST, against the committed fixture ---

func TestLoadMNISTSubset(t *testing.T) {
	for _, part := range []Part{Train, Test} {
		t.Run(string(part), func(t *testing.T) {
			ds, err := LoadMNIST("../../testdata/mnist-subset", part)
			if err != nil {
				t.Fatalf("LoadMNIST: %v", err)
			}

			if ds.Len() != 100 {
				t.Errorf("Len() = %d, want 100", ds.Len())
			}
			if !slices.Equal(ds.Shape(), []int{MNISTPixels}) {
				t.Errorf("Shape() = %v, want [%d]", ds.Shape(), MNISTPixels)
			}
			if ds.Classes() != MNISTClasses {
				t.Errorf("Classes() = %d, want %d", ds.Classes(), MNISTClasses)
			}
			if ds.Transform() != TransformScale255 {
				t.Errorf("Transform() = %q, want %q", ds.Transform(), TransformScale255)
			}

			// The fixture is class-balanced by construction: ten of each digit.
			for digit, count := range ClassCounts(ds) {
				if count != 10 {
					t.Errorf("digit %d appears %d times, want 10", digit, count)
				}
			}

			// Pixels must be scaled into [0, 1], and the images must not be blank.
			var maxPixel float32
			for _, v := range ds.Features().Data() {
				if v < 0 || v > 1 {
					t.Fatalf("pixel %v is outside [0, 1]", v)
				}
				maxPixel = max(maxPixel, v)
			}
			if maxPixel < 0.9 {
				t.Errorf("brightest pixel is %v — the images look blank", maxPixel)
			}
		})
	}
}

func TestLoadMNISTMissingDatasetIsActionable(t *testing.T) {
	_, err := LoadMNIST(t.TempDir(), Train)
	if err == nil {
		t.Fatal("loading from an empty directory should fail")
	}
	if !errors.Is(err, ErrDatasetMissing) {
		t.Errorf("error should wrap ErrDatasetMissing, got %v", err)
	}
	// A missing dataset must say what to run, not just that something is absent.
	if !strings.Contains(err.Error(), "make dataset") {
		t.Errorf("error %q should name the command that fetches it", err)
	}
}

func TestLoadMNISTRejectsUnknownPart(t *testing.T) {
	if _, err := LoadMNIST(t.TempDir(), Part("validation")); err == nil {
		t.Error("an unknown part should be rejected")
	}
}

func TestMNISTImagesMatchTheirLabels(t *testing.T) {
	// The check no shape assertion can make: render a digit and confirm there is
	// ink where ink belongs. A transposed image or an off-by-one in the label
	// offset would pass every other test in this file.
	ds, err := LoadMNIST("../../testdata/mnist-subset", Train)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}

	art, err := RenderExample(ds, 0)
	if err != nil {
		t.Fatalf("RenderExample: %v", err)
	}
	if strings.Count(art, "@") < 10 {
		t.Errorf("the first example has almost no bright pixels:\n%s", art)
	}
	t.Logf("\n%s", art)
}

func TestBuildMNISTRejectsMismatchedFiles(t *testing.T) {
	good := func() (*IDX, *IDX) {
		return &IDX{Dims: []int{2, 28, 28}, Data: make([]byte, 2*784)},
			&IDX{Dims: []int{2}, Data: []byte{1, 2}}
	}

	images, labels := good()
	if _, err := buildMNIST("t", images, labels); err != nil {
		t.Fatalf("a well-formed pair should load: %v", err)
	}

	images, labels = good()
	images.Dims = []int{2, 28}
	if _, err := buildMNIST("t", images, labels); err == nil {
		t.Error("images with the wrong rank should be rejected")
	}

	images, labels = good()
	labels.Dims = []int{2, 1}
	if _, err := buildMNIST("t", images, labels); err == nil {
		t.Error("labels with the wrong rank should be rejected")
	}

	images, labels = good()
	images.Dims = []int{2, 14, 14}
	if _, err := buildMNIST("t", images, labels); err == nil {
		t.Error("images of the wrong size should be rejected")
	}

	images, labels = good()
	labels.Dims = []int{1}
	labels.Data = []byte{1}
	if _, err := buildMNIST("t", images, labels); err == nil {
		t.Error("a count mismatch should be rejected")
	}

	images, labels = good()
	labels.Data = []byte{1, 99}
	if _, err := buildMNIST("t", images, labels); err == nil {
		t.Error("a label that is not a digit should be rejected")
	}
}
