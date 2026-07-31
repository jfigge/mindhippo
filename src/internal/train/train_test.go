// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package train_test

import (
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/train"
)

const subsetDir = "../../testdata/mnist-subset"

// --- metrics ---

func TestMetricsWeightByBatchSize(t *testing.T) {
	// A short final batch must not count as much as a full one; averaging the
	// per-batch means would quietly overweight it.
	var m train.Metrics
	m.Add(1.0, 8, 10) // a full batch
	m.Add(3.0, 1, 2)  // a short tail

	if got, want := m.Examples(), 12; got != want {
		t.Errorf("Examples() = %d, want %d", got, want)
	}
	// (1.0*10 + 3.0*2) / 12
	if got := m.Loss(); got < 1.332 || got > 1.334 {
		t.Errorf("Loss() = %v, want about 1.3333", got)
	}
	if got, want := m.Accuracy(), 9.0/12.0; got != want {
		t.Errorf("Accuracy() = %v, want %v", got, want)
	}
}

func TestMetricsEmpty(t *testing.T) {
	var m train.Metrics
	if m.Loss() != 0 || m.Accuracy() != 0 || m.Examples() != 0 {
		t.Error("an empty accumulator should report zeros, not divide by zero")
	}

	m.Add(1, 1, 1)
	m.Reset()
	if m.Examples() != 0 {
		t.Error("Reset should clear the accumulator")
	}
}

// --- confusion matrix ---

func TestConfusion(t *testing.T) {
	c := train.NewConfusion(3)
	c.AddBatch(
		[]int{0, 0, 1, 1, 2, 2},
		[]int{0, 0, 1, 2, 2, 1}, // two mistakes, both between 1 and 2
	)

	if got, want := c.Total(), 6; got != want {
		t.Errorf("Total() = %d, want %d", got, want)
	}
	if got, want := c.At(0, 0), 2; got != want {
		t.Errorf("At(0,0) = %d, want %d", got, want)
	}
	if got, want := c.At(1, 2), 1; got != want {
		t.Errorf("At(1,2) = %d, want %d", got, want)
	}
	if got, want := c.RowTotal(1), 2; got != want {
		t.Errorf("RowTotal(1) = %d, want %d", got, want)
	}
	if got, want := c.Accuracy(), 4.0/6.0; got != want {
		t.Errorf("Accuracy() = %v, want %v", got, want)
	}

	// Row sums must equal the class counts, or the matrix is lying.
	total := 0
	for class := range 3 {
		total += c.RowTotal(class)
	}
	if total != c.Total() {
		t.Errorf("row totals sum to %d but the matrix holds %d", total, c.Total())
	}
}

func TestConfusionIgnoresOutOfRange(t *testing.T) {
	c := train.NewConfusion(3)
	c.Add(-1, 0)
	c.Add(0, 99)
	if c.Total() != 0 {
		t.Errorf("out-of-range entries should be ignored, got %d", c.Total())
	}
}

func TestConfusionWorstMistake(t *testing.T) {
	c := train.NewConfusion(10)
	for range 5 {
		c.Add(4, 9)
	}
	c.Add(3, 5)
	c.Add(0, 0)

	actual, predicted, count := c.WorstConfusion()
	if actual != 4 || predicted != 9 || count != 5 {
		t.Errorf("WorstConfusion() = (%d, %d, %d), want (4, 9, 5)", actual, predicted, count)
	}

	// A perfect matrix has no worst mistake.
	perfect := train.NewConfusion(2)
	perfect.Add(0, 0)
	if _, _, n := perfect.WorstConfusion(); n != 0 {
		t.Errorf("a perfect matrix reported %d mistakes", n)
	}
}

func TestConfusionString(t *testing.T) {
	c := train.NewConfusion(3)
	c.AddBatch([]int{0, 1, 2}, []int{0, 1, 1})

	got := c.String()
	for _, want := range []string{"predicted", "actual", "*", "overall", "most common mistake"} {
		if !strings.Contains(got, want) {
			t.Errorf("String() should contain %q:\n%s", want, got)
		}
	}
	if got, want := strings.Count(got, "\n"), 6; got < want {
		t.Errorf("expected at least %d lines, got %d", want, got)
	}
}

// --- the training loop ---

// fitSubset trains a small MLP on the committed MNIST fixture.
func fitSubset(t *testing.T, epochs int) (*train.Result, nn.Module) {
	t.Helper()

	trainSet, err := data.LoadMNIST(subsetDir, data.Train)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}
	testSet, err := data.LoadMNIST(subsetDir, data.Test)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}

	module, err := model.Build("mlp",
		model.Config{Inputs: data.MNISTPixels, Outputs: data.MNISTClasses, Hidden: []int{32}},
		rand.New(rand.NewPCG(42, 7)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	trainer := &train.Trainer{
		Model:     module,
		Optimizer: nn.NewAdam(module.Parameters(), 0.002),
	}
	result, err := trainer.Fit(trainSet, testSet, train.Config{
		Epochs: epochs, BatchSize: 16, Seed: 42,
	})
	if err != nil {
		t.Fatalf("Fit: %v", err)
	}
	return result, module
}

func TestTrainingLoopLearns(t *testing.T) {
	// The fixture holds 100 training examples. That is far too few to
	// generalise well — 100 examples of MNIST is not a real training set — so
	// the assertion that matters here is that the loop can **fit what it is
	// given**: the machinery works end to end, gradients flow, and the
	// optimiser moves the weights somewhere useful.
	//
	// Test accuracy is asserted only to be well clear of the 10% chance line,
	// which shows it learned something transferable rather than pure
	// memorisation. Feature 40's real accuracy claim is made against the full
	// 60 000-example dataset by `make train`, not here.
	result, _ := fitSubset(t, 40)
	final := result.Final()

	if got := final.Train.Accuracy(); got < 0.90 {
		t.Errorf("train accuracy %.1f%% after 40 epochs — the loop is not fitting its data",
			100*got)
	}
	if got := final.Eval.Accuracy(); got < 0.50 {
		t.Errorf("test accuracy %.1f%%, want well above the 10%% chance line", 100*got)
	}

	// The loss must actually come down over the run.
	if first, last := result.Epochs[0].Train.Loss(), final.Train.Loss(); last >= first {
		t.Errorf("train loss went from %v to %v — it should fall", first, last)
	}

	t.Logf("subset fit: train %.1f%%, test %.1f%%, %d epochs in %v",
		100*final.Train.Accuracy(), 100*final.Eval.Accuracy(), len(result.Epochs), result.Duration)
}

func TestTrainingIsReproducible(t *testing.T) {
	first, _ := fitSubset(t, 5)
	second, _ := fitSubset(t, 5)

	if a, b := first.Final().Train.Loss(), second.Final().Train.Loss(); a != b {
		t.Errorf("the same seed gave different losses: %v and %v", a, b)
	}
	if a, b := first.Final().Eval.Accuracy(), second.Final().Eval.Accuracy(); a != b {
		t.Errorf("the same seed gave different accuracies: %v and %v", a, b)
	}
}

func TestConfusionMatrixMatchesTheTestSet(t *testing.T) {
	result, _ := fitSubset(t, 2)

	if result.Confusion == nil {
		t.Fatal("Fit should produce a confusion matrix")
	}
	if got, want := result.Confusion.Total(), 100; got != want {
		t.Errorf("confusion matrix covers %d predictions, want %d", got, want)
	}
	// The fixture is balanced ten per digit, so every row must total ten.
	for digit := range 10 {
		if got := result.Confusion.RowTotal(digit); got != 10 {
			t.Errorf("digit %d has %d rows in the matrix, want 10", digit, got)
		}
	}
	// And it must agree with the metrics computed alongside it.
	if a, b := result.Confusion.Accuracy(), result.Final().Eval.Accuracy(); a != b {
		t.Errorf("confusion matrix says %v, metrics say %v", a, b)
	}
}

func TestEvaluateDoesNotTrain(t *testing.T) {
	// Evaluation must leave the weights exactly as it found them.
	_, module := fitSubset(t, 1)

	testSet, err := data.LoadMNIST(subsetDir, data.Test)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}

	before := make([]float32, 0)
	for _, p := range module.Parameters() {
		before = append(before, p.Data()...)
	}

	trainer := &train.Trainer{Model: module, Optimizer: nn.NewAdam(module.Parameters(), 0.01)}
	if _, _, err := trainer.Evaluate(testSet, 16); err != nil {
		t.Fatalf("Evaluate: %v", err)
	}

	i := 0
	for _, p := range module.Parameters() {
		for _, v := range p.Data() {
			if v != before[i] {
				t.Fatal("Evaluate changed a weight; it must not train")
			}
			i++
		}
	}
}

func TestFitRejectsBadConfiguration(t *testing.T) {
	trainSet, err := data.LoadMNIST(subsetDir, data.Train)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}
	module, err := model.Build("mlp",
		model.Config{Inputs: data.MNISTPixels, Outputs: data.MNISTClasses, Hidden: []int{4}},
		rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	trainer := &train.Trainer{Model: module, Optimizer: nn.NewAdam(module.Parameters(), 0.01)}

	if _, err := trainer.Fit(trainSet, trainSet, train.Config{Epochs: 0, BatchSize: 8}); err == nil {
		t.Error("zero epochs should be rejected")
	}
	if _, err := trainer.Fit(trainSet, trainSet, train.Config{Epochs: 1, BatchSize: 0}); err == nil {
		t.Error("a zero batch size should be rejected")
	}
}

func TestReporterReceivesEveryEpoch(t *testing.T) {
	trainSet, err := data.LoadMNIST(subsetDir, data.Train)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}
	module, err := model.Build("mlp",
		model.Config{Inputs: data.MNISTPixels, Outputs: data.MNISTClasses, Hidden: []int{8}},
		rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	seen := &recordingReporter{}
	trainer := &train.Trainer{
		Model:     module,
		Optimizer: nn.NewAdam(module.Parameters(), 0.01),
		Reporter:  seen,
	}
	if _, err := trainer.Fit(trainSet, trainSet, train.Config{Epochs: 3, BatchSize: 16}); err != nil {
		t.Fatalf("Fit: %v", err)
	}

	if got := len(seen.epochs); got != 3 {
		t.Fatalf("reporter saw %d epochs, want 3", got)
	}
	for i, epoch := range seen.epochs {
		if epoch != i+1 {
			t.Errorf("epoch %d reported as %d", i+1, epoch)
		}
	}
}

func TestResultFinalOnAnEmptyRun(t *testing.T) {
	var r train.Result
	if got := r.Final(); got.Epoch != 0 {
		t.Errorf("Final() on an empty result = %+v, want a zero value", got)
	}
}

type recordingReporter struct{ epochs []int }

func (r *recordingReporter) EpochDone(epoch int, _ train.EpochResult) {
	r.epochs = append(r.epochs, epoch)
}
