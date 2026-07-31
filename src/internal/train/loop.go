// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package train

import (
	"fmt"
	"math/rand/v2"
	"time"

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/tensor"
)

// The training loop.
//
// It is written **once**, against data.Dataset and nn.Module, and every later
// architecture — the convolutional network, the recurrent models, the
// transformer — reuses it unchanged. Nothing in here knows what a digit is.
//
// The shape never gets more complicated than this:
//
//	for each epoch:
//	    for each batch:
//	        forward, loss, ZeroGrad, Backward, Step
//	    evaluate the held-out set with gradients disabled
//	    report
//
// # The rule about the test set
//
// The held-out set is touched once per epoch, for reporting, and never for any
// decision. No early stopping on it, no hyperparameter chosen by it. The moment
// a number from the test set changes what the model does, the test set has
// become training data and stops measuring generalisation — and nothing about
// the resulting figure will look wrong. Where a decision genuinely needs data,
// it uses a validation split carved out of the training set.

// Config is one training run's hyperparameters.
type Config struct {
	Epochs    int
	BatchSize int
	Seed      uint64
}

// Reporter receives progress. The terminal implementation is below; feature 130
// adds a streaming one without touching this file.
type Reporter interface {
	EpochDone(epoch int, r EpochResult)
}

// EpochResult is one epoch's outcome.
type EpochResult struct {
	Epoch      int
	Train      Metrics
	Eval       Metrics
	Duration   time.Duration
	ExamplesPS float64
}

// Result is the whole run's outcome.
type Result struct {
	Epochs    []EpochResult
	Duration  time.Duration
	Confusion *Confusion
}

// Final returns the last epoch's result.
func (r *Result) Final() EpochResult {
	if len(r.Epochs) == 0 {
		return EpochResult{}
	}
	return r.Epochs[len(r.Epochs)-1]
}

// Trainer runs a model against a dataset.
type Trainer struct {
	Model     nn.Module
	Optimizer nn.Optimizer
	Reporter  Reporter
}

// Fit trains the model, evaluating against eval after every epoch.
func (t *Trainer) Fit(train, eval data.Dataset, cfg Config) (*Result, error) {
	if cfg.Epochs < 1 {
		return nil, fmt.Errorf("train: %d epochs, want at least 1", cfg.Epochs)
	}

	// One source, seeded once: the batch order for the whole run is reproducible
	// from cfg.Seed.
	r := rand.New(rand.NewPCG(cfg.Seed, cfg.Seed^0x9e3779b97f4a7c15))

	batcher, err := data.NewBatcher(train, cfg.BatchSize, r)
	if err != nil {
		return nil, err
	}

	result := &Result{}
	start := time.Now()

	for epoch := 1; epoch <= cfg.Epochs; epoch++ {
		epochStart := time.Now()

		var trainMetrics Metrics
		batcher.Reset()
		for {
			x, labels, ok := batcher.Next()
			if !ok {
				break
			}

			logits := t.Model.Forward(x)
			loss := nn.CrossEntropyLoss(logits, labels, nn.ReduceMean)

			t.Optimizer.ZeroGrad()
			if err := loss.Backward(); err != nil {
				return nil, fmt.Errorf("epoch %d: %w", epoch, err)
			}
			t.Optimizer.Step()

			trainMetrics.Add(float64(loss.Data()[0]), countCorrect(logits, labels), len(labels))
		}

		evalMetrics, _, err := t.Evaluate(eval, cfg.BatchSize)
		if err != nil {
			return nil, err
		}

		elapsed := time.Since(epochStart)
		epochResult := EpochResult{
			Epoch:      epoch,
			Train:      trainMetrics,
			Eval:       evalMetrics,
			Duration:   elapsed,
			ExamplesPS: float64(trainMetrics.Examples()) / elapsed.Seconds(),
		}
		result.Epochs = append(result.Epochs, epochResult)

		if t.Reporter != nil {
			t.Reporter.EpochDone(epoch, epochResult)
		}
	}

	// One final pass to build the confusion matrix, so the run ends with
	// something more informative than a single percentage.
	_, confusion, err := t.Evaluate(eval, cfg.BatchSize)
	if err != nil {
		return nil, err
	}
	result.Confusion = confusion
	result.Duration = time.Since(start)
	return result, nil
}

// Evaluate runs the model over a dataset without training on it.
//
// The whole pass happens inside tensor.NoGrad. Without it, every forward pass
// would build a tape that is never used and never freed — pure waste, and on a
// large evaluation set, quite a lot of it.
func (t *Trainer) Evaluate(ds data.Dataset, batchSize int) (Metrics, *Confusion, error) {
	var metrics Metrics
	confusion := NewConfusion(ds.Classes())

	batcher, err := data.NewBatcher(ds, batchSize, nil)
	if err != nil {
		return metrics, nil, err
	}

	tensor.NoGrad(func() {
		for {
			x, labels, ok := batcher.Next()
			if !ok {
				return
			}

			logits := t.Model.Forward(x)
			loss := nn.CrossEntropyLoss(logits, labels, nn.ReduceMean)

			predicted := logits.Argmax(1)
			confusion.AddBatch(labels, predicted)

			correct := 0
			for i, p := range predicted {
				if p == labels[i] {
					correct++
				}
			}
			metrics.Add(float64(loss.Data()[0]), correct, len(labels))
		}
	})

	return metrics, confusion, nil
}

// countCorrect is the top-1 hit count for a batch.
func countCorrect(logits *tensor.Tensor, labels []int) int {
	predicted := logits.Argmax(1)
	correct := 0
	for i, p := range predicted {
		if p == labels[i] {
			correct++
		}
	}
	return correct
}
