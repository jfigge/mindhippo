// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"math"
	"testing"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// XOR: the smallest interesting problem in machine learning.
//
// Four points. (0,0) and (1,1) are class 0; (0,1) and (1,0) are class 1. Plot
// them and try to separate the classes with a single straight line — it cannot
// be done, and that is provable rather than merely difficult. Minsky and Papert
// pointed this out about the perceptron in 1969 and largely stopped the field
// for a decade.
//
// The way out is a hidden layer with a non-linearity, which bends the space
// until a line does separate them. The pair of tests below is the point: the
// first shows a hidden layer solving XOR, and the second shows the identical
// setup without one failing however long it trains. Neither test means much
// alone.

var (
	xorInputs  = []float32{0, 0, 0, 1, 1, 0, 1, 1}
	xorTargets = []float32{0, 1, 1, 0}
)

// trainXOR runs the training loop and returns the final loss and predictions.
func trainXOR(t *testing.T, model Module, epochs int, lr float32) (float32, []float32) {
	t.Helper()

	x := tensor.MustNew([]int{4, 2}, append([]float32(nil), xorInputs...))
	y := tensor.MustNew([]int{4, 1}, append([]float32(nil), xorTargets...))

	optimizer := NewAdam(model.Parameters(), lr)

	var loss *tensor.Tensor
	for range epochs {
		probs := model.Forward(x)
		loss = BinaryCrossEntropyLoss(probs, y, ReduceMean)

		optimizer.ZeroGrad()
		if err := loss.Backward(); err != nil {
			t.Fatalf("Backward: %v", err)
		}
		optimizer.Step()
	}

	var final *tensor.Tensor
	tensor.NoGrad(func() { final = model.Forward(x) })
	return loss.Data()[0], final.Data()
}

func TestLearnsXOR(t *testing.T) {
	// 2 -> 4 (tanh) -> 1 (sigmoid). Xavier initialisation, because the hidden
	// activation is tanh.
	model := NewSequential(
		NewDense(2, 4, seeded(), WithInit(XavierNormal)),
		Tanh{},
		NewDense(4, 1, seeded(), WithInit(XavierNormal)),
		Sigmoid{},
	)

	loss, predictions := trainXOR(t, model, 2000, 0.05)

	if loss > 0.05 {
		t.Errorf("final loss = %v, want < 0.05", loss)
	}
	for i, p := range predictions {
		want := xorTargets[i]
		if (p > 0.5) != (want > 0.5) {
			t.Errorf("input (%v, %v): predicted %v, want %v",
				xorInputs[i*2], xorInputs[i*2+1], p, want)
		}
	}
	t.Logf("XOR learned: loss %.4f, predictions %.3f", loss, predictions)
}

func TestXORCannotBeLearnedWithoutAHiddenLayer(t *testing.T) {
	// The negative control, and the reason the test above means anything. The
	// same optimiser, the same loss, ten times the epochs — but only one linear
	// map, so the decision boundary is a straight line and XOR is out of reach.
	//
	// A model that cannot do better than chance settles on predicting 0.5
	// everywhere, giving a loss of -log(0.5) = 0.693.
	model := NewSequential(
		NewDense(2, 1, seeded(), WithInit(XavierNormal)),
		Sigmoid{},
	)

	loss, predictions := trainXOR(t, model, 20000, 0.05)

	if loss < 0.6 {
		t.Errorf("loss = %v — a linear model should not be able to separate XOR", loss)
	}
	correct := 0
	for i, p := range predictions {
		if (p > 0.5) == (xorTargets[i] > 0.5) {
			correct++
		}
	}
	if correct == 4 {
		t.Error("a linear model classified all four XOR points, which is impossible")
	}
	t.Logf("without a hidden layer: loss %.4f (chance is %.4f), %d/4 correct",
		loss, math.Log(2), correct)
}

func TestXORIsReproducibleFromASeed(t *testing.T) {
	build := func() Module {
		return NewSequential(
			NewDense(2, 4, seeded(), WithInit(XavierNormal)),
			Tanh{},
			NewDense(4, 1, seeded(), WithInit(XavierNormal)),
			Sigmoid{},
		)
	}

	firstLoss, firstPreds := trainXOR(t, build(), 200, 0.05)
	secondLoss, secondPreds := trainXOR(t, build(), 200, 0.05)

	if firstLoss != secondLoss {
		t.Errorf("same seed gave different losses: %v and %v", firstLoss, secondLoss)
	}
	for i := range firstPreds {
		if firstPreds[i] != secondPreds[i] {
			t.Errorf("same seed gave different predictions at %d: %v and %v",
				i, firstPreds[i], secondPreds[i])
		}
	}
}
