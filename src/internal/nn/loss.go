// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"fmt"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Losses.
//
// A loss reduces "how wrong was the whole batch?" to a single number, because a
// single number is the only thing Backward can differentiate — see
// tensor.Tensor.Backward for why that is a statement about mathematics rather
// than about this implementation.

// Reduction says how a per-example loss becomes one number.
type Reduction int

const (
	// ReduceMean averages over the batch. This is the default, and it is the
	// right one: it keeps the gradient magnitude — and therefore the useful
	// learning rate — independent of batch size.
	ReduceMean Reduction = iota
	// ReduceSum totals over the batch, so doubling the batch doubles the
	// gradient.
	ReduceSum
)

func (r Reduction) apply(t *tensor.Tensor) *tensor.Tensor {
	if r == ReduceSum {
		return t.Sum()
	}
	return t.Mean()
}

func (r Reduction) String() string {
	if r == ReduceSum {
		return "sum"
	}
	return "mean"
}

// MSELoss is the mean squared error between a prediction and a target — the
// loss for regression, where the answer is a number rather than a category.
//
//	L = mean( (pred - target)² )
//
// Squaring makes errors positive and penalises large mistakes
// disproportionately, which is the assumption baked in: one error of 10 is worse
// than ten errors of 1.
func MSELoss(pred, target *tensor.Tensor, reduction Reduction) *tensor.Tensor {
	return reduction.apply(pred.Sub(target).Pow(2))
}

// CrossEntropyLoss is the loss for classification. It takes **raw scores
// (logits), not probabilities**, and applies the softmax internally.
//
//	L = mean over the batch of ( log Σⱼ exp(scoreⱼ) - score[correct] )
//
// # Why it takes logits
//
// Cross-entropy is -log(probability assigned to the right answer), and the
// probability comes from a softmax. Doing the two steps separately means
// computing exp, then dividing, then taking a logarithm — and exp overflows
// float32 above about 88, so a confident network produces Inf, then NaN, and
// training collapses. Fusing them lets the exp and the log cancel algebraically
// before either is evaluated.
//
// The shape above is that cancellation already done: log-sum-exp minus the
// correct score. It never evaluates a probability at all, so there is nothing to
// overflow and no logarithm of a number that rounded to zero.
//
// **Do not put a Softmax module in front of this.** That is the single most
// common way to produce a network that trains to a plateau for no visible
// reason.
//
// targets are class indices, one per row of logits.
func CrossEntropyLoss(logits *tensor.Tensor, targets []int, reduction Reduction) *tensor.Tensor {
	if logits.Dims() != 2 {
		panic(fmt.Sprintf("nn.CrossEntropyLoss: expected (batch, classes) logits, got %d axes",
			logits.Dims()))
	}
	shape := logits.Shape()
	if len(targets) != shape[0] {
		panic(fmt.Sprintf("nn.CrossEntropyLoss: %d targets for a batch of %d",
			len(targets), shape[0]))
	}
	for i, c := range targets {
		if c < 0 || c >= shape[1] {
			panic(fmt.Sprintf("nn.CrossEntropyLoss: target %d at row %d is out of range for %d classes",
				c, i, shape[1]))
		}
	}

	// Subtracting the row maximum leaves log-sum-exp unchanged but caps the
	// largest exponent at e⁰. Detached because the shift is a numerical device,
	// not part of the function. (Differentiating through it would in fact give
	// the same answer — the two contributions cancel exactly — but relying on an
	// exact cancellation in float32 is a poor trade for one call to Detach.)
	rowMax := logits.MaxAxis(1, true).Detach()
	shifted := logits.Sub(rowMax)

	logSumExp := shifted.Exp().SumAxis(1, true).Log().Add(rowMax)
	correct := logits.GatherRows(targets)

	return reduction.apply(logSumExp.Sub(correct))
}

// bceEpsilon keeps the logarithms in BinaryCrossEntropyLoss finite. A prediction
// of exactly 0 or 1 is not merely unlikely — a saturated sigmoid reaches it in
// float32 — and log(0) is -Inf, which poisons the whole batch.
const bceEpsilon = 1e-7

// BinaryCrossEntropyLoss is cross-entropy for a single yes/no output. It takes
// **probabilities** in [0, 1] — the output of a Sigmoid — not raw scores.
//
//	L = -mean( y·log(p) + (1-y)·log(1-p) )
//
// Read it as: when the answer is 1, pay -log(p), so being confidently right
// costs nothing and being confidently wrong costs a great deal. The (1-y) term
// is the mirror image for when the answer is 0. Only one of the two terms is
// ever active per example.
//
// Predictions are clamped away from the endpoints; see bceEpsilon.
func BinaryCrossEntropyLoss(pred, target *tensor.Tensor, reduction Reduction) *tensor.Tensor {
	p := pred.Clamp(bceEpsilon, 1-bceEpsilon)

	positive := target.Mul(p.Log())
	negative := target.Neg().AddScalar(1).Mul(p.Neg().AddScalar(1).Log())

	return reduction.apply(positive.Add(negative).Neg())
}

// Accuracy is the fraction of rows whose highest-scoring class is the correct
// one.
//
// It is not a loss and nothing is differentiated through it — argmax has a zero
// derivative everywhere it is defined. It exists because accuracy is what a
// human wants reported, while cross-entropy is what gradient descent can use.
func Accuracy(logits *tensor.Tensor, targets []int) float64 {
	predicted := logits.Argmax(1)
	if len(predicted) != len(targets) {
		panic(fmt.Sprintf("nn.Accuracy: %d predictions for %d targets",
			len(predicted), len(targets)))
	}

	correct := 0
	for i, p := range predicted {
		if p == targets[i] {
			correct++
		}
	}
	return float64(correct) / float64(len(targets))
}
