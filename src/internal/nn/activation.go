// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"fmt"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Activations.
//
// # Why a network needs them at all
//
// Stack two dense layers with nothing between them:
//
//	y = (x·W₁ + b₁)·W₂ + b₂ = x·(W₁W₂) + (b₁W₂ + b₂)
//
// The composition is x·W' + b' — a single dense layer. Ten layers collapse the
// same way. Without a non-linearity between them, depth buys **nothing at all**:
// the whole network can only draw a straight line, whatever its parameter count.
//
// That one line of algebra is the reason this file exists, and feature 20's XOR
// test is its experimental confirmation — XOR is the smallest function no
// straight line can separate.
//
// Activations are modules with no parameters, so they slot into Sequential like
// any layer rather than being a flag on one.

// ReLU is max(0, x) — the default activation of modern networks, because it is
// almost free to compute and its gradient does not vanish for large inputs the
// way sigmoid's does.
type ReLU struct{}

// Forward computes max(0, x).
//
//	d/dx relu(x) = 1 if x > 0, else 0
//
// Note the operand order: tensor.Max routes a tie to its receiver, so putting
// the zeros first is what makes relu'(0) = 0 rather than 1. The derivative at
// exactly zero is undefined and any consistent choice is defensible; 0 is the
// conventional one. It matters less than it looks — an activation landing on
// exactly 0.0 in float32 is vanishingly rare — but an arbitrary choice left
// undocumented is worse than one written down.
func (ReLU) Forward(x *tensor.Tensor) *tensor.Tensor {
	return tensor.Zeros(1).Max(x)
}

// Parameters returns nothing; an activation has none.
func (ReLU) Parameters() []*tensor.Tensor { return nil }

// Name identifies the module.
func (ReLU) Name() string { return "ReLU" }

// LeakyReLU passes a small fraction of the negative side through, so units that
// fall below zero can still recover — the fix for "dying ReLU", where a unit
// gets a large negative bias, outputs zero for every input, receives zero
// gradient forever, and is effectively dead.
type LeakyReLU struct{ Slope float32 }

// NewLeakyReLU builds a leaky ReLU with the given negative slope (0.01 is the
// usual choice).
func NewLeakyReLU(slope float32) *LeakyReLU { return &LeakyReLU{Slope: slope} }

// Forward computes x for x > 0 and slope*x below.
//
//	d/dx = 1 if x > 0, else slope
func (l *LeakyReLU) Forward(x *tensor.Tensor) *tensor.Tensor {
	return x.Max(x.MulScalar(l.Slope))
}

// Parameters returns nothing.
func (l *LeakyReLU) Parameters() []*tensor.Tensor { return nil }

// Name identifies the module.
func (l *LeakyReLU) Name() string { return fmt.Sprintf("LeakyReLU(%g)", l.Slope) }

// Sigmoid squashes any real number into (0, 1), which is what makes it the
// output activation for a yes/no question.
type Sigmoid struct{}

// Forward computes 1 / (1 + e^-x).
//
//	d/dx σ(x) = σ(x)(1 - σ(x))
//
// The naive form is used deliberately. At x = -100, e^100 overflows float32 to
// +Inf and 1/(1+Inf) is 0 — which is the correct answer, reached without a
// special case. At x = +100, e^-100 underflows to 0 and the result is 1.
// Overflow lands on the right value at both ends.
func (Sigmoid) Forward(x *tensor.Tensor) *tensor.Tensor {
	return tensor.Ones(1).Div(x.Neg().Exp().AddScalar(1))
}

// Parameters returns nothing.
func (Sigmoid) Parameters() []*tensor.Tensor { return nil }

// Name identifies the module.
func (Sigmoid) Name() string { return "Sigmoid" }

// Tanh squashes into (-1, 1). Being zero-centred, it tends to train better than
// sigmoid in hidden layers, which is why it was the default before ReLU.
type Tanh struct{}

// Forward computes tanh(x).
//
//	d/dx tanh(x) = 1 - tanh²(x)
func (Tanh) Forward(x *tensor.Tensor) *tensor.Tensor { return x.Tanh() }

// Parameters returns nothing.
func (Tanh) Parameters() []*tensor.Tensor { return nil }

// Name identifies the module.
func (Tanh) Name() string { return "Tanh" }

// Softmax turns a row of scores into a probability distribution: every value in
// (0, 1), each row summing to 1.
//
// **Do not put this before CrossEntropyLoss.** That loss takes raw scores and
// does the softmax internally, in a numerically stable fused form. Applying
// softmax first and then taking its logarithm is the classic way to get NaN out
// of an otherwise correct network. This module is for inference, where the
// probabilities are the thing you actually want to look at.
type Softmax struct{ Axis int }

// NewSoftmax builds a softmax over the given axis (1 for the usual
// batch-first (batch, classes) layout).
func NewSoftmax(axis int) *Softmax { return &Softmax{Axis: axis} }

// Forward computes exp(xᵢ) / Σⱼ exp(xⱼ) along the axis.
//
// The row maximum is subtracted first. That leaves the result unchanged —
// numerator and denominator are both scaled by e^-max — but it caps the largest
// exponent at e⁰, and without it any score above about 88 overflows float32.
// The shift is detached from the graph because it is a numerical device, not
// part of the function being differentiated.
func (s *Softmax) Forward(x *tensor.Tensor) *tensor.Tensor {
	shifted := x.Sub(x.MaxAxis(s.Axis, true).Detach())
	e := shifted.Exp()
	return e.Div(e.SumAxis(s.Axis, true))
}

// Parameters returns nothing.
func (s *Softmax) Parameters() []*tensor.Tensor { return nil }

// Name identifies the module.
func (s *Softmax) Name() string { return fmt.Sprintf("Softmax(axis=%d)", s.Axis) }
