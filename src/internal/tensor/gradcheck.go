// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"fmt"
	"math"
)

// Numerical gradient checking.
//
// This is the most important test tool in mindhippo, because of how gradient
// bugs fail. A wrong derivative does not panic, does not produce NaN, and does
// not make anything obviously break. It produces a model that trains — slowly,
// to a worse answer than it should reach — and there is no symptom to follow.
// You would spend a week suspecting the learning rate.
//
// The check is the definition of a derivative, evaluated numerically: nudge one
// input by a tiny amount in each direction, see how much the output moved, and
// compare that against what the analytic backward pass claimed.
//
//	f'(x) ≈ ( f(x+h) − f(x−h) ) / 2h
//
// The *central* difference is used rather than the one-sided (f(x+h) − f(x)) / h
// because its error falls off as h² rather than h, which buys several digits for
// one extra evaluation.
//
// **Every differentiable operation in this package ships a gradcheck test.** An
// operation without one is not considered to exist.

// DefaultStep is the perturbation used by CheckGradients.
//
// The choice matters more than it looks. Finite differencing trades two errors
// against each other: too large an h and the difference quotient stops
// approximating the derivative (truncation error); too small and f(x+h) and
// f(x−h) round to values so close together that subtracting them destroys the
// significant digits (cancellation error).
//
// float32 carries about 7 decimal digits, so cancellation dominates far sooner
// than most references assume. The textbook 1e-6 — correct for float64 — is a
// disaster here: it leaves barely one significant digit in the difference. 1e-3
// sits near the sweet spot for this precision.
const DefaultStep = 1e-3

// DefaultTolerance is the relative disagreement CheckGradients will accept.
const DefaultTolerance = 2e-2

// CheckGradients compares the analytic gradients produced by fn's backward pass
// against central finite differences, for every element of every input.
//
// fn must build its result from the tensors it is given and reduce to a single
// value, so there is one number to differentiate. It is called many times — once
// forward, then twice per input element — and must be free of side effects, which
// define-by-run makes natural: just write the expression again.
//
// It returns an error rather than taking a *testing.T so that the package does
// not import testing; a library that does gains the test flag set in every
// binary that links it.
func CheckGradients(fn func(inputs []*Tensor) *Tensor, inputs []*Tensor, tol float64) error {
	if len(inputs) == 0 {
		return fmt.Errorf("CheckGradients: no inputs given")
	}
	for _, in := range inputs {
		in.RequiresGrad(true)
	}

	// Analytic: one forward pass, one backward pass.
	out := fn(inputs)
	if len(out.data) != 1 {
		return fmt.Errorf("CheckGradients: fn returned shape %s with %d elements, want a single value",
			shapeString(out.shape), len(out.data))
	}
	out.ZeroGrad()
	if err := out.Backward(); err != nil {
		return fmt.Errorf("CheckGradients: %w", err)
	}

	analytic := make([][]float32, len(inputs))
	for i, in := range inputs {
		if in.grad == nil {
			return fmt.Errorf("CheckGradients: input %d received no gradient at all "+
				"(is it actually used in the expression?)", i)
		}
		analytic[i] = append([]float32(nil), in.grad...)
	}

	// Numeric: perturb each element in turn and re-evaluate.
	for i, in := range inputs {
		for j := range in.data {
			original := in.data[j]

			in.data[j] = original + DefaultStep
			plus := evaluate(fn, inputs)

			in.data[j] = original - DefaultStep
			minus := evaluate(fn, inputs)

			in.data[j] = original

			numeric := (plus - minus) / (2 * DefaultStep)
			claimed := float64(analytic[i][j])

			if d := relativeDiff(claimed, numeric); d > tol {
				return fmt.Errorf(
					"gradient mismatch for input %d element %d: "+
						"backward pass says %g, finite differences say %g "+
						"(relative difference %.4g, tolerance %g)",
					i, j, claimed, numeric, d, tol,
				)
			}
		}
	}
	return nil
}

// evaluate runs fn for its value alone, with the tape switched off so the
// thousands of probe evaluations do not each build a graph.
func evaluate(fn func([]*Tensor) *Tensor, inputs []*Tensor) float64 {
	var v float64
	NoGrad(func() {
		v = float64(fn(inputs).data[0])
	})
	return v
}

// relativeDiff measures disagreement in a way that works across magnitudes.
//
// A plain absolute difference reports failure on large values that agree to
// seven digits; a plain relative difference reports failure on values near zero
// that agree perfectly well in absolute terms. Dividing by max(1, |a|+|b|)
// behaves like an absolute comparison for small values and a relative one for
// large, which is what is wanted at both ends.
func relativeDiff(a, b float64) float64 {
	return math.Abs(a-b) / math.Max(1, math.Abs(a)+math.Abs(b))
}
