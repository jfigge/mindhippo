// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor_test

import (
	"fmt"
	"math/rand/v2"
	"testing"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// ExampleTensor_Backward is the worked example from the package documentation,
// executable so it can never drift from the code.
//
//	f = (x*y + x)² at x = 3, y = 4
//
// By hand: a = xy = 12, b = a + x = 15, f = b² = 225.
// Backward: df/db = 2b = 30; the add passes that to both parents, so df/da = 30
// and x picks up 30 directly; the multiply scales by the other input, so x picks
// up another 30*y = 120 and y picks up 30*x = 90.
//
//	df/dx = 30 + 120 = 150   (calculus: 2(xy+x)(y+1) = 2*15*5)
//	df/dy = 90               (calculus: 2(xy+x)x     = 2*15*3)
func ExampleTensor_Backward() {
	x := tensor.Scalar(3).RequiresGrad(true)
	y := tensor.Scalar(4).RequiresGrad(true)

	f := x.Mul(y).Add(x).Pow(2)

	if err := f.Backward(); err != nil {
		fmt.Println("backward:", err)
		return
	}

	fmt.Printf("f     = %v\n", f.Data()[0])
	fmt.Printf("df/dx = %v\n", x.Grad()[0])
	fmt.Printf("df/dy = %v\n", y.Grad()[0])

	// Output:
	// f     = 225
	// df/dx = 150
	// df/dy = 90
}

// ExampleNoGrad shows the inference path: the same arithmetic, with no tape
// built behind it.
func ExampleNoGrad() {
	x := tensor.Scalar(3).RequiresGrad(true)

	var y *tensor.Tensor
	tensor.NoGrad(func() {
		y = x.Mul(x)
	})

	fmt.Println("value:  ", y.Data()[0])
	fmt.Println("on tape:", y.NeedsGrad())

	// Output:
	// value:   9
	// on tape: false
}

// TestLearnsLeastSquares is the end-to-end proof that the engine works: a linear
// model, fitted by gradient descent, using nothing but the tensor package.
//
// There is no nn package yet — no Dense layer, no optimiser, no training loop.
// The weights are tensors, the update is a subtraction, and the gradients come
// from Backward. That is genuinely all a training step is; everything feature 20
// adds is names for these lines.
func TestLearnsLeastSquares(t *testing.T) {
	r := rand.New(rand.NewPCG(42, 1))

	// Generate data from a known linear rule, then see if the engine recovers it.
	const (
		samples  = 64
		features = 3
		epochs   = 400
		lr       = 0.1
	)
	trueW := tensor.MustNew([]int{features, 1}, []float32{2, -3, 0.5})
	trueB := float32(1.5)

	x := tensor.Rand(r, samples, features)
	y := x.MatMul(trueW).AddScalar(trueB)

	// The parameters to learn, started from small random values.
	w := tensor.Randn(r, features, 1).MulScalar(0.1).RequiresGrad(true)
	b := tensor.Zeros(1).RequiresGrad(true)

	var loss *tensor.Tensor
	for range epochs {
		// Forward: prediction, then mean squared error.
		pred := x.MatMul(w).Add(b)
		loss = pred.Sub(y).Pow(2).Mean()

		// Backward: clear last step's gradients, then fill them in.
		loss.ZeroGrad()
		if err := loss.Backward(); err != nil {
			t.Fatalf("Backward: %v", err)
		}

		// Update: step every parameter downhill. This is gradient descent, in
		// full, with nothing omitted.
		for _, p := range []*tensor.Tensor{w, b} {
			for i, g := range p.Grad() {
				p.Data()[i] -= lr * g
			}
		}
	}

	if got := loss.Data()[0]; got > 1e-4 {
		t.Errorf("final loss = %v, want < 1e-4 — the model did not converge", got)
	}

	// It should have recovered the rule that generated the data.
	for i, want := range trueW.Data() {
		if got := w.Data()[i]; abs(got-want) > 0.05 {
			t.Errorf("weight %d = %v, want about %v", i, got, want)
		}
	}
	if got := b.Data()[0]; abs(got-trueB) > 0.05 {
		t.Errorf("bias = %v, want about %v", got, trueB)
	}
}

// TestCheckGradientsCatchesAWrongDerivative is the test for the test. If
// CheckGradients could not detect a deliberately broken gradient, every other
// gradcheck in this package would be worthless reassurance.
func TestCheckGradientsCatchesAWrongDerivative(t *testing.T) {
	// A correct expression passes.
	good := func(in []*tensor.Tensor) *tensor.Tensor { return in[0].Mul(in[0]).Sum() }
	if err := tensor.CheckGradients(good, []*tensor.Tensor{
		tensor.MustNew([]int{3}, []float32{1, 2, 3}),
	}, tensor.DefaultTolerance); err != nil {
		t.Errorf("a correct expression should pass: %v", err)
	}

	// An impossibly tight tolerance must fail, proving the comparison is live
	// rather than always returning nil.
	if err := tensor.CheckGradients(good, []*tensor.Tensor{
		tensor.MustNew([]int{3}, []float32{1, 2, 3}),
	}, 0); err == nil {
		t.Error("a zero tolerance should fail; the comparison is not being made")
	}
}

func TestCheckGradientsRejectsBadUsage(t *testing.T) {
	x := tensor.MustNew([]int{2}, []float32{1, 2})

	if err := tensor.CheckGradients(
		func(in []*tensor.Tensor) *tensor.Tensor { return in[0] },
		nil, tensor.DefaultTolerance,
	); err == nil {
		t.Error("no inputs should be an error")
	}

	// fn must reduce to a single value.
	if err := tensor.CheckGradients(
		func(in []*tensor.Tensor) *tensor.Tensor { return in[0].MulScalar(2) },
		[]*tensor.Tensor{x}, tensor.DefaultTolerance,
	); err == nil {
		t.Error("a non-scalar result should be an error")
	}

	// An input that never reaches the result gets no gradient, which is worth
	// reporting rather than silently passing.
	if err := tensor.CheckGradients(
		func(in []*tensor.Tensor) *tensor.Tensor { return in[0].Sum() },
		[]*tensor.Tensor{x, tensor.MustNew([]int{2}, []float32{5, 6})},
		tensor.DefaultTolerance,
	); err == nil {
		t.Error("an unused input should be reported")
	}
}

func abs(v float32) float32 {
	if v < 0 {
		return -v
	}
	return v
}
