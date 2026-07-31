// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// minimiseQuadratic runs an optimiser against f(x) = (x-3)² + 2 and returns
// where it ended up.
//
// The point of a closed-form target is that the test asserts *correctness*
// rather than "the number went down". The minimum is at x = 3, exactly, and an
// optimiser that does not get there is wrong rather than unlucky.
func minimiseQuadratic(o Optimizer, x *tensor.Tensor, steps int) float32 {
	for range steps {
		loss := x.AddScalar(-3).Pow(2).AddScalar(2)
		o.ZeroGrad()
		_ = loss.Backward()
		o.Step()
	}
	return x.Data()[0]
}

func TestSGDFindsTheMinimum(t *testing.T) {
	x := tensor.Scalar(-5).RequiresGrad(true)
	got := minimiseQuadratic(NewSGD([]*tensor.Tensor{x}, 0.1), x, 200)

	if math.Abs(float64(got)-3) > 1e-3 {
		t.Errorf("SGD converged to %v, want 3", got)
	}
}

// stepsToReach counts the updates an optimiser needs to get the loss below a
// threshold, or maxSteps+1 if it never does.
//
// Counting steps rather than measuring the loss at some fixed step matters:
// momentum is a damped oscillator, so it rings on the way down, and a snapshot
// taken at the wrong moment reports a worse number than the run deserves.
func stepsToReach(build func(p *tensor.Tensor) Optimizer, curvature []float32, threshold float32, maxSteps int) int {
	p := tensor.MustNew([]int{len(curvature)}, make([]float32, len(curvature)))
	for i := range p.Data() {
		p.Data()[i] = 1
	}
	p.RequiresGrad(true)

	scale := tensor.MustNew([]int{len(curvature)}, append([]float32(nil), curvature...))
	o := build(p)

	for step := 1; step <= maxSteps; step++ {
		loss := p.Pow(2).Mul(scale).Sum()
		o.ZeroGrad()
		_ = loss.Backward()
		o.Step()

		if loss.Data()[0] < threshold {
			return step
		}
	}
	return maxSteps + 1
}

func TestMomentumHelpsInANarrowValley(t *testing.T) {
	// f(x, y) = 100x² + y² — steep across, shallow along, the shape momentum
	// exists for. The step size is bounded by the steep axis, so plain descent
	// creeps along the shallow one; momentum accumulates the shallow axis's
	// consistent gradient and accelerates.
	//
	// Note that this needs an *ill-conditioned* problem. On a symmetric bowl
	// there is nothing for momentum to fix, and all it does is overshoot and
	// oscillate around the minimum.
	valley := []float32{100, 1}
	params := func(p *tensor.Tensor) []*tensor.Tensor { return []*tensor.Tensor{p} }

	plain := stepsToReach(func(p *tensor.Tensor) Optimizer {
		return NewSGD(params(p), 0.008)
	}, valley, 1e-4, 5000)

	withMomentum := stepsToReach(func(p *tensor.Tensor) Optimizer {
		return NewSGD(params(p), 0.008).WithMomentum(0.9)
	}, valley, 1e-4, 5000)

	if withMomentum >= plain {
		t.Errorf("momentum took %d steps, plain descent %d — momentum should win in a narrow valley",
			withMomentum, plain)
	}
	t.Logf("narrow valley: plain %d steps, momentum %d steps", plain, withMomentum)
}

func TestAdamFindsTheMinimum(t *testing.T) {
	x := tensor.Scalar(-5).RequiresGrad(true)
	got := minimiseQuadratic(NewAdam([]*tensor.Tensor{x}, 0.1), x, 400)

	if math.Abs(float64(got)-3) > 1e-2 {
		t.Errorf("Adam converged to %v, want 3", got)
	}
}

func TestAdamBiasCorrectionMakesTheFirstStepFullSize(t *testing.T) {
	// Without bias correction, m starts at zero and the first update is only
	// (1-β₁) = a tenth of what it should be. With it, the first step moves by
	// almost exactly the learning rate, because m̂/√v̂ is 1 on the first step
	// whatever the gradient's magnitude.
	x := tensor.Scalar(-5).RequiresGrad(true)
	o := NewAdam([]*tensor.Tensor{x}, 0.1)

	before := x.Data()[0]
	minimiseQuadratic(o, x, 1)
	moved := math.Abs(float64(x.Data()[0] - before))

	if math.Abs(moved-0.1) > 1e-3 {
		t.Errorf("first Adam step moved %v, want about the learning rate 0.1", moved)
	}
}

func TestWeightDecayPullsTowardZero(t *testing.T) {
	// With no gradient from any loss, decay alone should shrink the parameter.
	for _, tc := range []struct {
		name string
		make func(p *tensor.Tensor) Optimizer
	}{
		{"SGD", func(p *tensor.Tensor) Optimizer {
			return NewSGD([]*tensor.Tensor{p}, 0.1).WithWeightDecay(0.5)
		}},
		{"Adam", func(p *tensor.Tensor) Optimizer {
			return NewAdam([]*tensor.Tensor{p}, 0.01).WithWeightDecay(0.5)
		}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			p := tensor.Scalar(10).RequiresGrad(true)
			o := tc.make(p)

			for range 50 {
				loss := p.MulScalar(0).Sum() // contributes no gradient
				o.ZeroGrad()
				_ = loss.Backward()
				o.Step()
			}
			if p.Data()[0] >= 10 {
				t.Errorf("weight decay left the parameter at %v, want it shrunk from 10", p.Data()[0])
			}
		})
	}
}

func TestOptimizersSkipParametersWithoutGradients(t *testing.T) {
	// A parameter that took no part in the forward pass has a nil gradient.
	// Stepping it must be a no-op, not a panic.
	unused := tensor.Scalar(5).RequiresGrad(true)

	for _, o := range []Optimizer{
		NewSGD([]*tensor.Tensor{unused}, 0.1).WithMomentum(0.9),
		NewAdam([]*tensor.Tensor{unused}, 0.1),
	} {
		o.ZeroGrad()
		o.Step()
	}
	if unused.Data()[0] != 5 {
		t.Errorf("an ungradiented parameter changed to %v, want 5", unused.Data()[0])
	}
}

func TestZeroGradClearsParameters(t *testing.T) {
	x := tensor.Scalar(2).RequiresGrad(true)
	o := NewSGD([]*tensor.Tensor{x}, 0.1)

	loss := x.MulScalar(3).Sum()
	if err := loss.Backward(); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if x.Grad()[0] == 0 {
		t.Fatal("expected a gradient before zeroing")
	}

	o.ZeroGrad()
	if got := x.Grad()[0]; got != 0 {
		t.Errorf("gradient = %v after ZeroGrad, want 0", got)
	}
}

func TestLearningRateAccessors(t *testing.T) {
	x := tensor.Scalar(1).RequiresGrad(true)
	params := []*tensor.Tensor{x}

	for _, o := range []Optimizer{NewSGD(params, 0.1), NewAdam(params, 0.1)} {
		if got := o.LearningRate(); got != 0.1 {
			t.Errorf("LearningRate() = %v, want 0.1", got)
		}
		o.SetLearningRate(0.5)
		if got := o.LearningRate(); got != 0.5 {
			t.Errorf("after SetLearningRate, LearningRate() = %v, want 0.5", got)
		}
	}
}

// --- initialisers ---

func TestInitialiserVariances(t *testing.T) {
	// Each scheme should produce roughly the variance its formula promises;
	// getting this wrong is what makes deep networks fail to train.
	const in, out = 100, 200

	for _, tc := range []struct {
		name string
		init Initializer
		want float64
	}{
		{"XavierNormal", XavierNormal, 2.0 / (in + out)},
		{"XavierUniform", XavierUniform, 2.0 / (in + out)},
		{"HeNormal", HeNormal, 2.0 / in},
		{"HeUniform", HeUniform, 2.0 / in},
	} {
		t.Run(tc.name, func(t *testing.T) {
			x := tc.init(seeded(), in, out)

			var sum, sumSq float64
			for _, v := range x.Data() {
				sum += float64(v)
				sumSq += float64(v) * float64(v)
			}
			n := float64(x.Len())
			variance := sumSq/n - (sum/n)*(sum/n)

			// Loose: this checks the scale is right, not the distribution.
			if ratio := variance / tc.want; ratio < 0.8 || ratio > 1.25 {
				t.Errorf("variance %.6f, want about %.6f (ratio %.2f)", variance, tc.want, ratio)
			}
		})
	}
}

func TestInitialiserShapes(t *testing.T) {
	for _, init := range []Initializer{
		XavierNormal, XavierUniform, HeNormal, HeUniform, Zeros, Constant(1),
	} {
		got := init(seeded(), 3, 4)
		if got.Len() != 12 {
			t.Errorf("expected 12 values, got %d", got.Len())
		}
	}
	// A 1-D parameter (a bias) must work too.
	if got := HeNormal(seeded(), 5); got.Len() != 5 {
		t.Errorf("1-D init gave %d values, want 5", got.Len())
	}
	// And the degenerate case should not divide by zero.
	if got := XavierNormal(seeded()); got.Len() != 1 {
		t.Errorf("scalar init gave %d values, want 1", got.Len())
	}
}

func TestZerosAndConstant(t *testing.T) {
	for _, v := range Zeros(seeded(), 4).Data() {
		if v != 0 {
			t.Errorf("Zeros produced %v", v)
		}
	}
	for _, v := range Constant(2.5)(seeded(), 4).Data() {
		if v != 2.5 {
			t.Errorf("Constant(2.5) produced %v", v)
		}
	}
}

// --- module plumbing ---

func TestSequentialChainsAndCollects(t *testing.T) {
	model := NewSequential(
		NewDense(3, 4, seeded()),
		ReLU{},
		NewDense(4, 2, seeded()),
	)

	out := model.Forward(tensor.Zeros(5, 3))
	if want := []int{5, 2}; out.Shape()[0] != want[0] || out.Shape()[1] != want[1] {
		t.Errorf("output shape %v, want %v", out.Shape(), want)
	}
	if got, want := len(model.Parameters()), 4; got != want {
		t.Errorf("%d parameters, want %d (two weights, two biases)", got, want)
	}
	if got, want := ParameterCount(model), 3*4+4+4*2+2; got != want {
		t.Errorf("parameter count %d, want %d", got, want)
	}
	if got := len(model.Layers()); got != 3 {
		t.Errorf("%d layers, want 3", got)
	}
	if model.Name() != "Sequential" {
		t.Errorf("Name() = %q", model.Name())
	}
}

func TestParameterOrderIsStable(t *testing.T) {
	// Feature 40's model file format matches saved tensors to parameters by
	// position, so this ordering is a compatibility guarantee, not an accident.
	build := func() Module {
		return NewSequential(
			NewDense(3, 4, seeded()),
			ReLU{},
			NewDense(4, 2, seeded()),
		)
	}

	first, second := build().Parameters(), build().Parameters()
	if len(first) != len(second) {
		t.Fatalf("different parameter counts: %d and %d", len(first), len(second))
	}
	for i := range first {
		fs, ss := first[i].Shape(), second[i].Shape()
		if len(fs) != len(ss) {
			t.Fatalf("parameter %d: shapes %v and %v", i, fs, ss)
		}
		for j := range fs {
			if fs[j] != ss[j] {
				t.Errorf("parameter %d: shapes %v and %v differ", i, fs, ss)
			}
		}
	}
}

func TestSummary(t *testing.T) {
	model := NewSequential(
		NewDense(784, 128, seeded()),
		ReLU{},
		NewDense(128, 10, seeded()),
	)

	got := Summary(model)
	for _, want := range []string{"Dense(784, 128)", "ReLU", "Dense(128, 10)", "(784, 128)", "total"} {
		if !strings.Contains(got, want) {
			t.Errorf("Summary should mention %q:\n%s", want, got)
		}
	}
	// 784*128 + 128 + 128*10 + 10 = 101770
	if !strings.Contains(got, "101770") {
		t.Errorf("Summary should report the total parameter count:\n%s", got)
	}
}

func TestSummaryOfASingleLayer(t *testing.T) {
	if got := Summary(NewDense(2, 3, seeded())); !strings.Contains(got, "Dense(2, 3)") {
		t.Errorf("Summary of a bare layer:\n%s", got)
	}
	if got := Summary(ReLU{}); !strings.Contains(got, "-") {
		t.Errorf("a parameterless module should show a dash:\n%s", got)
	}
}

func TestForwardTraceReturnsEveryLayerOutput(t *testing.T) {
	// The console renders the hidden layer from this. It must return one entry
	// per layer, in order, ending with the same value Forward would give.
	model := NewSequential(
		NewDense(4, 6, seeded()),
		ReLU{},
		NewDense(6, 3, seeded()),
	)
	x := mat([]int{2, 4}, 0.5, -1, 1.5, 2, 0.25, -0.75, 1, 0.1)

	trace := model.ForwardTrace(x)
	if len(trace) != 3 {
		t.Fatalf("%d entries, want one per layer (3)", len(trace))
	}

	wantShapes := [][]int{{2, 6}, {2, 6}, {2, 3}}
	for i, want := range wantShapes {
		if got := trace[i].Shape(); !slices.Equal(got, want) {
			t.Errorf("trace[%d] shape %v, want %v", i, got, want)
		}
	}

	// The last entry must equal an ordinary forward pass.
	if got, want := trace[len(trace)-1].Data(), model.Forward(x).Data(); !slices.Equal(got, want) {
		t.Errorf("the final trace entry differs from Forward:\n got %v\n want %v", got, want)
	}

	// The entry after the ReLU is what the console shows, so it must be
	// non-negative — proof it is reading the activation and not the raw scores.
	for i, v := range trace[1].Data() {
		if v < 0 {
			t.Errorf("post-ReLU activation %d is %v, cannot be negative", i, v)
		}
	}
}
