// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"slices"
	"strings"
	"testing"
)

func TestBackwardRejectsNonScalar(t *testing.T) {
	x := mat([]int{2, 2}, 1, 2, 3, 4).RequiresGrad(true)
	y := x.MulScalar(2)

	err := y.Backward()
	if err == nil {
		t.Fatal("Backward on a (2,2) tensor should fail")
	}
	// The message has to teach, not just refuse.
	for _, want := range []string{"(2, 2)", "single value", "Sum"} {
		if !strings.Contains(err.Error(), want) {
			t.Errorf("error %q should mention %q", err, want)
		}
	}
}

func TestBackwardRejectsGraphWithoutGradients(t *testing.T) {
	x := mat([]int{2}, 1, 2) // no RequiresGrad
	if err := x.Sum().Backward(); err == nil {
		t.Fatal("Backward with nothing requiring a gradient should fail")
	}
}

func TestGradientsAccumulateAcrossUses(t *testing.T) {
	// f = x*x + x, so df/dx = 2x + 1.
	x := mat([]int{3}, 1, 2, 3).RequiresGrad(true)
	f := x.Mul(x).Add(x).Sum()

	if err := f.Backward(); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	want := []float32{3, 5, 7}
	if !slices.Equal(x.Grad(), want) {
		t.Errorf("grad = %v, want %v (2x+1)", x.Grad(), want)
	}
}

func TestGradientsPersistUntilZeroed(t *testing.T) {
	// Two backward passes without zeroing must double the gradient. This is not
	// a wart — it is what makes a tensor used twice correct — and it is exactly
	// why training loops call ZeroGrad.
	x := mat([]int{2}, 1, 2).RequiresGrad(true)

	first := x.MulScalar(3).Sum()
	if err := first.Backward(); err != nil {
		t.Fatalf("first Backward: %v", err)
	}
	if want := []float32{3, 3}; !slices.Equal(x.Grad(), want) {
		t.Fatalf("after one pass grad = %v, want %v", x.Grad(), want)
	}

	second := x.MulScalar(3).Sum()
	if err := second.Backward(); err != nil {
		t.Fatalf("second Backward: %v", err)
	}
	if want := []float32{6, 6}; !slices.Equal(x.Grad(), want) {
		t.Errorf("after two passes grad = %v, want %v (accumulated)", x.Grad(), want)
	}

	// And zeroing puts it back.
	third := x.MulScalar(3).Sum()
	third.ZeroGrad()
	if err := third.Backward(); err != nil {
		t.Fatalf("third Backward: %v", err)
	}
	if want := []float32{3, 3}; !slices.Equal(x.Grad(), want) {
		t.Errorf("after ZeroGrad grad = %v, want %v", x.Grad(), want)
	}
}

func TestNoGradBuildsNoTape(t *testing.T) {
	x := mat([]int{2}, 1, 2).RequiresGrad(true)

	var y *Tensor
	NoGrad(func() {
		if GradEnabled() {
			t.Error("GradEnabled() inside NoGrad should be false")
		}
		y = x.MulScalar(3).Sum()
	})

	if !GradEnabled() {
		t.Error("GradEnabled() should be restored after NoGrad")
	}
	if y.NeedsGrad() {
		t.Error("a tensor built under NoGrad should not require a gradient")
	}
	if !y.IsLeaf() {
		t.Error("a tensor built under NoGrad should have no parents")
	}
	if err := y.Backward(); err == nil {
		t.Error("Backward on a NoGrad result should fail")
	}
}

func TestNoGradNests(t *testing.T) {
	NoGrad(func() {
		NoGrad(func() {})
		if GradEnabled() {
			t.Error("inner NoGrad should not re-enable recording on exit")
		}
	})
	if !GradEnabled() {
		t.Error("recording should be back on at the outermost level")
	}
}

func TestDetachStopsGradients(t *testing.T) {
	x := mat([]int{2}, 1, 2).RequiresGrad(true)
	d := x.Detach()

	if d.NeedsGrad() {
		t.Error("a detached tensor should not require a gradient")
	}
	if !slices.Equal(d.Data(), x.Data()) {
		t.Error("Detach should share the data")
	}
	if err := d.Sum().Backward(); err == nil {
		t.Error("a graph rooted at a detached tensor has nothing to differentiate")
	}
}

func TestLeafAndOpReporting(t *testing.T) {
	x := mat([]int{2}, 1, 2).RequiresGrad(true)
	y := x.Exp()

	if !x.IsLeaf() {
		t.Error("a constructed tensor is a leaf")
	}
	if x.Op() != "" {
		t.Errorf("a leaf has no op, got %q", x.Op())
	}
	if y.IsLeaf() {
		t.Error("the result of an operation is not a leaf")
	}
	if y.Op() != "exp" {
		t.Errorf("Op() = %q, want %q", y.Op(), "exp")
	}
}

func TestNoTapeWhenNothingRequiresGrad(t *testing.T) {
	// Arithmetic on plain data should not build a graph at all.
	a := mat([]int{2}, 1, 2)
	b := mat([]int{2}, 3, 4)

	c := a.Mul(b).Sum()
	if c.NeedsGrad() {
		t.Error("no input required a gradient, so the result should not either")
	}
	if !c.IsLeaf() {
		t.Error("no tape should have been recorded")
	}
}

func TestTopoOrderVisitsSharedNodesOnce(t *testing.T) {
	// A diamond: two paths from the result back to the same leaf.
	x := mat([]int{2}, 1, 2).RequiresGrad(true)
	left := x.MulScalar(2)
	right := x.MulScalar(3)
	out := left.Add(right).Sum()

	order := topoOrder(out)
	seen := map[*Tensor]int{}
	for _, n := range order {
		seen[n]++
	}
	for n, count := range seen {
		if count != 1 {
			t.Errorf("node %s appears %d times in the topological order", n.Op(), count)
		}
	}

	// x is reached twice; every consumer must run before it, so the gradient is
	// 2 + 3 = 5 per element.
	if err := out.Backward(); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if want := []float32{5, 5}; !slices.Equal(x.Grad(), want) {
		t.Errorf("grad = %v, want %v", x.Grad(), want)
	}
}

func TestBackwardHandlesDeepGraphs(t *testing.T) {
	// Recursion in the topological walk would blow the stack here; the explicit
	// stack in topoOrder is what makes this pass.
	x := mat([]int{1}, 1).RequiresGrad(true)
	y := x
	const depth = 20000
	for range depth {
		y = y.AddScalar(1)
	}

	out := y.Sum()
	if err := out.Backward(); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if got := x.Grad()[0]; got != 1 {
		t.Errorf("grad through %d additions = %v, want 1", depth, got)
	}
}

func TestGraphString(t *testing.T) {
	x := mat([]int{2}, 1, 2).RequiresGrad(true)
	out := x.Mul(x).Sum()

	got := out.GraphString()
	for _, want := range []string{"sum", "mul", "leaf", "[grad]", "shared"} {
		if !strings.Contains(got, want) {
			t.Errorf("GraphString should mention %q:\n%s", want, got)
		}
	}
}

func TestZeroGradClearsWholeGraph(t *testing.T) {
	x := mat([]int{2}, 1, 2).RequiresGrad(true)
	mid := x.MulScalar(2)
	out := mid.Sum()

	if err := out.Backward(); err != nil {
		t.Fatalf("Backward: %v", err)
	}
	if mid.Grad() == nil {
		t.Fatal("intermediate node should have a gradient after Backward")
	}

	out.ZeroGrad()
	for _, n := range []*Tensor{x, mid, out} {
		for i, v := range n.Grad() {
			if v != 0 {
				t.Errorf("%s grad[%d] = %v after ZeroGrad, want 0", n.Op(), i, v)
			}
		}
	}
}
