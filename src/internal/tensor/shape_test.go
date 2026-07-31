// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"slices"
	"testing"
)

func TestNumel(t *testing.T) {
	for _, tc := range []struct {
		shape []int
		want  int
	}{
		{nil, 1}, // empty product
		{[]int{1}, 1},
		{[]int{5}, 5},
		{[]int{2, 3}, 6},
		{[]int{2, 3, 4}, 24},
	} {
		if got := numel(tc.shape); got != tc.want {
			t.Errorf("numel(%v) = %d, want %d", tc.shape, got, tc.want)
		}
	}
}

func TestStrides(t *testing.T) {
	for _, tc := range []struct {
		shape, want []int
	}{
		{[]int{5}, []int{1}},
		{[]int{2, 3}, []int{3, 1}},
		{[]int{2, 3, 4}, []int{12, 4, 1}},
	} {
		if got := strides(tc.shape); !slices.Equal(got, tc.want) {
			t.Errorf("strides(%v) = %v, want %v", tc.shape, got, tc.want)
		}
	}
}

func TestUnravelRavelRoundTrip(t *testing.T) {
	shape := []int{2, 3, 4}
	st := strides(shape)
	idx := make([]int, len(shape))

	for off := range numel(shape) {
		unravel(off, shape, st, idx)
		if got := ravel(idx, st); got != off {
			t.Errorf("offset %d unravelled to %v and back to %d", off, idx, got)
		}
		for axis, v := range idx {
			if v < 0 || v >= shape[axis] {
				t.Errorf("offset %d gave out-of-range index %v", off, idx)
			}
		}
	}
}

func TestSameShape(t *testing.T) {
	if !sameShape([]int{2, 3}, []int{2, 3}) {
		t.Error("identical shapes reported different")
	}
	if sameShape([]int{2, 3}, []int{3, 2}) {
		t.Error("(2,3) and (3,2) reported the same")
	}
	if sameShape([]int{2, 3}, []int{2, 3, 1}) {
		t.Error("shapes of different rank reported the same")
	}
}

func TestShapeString(t *testing.T) {
	for _, tc := range []struct {
		shape []int
		want  string
	}{
		{nil, "()"},
		{[]int{5}, "(5)"},
		{[]int{2, 3}, "(2, 3)"},
	} {
		if got := shapeString(tc.shape); got != tc.want {
			t.Errorf("shapeString(%v) = %q, want %q", tc.shape, got, tc.want)
		}
	}
}

func TestValidateShape(t *testing.T) {
	if err := validateShape([]int{2, 3}); err != nil {
		t.Errorf("valid shape rejected: %v", err)
	}
	for _, bad := range [][]int{{0}, {2, 0}, {-1}, {3, -2}} {
		if err := validateShape(bad); err == nil {
			t.Errorf("shape %v should be rejected", bad)
		}
	}
}

func TestDimAt(t *testing.T) {
	// (3) right-aligned into a 3-axis frame is (1, 1, 3).
	shape := []int{3}
	want := []int{1, 1, 3}
	for i, w := range want {
		if got := dimAt(shape, i, 3); got != w {
			t.Errorf("dimAt(%v, %d, 3) = %d, want %d", shape, i, got, w)
		}
	}
}

func TestBroadcastShapes(t *testing.T) {
	for _, tc := range []struct {
		name string
		a, b []int
		want []int
	}{
		{"identical", []int{2, 3}, []int{2, 3}, []int{2, 3}},
		{"row vector", []int{2, 3}, []int{3}, []int{2, 3}},
		{"column against row", []int{2, 1}, []int{1, 3}, []int{2, 3}},
		{"scalar", []int{2, 3}, []int{1}, []int{2, 3}},
		{"extra leading axis", []int{4, 2, 3}, []int{2, 3}, []int{4, 2, 3}},
		{"both stretch", []int{1, 3}, []int{2, 1}, []int{2, 3}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := broadcastShapes(tc.a, tc.b)
			if err != nil {
				t.Fatalf("broadcastShapes(%v, %v): %v", tc.a, tc.b, err)
			}
			if !slices.Equal(got, tc.want) {
				t.Errorf("broadcastShapes(%v, %v) = %v, want %v", tc.a, tc.b, got, tc.want)
			}
			// Broadcasting is symmetric.
			if rev, err := broadcastShapes(tc.b, tc.a); err != nil || !slices.Equal(rev, tc.want) {
				t.Errorf("not symmetric: broadcastShapes(%v, %v) = %v, %v", tc.b, tc.a, rev, err)
			}
		})
	}
}

func TestBroadcastShapesRejectsIncompatible(t *testing.T) {
	for _, tc := range []struct{ a, b []int }{
		{[]int{2, 3}, []int{4}},
		{[]int{2, 3}, []int{3, 2}},
		{[]int{5, 2}, []int{4, 2}},
	} {
		if got, err := broadcastShapes(tc.a, tc.b); err == nil {
			t.Errorf("broadcastShapes(%v, %v) = %v, want an error", tc.a, tc.b, got)
		}
		if canBroadcast(tc.a, tc.b) {
			t.Errorf("canBroadcast(%v, %v) = true, want false", tc.a, tc.b)
		}
	}
	if !canBroadcast([]int{2, 3}, []int{3}) {
		t.Error("canBroadcast((2,3), (3)) = false, want true")
	}
}

func TestEffectiveStridesZeroesStretchedAxes(t *testing.T) {
	out := []int{2, 3}

	// A (3) row stretched down 2 rows: stepping along axis 0 must not move.
	if got := effectiveStrides([]int{3}, out); !slices.Equal(got, []int{0, 1}) {
		t.Errorf("effectiveStrides((3), (2,3)) = %v, want [0 1]", got)
	}
	// A (2,1) column stretched across 3 columns.
	if got := effectiveStrides([]int{2, 1}, out); !slices.Equal(got, []int{1, 0}) {
		t.Errorf("effectiveStrides((2,1), (2,3)) = %v, want [1 0]", got)
	}
	// No stretching at all: the ordinary strides.
	if got := effectiveStrides(out, out); !slices.Equal(got, []int{3, 1}) {
		t.Errorf("effectiveStrides((2,3), (2,3)) = %v, want [3 1]", got)
	}
}

func TestUnbroadcast(t *testing.T) {
	// A (2,3) gradient, laid out as rows [1 2 3] and [4 5 6].
	grad := []float32{1, 2, 3, 4, 5, 6}
	from := []int{2, 3}

	for _, tc := range []struct {
		name string
		to   []int
		want []float32
	}{
		{"no reduction", []int{2, 3}, []float32{1, 2, 3, 4, 5, 6}},
		{"down the rows", []int{3}, []float32{5, 7, 9}},
		{"down the rows, kept", []int{1, 3}, []float32{5, 7, 9}},
		{"across the columns", []int{2, 1}, []float32{6, 15}},
		{"all the way", []int{1, 1}, []float32{21}},
		{"all the way, rank 1", []int{1}, []float32{21}},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got := unbroadcast(grad, from, tc.to)
			if !slices.Equal(got, tc.want) {
				t.Errorf("unbroadcast(%v, %v, %v) = %v, want %v", grad, from, tc.to, got, tc.want)
			}
		})
	}
}

func TestSqueezeAxis(t *testing.T) {
	for _, tc := range []struct {
		shape []int
		axis  int
		want  []int
	}{
		{[]int{2, 3}, 0, []int{3}},
		{[]int{2, 3}, 1, []int{2}},
		{[]int{2, 3, 4}, 1, []int{2, 4}},
		{[]int{5}, 0, []int{1}}, // never leaves an empty shape
	} {
		if got := squeezeAxis(tc.shape, tc.axis); !slices.Equal(got, tc.want) {
			t.Errorf("squeezeAxis(%v, %d) = %v, want %v", tc.shape, tc.axis, got, tc.want)
		}
	}
}

func TestInsertAxis(t *testing.T) {
	for _, tc := range []struct {
		shape []int
		axis  int
		want  []int
	}{
		{[]int{2, 3}, 0, []int{1, 2, 3}},
		{[]int{2, 3}, 1, []int{2, 1, 3}},
		{[]int{2, 3}, 2, []int{2, 3, 1}},
	} {
		if got := insertAxis(tc.shape, tc.axis); !slices.Equal(got, tc.want) {
			t.Errorf("insertAxis(%v, %d) = %v, want %v", tc.shape, tc.axis, got, tc.want)
		}
	}
	assertPanics(t, "insertAxis out of range", func() { insertAxis([]int{2}, 5) })
}

// assertPanics fails the test if fn does not panic.
func assertPanics(t *testing.T, what string, fn func()) {
	t.Helper()
	defer func() {
		if recover() == nil {
			t.Errorf("%s: expected a panic, got none", what)
		}
	}()
	fn()
}
