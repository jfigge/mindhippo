// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"fmt"
	"strconv"
	"strings"
)

// Shape arithmetic, with no tensor in sight.
//
// Everything here is a pure function over []int. Getting this layer right first
// is what makes the rest of the package easy: broadcasting, reductions, and the
// backward pass of every operation are all expressed in terms of these.

// numel is the number of elements a shape describes — the product of its
// dimensions. The empty shape describes a single element, since an empty
// product is 1.
func numel(shape []int) int {
	n := 1
	for _, d := range shape {
		n *= d
	}
	return n
}

// strides returns the row-major stride of each axis: how far apart, in the flat
// data slice, two neighbours along that axis are. The last axis always has
// stride 1, which is why iterating it innermost is the cache-friendly order.
//
//	shape (2, 3, 4) -> strides (12, 4, 1)
func strides(shape []int) []int {
	s := make([]int, len(shape))
	acc := 1
	for i := len(shape) - 1; i >= 0; i-- {
		s[i] = acc
		acc *= shape[i]
	}
	return s
}

// unravel converts a flat offset into per-axis indices, writing them into dst
// (which must have one slot per axis). It is the inverse of a dot product with
// the strides.
//
// dst is passed in rather than returned because unravel runs once per element
// in most loops, and allocating there would dominate everything else.
func unravel(offset int, shape, strides []int, dst []int) {
	for i := range shape {
		dst[i] = offset / strides[i]
		offset %= strides[i]
	}
}

// ravel converts per-axis indices back into a flat offset.
func ravel(idx, strides []int) int {
	off := 0
	for i, v := range idx {
		off += v * strides[i]
	}
	return off
}

// sameShape reports whether two shapes are identical.
func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

// shapeString renders a shape the way the error messages and String() do.
func shapeString(shape []int) string {
	parts := make([]string, len(shape))
	for i, d := range shape {
		parts[i] = strconv.Itoa(d)
	}
	return "(" + strings.Join(parts, ", ") + ")"
}

// validateShape rejects the shapes a tensor cannot represent. Dimensions must be
// at least 1: a zero-length axis would make strides ambiguous and buys nothing
// this project needs.
func validateShape(shape []int) error {
	for i, d := range shape {
		if d < 1 {
			return fmt.Errorf("invalid shape %s: dimension %d is %d, want >= 1",
				shapeString(shape), i, d)
		}
	}
	return nil
}

// dimAt returns the size of axis i of a shape that has been right-aligned into
// an n-axis frame, treating missing leading axes as 1. This single convention is
// what "align from the right" means in practice.
func dimAt(shape []int, i, n int) int {
	j := i - (n - len(shape))
	if j < 0 {
		return 1
	}
	return shape[j]
}

// broadcastShapes computes the shape that results from combining a and b under
// NumPy's rules: align the shapes from the right, and at each axis the sizes
// must be equal or one of them must be 1, in which case it stretches.
//
//	(2, 3) with    (3) -> (2, 3)
//	(2, 1) with (1, 3) -> (2, 3)
//	(2, 3) with    (4) -> error
func broadcastShapes(a, b []int) ([]int, error) {
	n := max(len(a), len(b))
	out := make([]int, n)
	for i := range n {
		da, db := dimAt(a, i, n), dimAt(b, i, n)
		switch {
		case da == db:
			out[i] = da
		case da == 1:
			out[i] = db
		case db == 1:
			out[i] = da
		default:
			return nil, fmt.Errorf(
				"shapes %s and %s are not broadcastable: axis %d is %d vs %d",
				shapeString(a), shapeString(b), i, da, db,
			)
		}
	}
	return out, nil
}

// canBroadcast reports whether two shapes can be combined.
func canBroadcast(a, b []int) bool {
	_, err := broadcastShapes(a, b)
	return err == nil
}

// effectiveStrides gives the strides to use when reading a tensor of shape src
// while iterating over the larger shape out.
//
// The trick — and it is the one idea that makes broadcasting cheap — is that a
// stretched axis gets a stride of **zero**. Walking along that axis then reads
// the same element over and over, which is exactly what "stretching" means, with
// no copying and no special cases in the loop body.
//
// src must be broadcastable to out.
func effectiveStrides(src, out []int) []int {
	s := strides(src)
	eff := make([]int, len(out))
	d := len(out) - len(src)
	for i := range out {
		switch {
		case i < d:
			eff[i] = 0 // axis src does not have at all
		case src[i-d] == 1 && out[i] != 1:
			eff[i] = 0 // axis of size 1, stretched
		default:
			eff[i] = s[i-d]
		}
	}
	return eff
}

// unbroadcast sums a gradient shaped `from` back down to shape `to`.
//
// This is the backward pass of broadcasting, and it is where broadcasting bugs
// actually live. The rule follows from the chain rule: if one element of a
// tensor was reused across several positions of an operation's output, it
// influenced all of them, so its gradient is the **sum** of their gradients.
//
// Note the duality that runs through this whole package: the backward pass of a
// broadcast is a reduction, and the backward pass of a reduction is a broadcast.
//
// When no reduction is needed the input slice is returned unchanged, so the
// result must be treated as read-only.
func unbroadcast(grad []float32, from, to []int) []float32 {
	if sameShape(from, to) {
		return grad
	}
	out := make([]float32, numel(to))
	fromStrides := strides(from)
	eff := effectiveStrides(to, from)
	idx := make([]int, len(from))
	for off := range grad {
		unravel(off, from, fromStrides, idx)
		out[ravel(idx, eff)] += grad[off]
	}
	return out
}
