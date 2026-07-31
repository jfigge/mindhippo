// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"fmt"
	"strings"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// asciiRamp maps brightness to characters, darkest first. Ten levels is enough
// to read a digit and few enough to stay legible in a terminal.
const asciiRamp = " .:-=+*#%@"

// RenderASCII draws a greyscale image as terminal art.
//
// This is thirty lines that repay themselves immediately. It is the fastest
// possible way to answer "is the label actually attached to the right image?",
// and it catches a whole class of pipeline bug — a transposed image, an off-by-
// one in the label offset, pixels read as signed — that no shape assertion will.
// Seeing a 7 and being told it is a 7 is a different kind of confidence from
// seeing that a tensor has the right dimensions.
//
// x must hold width*height values in [0, 1]; a flat 784-element MNIST row is
// rendered by passing width and height of 28.
func RenderASCII(x *tensor.Tensor, width, height int) (string, error) {
	if x.Len() != width*height {
		return "", fmt.Errorf("RenderASCII: %d values for a %dx%d image", x.Len(), width, height)
	}

	var b strings.Builder
	b.Grow(height * (2*width + 1))

	data := x.Data()
	for row := range height {
		for col := range width {
			v := data[row*width+col]
			level := int(v * float32(len(asciiRamp)))
			level = min(max(level, 0), len(asciiRamp)-1)

			// Two characters per pixel: terminal cells are about twice as tall
			// as they are wide, so one character per pixel renders a squashed
			// digit that is much harder to read.
			c := asciiRamp[level]
			b.WriteByte(c)
			b.WriteByte(c)
		}
		b.WriteByte('\n')
	}
	return strings.TrimRight(b.String(), "\n"), nil
}

// RenderExample draws one example of a dataset with its label, assuming square
// images.
func RenderExample(ds Dataset, i int) (string, error) {
	if i < 0 || i >= ds.Len() {
		return "", fmt.Errorf("RenderExample: index %d out of range for %d examples", i, ds.Len())
	}

	x, label := ds.Example(i)
	side := isqrt(x.Len())
	if side*side != x.Len() {
		return "", fmt.Errorf("RenderExample: %d features is not a square image", x.Len())
	}

	art, err := RenderASCII(x, side, side)
	if err != nil {
		return "", err
	}
	return fmt.Sprintf("example %d — label %d\n%s", i, label, art), nil
}

// isqrt is the integer square root, by the obvious search. Called once per
// render; there is nothing to gain from being clever.
func isqrt(n int) int {
	r := 0
	for (r+1)*(r+1) <= n {
		r++
	}
	return r
}
