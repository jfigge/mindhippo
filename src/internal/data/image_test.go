// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"bytes"
	"image"
	"image/color"
	"image/png"
	"math"
	"strings"
	"testing"
)

// drawDigit renders a filled rectangle of "ink" into an image, so tests can
// control exactly where the mass is.
func drawDigit(width, height, x0, y0, w, h int, inkIsWhite bool) *image.Gray {
	img := image.NewGray(image.Rect(0, 0, width, height))

	background, ink := uint8(0), uint8(255)
	if !inkIsWhite {
		background, ink = 255, 0
	}
	for y := range height {
		for x := range width {
			img.SetGray(x, y, color.Gray{Y: background})
		}
	}
	for y := y0; y < y0+h; y++ {
		for x := x0; x < x0+w; x++ {
			img.SetGray(x, y, color.Gray{Y: ink})
		}
	}
	return img
}

// centreOfMass of a prepared 28x28 tensor.
func centreOfMass(t *testing.T, prepared []float32) (x, y float64) {
	t.Helper()

	var mx, my, mass float64
	for row := range MNISTHeight {
		for col := range MNISTWidth {
			v := float64(prepared[row*MNISTWidth+col])
			mx += float64(col) * v
			my += float64(row) * v
			mass += v
		}
	}
	if mass == 0 {
		t.Fatal("prepared image is blank")
	}
	return mx / mass, my / mass
}

func TestPrepareImageShapeAndRange(t *testing.T) {
	img := drawDigit(100, 100, 30, 20, 20, 50, true)

	got, err := PrepareImage(img)
	if err != nil {
		t.Fatalf("PrepareImage: %v", err)
	}

	if shape := got.Shape(); len(shape) != 2 || shape[0] != 1 || shape[1] != MNISTPixels {
		t.Errorf("shape %v, want (1, %d) — a batch of one", shape, MNISTPixels)
	}
	for i, v := range got.Data() {
		if v < 0 || v > 1 {
			t.Fatalf("pixel %d is %v, outside [0, 1]", i, v)
		}
	}
}

func TestPrepareImageCentresByMass(t *testing.T) {
	// A digit stuck in the top-left corner must come back centred; MNIST models
	// have never seen anything else.
	corner := drawDigit(200, 200, 5, 5, 30, 40, true)

	got, err := PrepareImage(corner)
	if err != nil {
		t.Fatalf("PrepareImage: %v", err)
	}

	x, y := centreOfMass(t, got.Data())
	const centre = 14.0
	if math.Abs(x-centre) > 1.5 || math.Abs(y-centre) > 1.5 {
		t.Errorf("centre of mass is (%.1f, %.1f), want about (%.1f, %.1f)", x, y, centre, centre)
	}
}

func TestPrepareImageInvertsDarkOnLight(t *testing.T) {
	// A scan or a photo is dark ink on light paper. MNIST is the other way
	// round, so this must be detected and flipped.
	light := drawDigit(100, 100, 35, 25, 25, 50, false)

	got, err := PrepareImage(light)
	if err != nil {
		t.Fatalf("PrepareImage: %v", err)
	}

	// After inversion the background must be near zero and the ink near one.
	var bright, dark int
	for _, v := range got.Data() {
		if v > 0.5 {
			bright++
		} else {
			dark++
		}
	}
	if bright == 0 {
		t.Error("no bright pixels — the image was not inverted")
	}
	if bright > dark {
		t.Errorf("%d bright vs %d dark pixels; the digit should be a minority of the field",
			bright, dark)
	}
}

func TestPrepareImagePreservesAspectRatio(t *testing.T) {
	// A tall thin stroke — a 1 — must stay tall and thin. Stretching it to fill
	// a square would make it resemble nothing in the training set.
	tall := drawDigit(200, 200, 90, 20, 20, 160, true)

	got, err := PrepareImage(tall)
	if err != nil {
		t.Fatalf("PrepareImage: %v", err)
	}

	// Measure the ink's extent in the prepared image.
	minX, maxX, minY, maxY := MNISTWidth, -1, MNISTHeight, -1
	for row := range MNISTHeight {
		for col := range MNISTWidth {
			if got.Data()[row*MNISTWidth+col] > 0.3 {
				minX, maxX = min(minX, col), max(maxX, col)
				minY, maxY = min(minY, row), max(maxY, row)
			}
		}
	}
	if maxX < 0 {
		t.Fatal("prepared image is blank")
	}

	width, height := maxX-minX+1, maxY-minY+1
	if height <= width {
		t.Errorf("a tall stroke came back %dx%d — the aspect ratio was not preserved", width, height)
	}
	if height > mnistInnerBox+2 {
		t.Errorf("ink spans %d rows, over the %d box MNIST scales to", height, mnistInnerBox)
	}
}

func TestPrepareImageRejectsBlank(t *testing.T) {
	blank := image.NewGray(image.Rect(0, 0, 50, 50))

	_, err := PrepareImage(blank)
	if err == nil {
		t.Fatal("a blank image should be an error, not a confident prediction")
	}
	if !strings.Contains(err.Error(), "blank") {
		t.Errorf("error %q should say the image is blank", err)
	}
}

func TestPrepareImageRejectsAbsurdDimensions(t *testing.T) {
	// Bounds are checked before any per-pixel work, so a hostile header cannot
	// turn into an enormous allocation.
	huge := image.NewGray(image.Rect(0, 0, maxImageDimension+1, 10))

	_, err := PrepareImage(huge)
	if err == nil {
		t.Fatal("an oversized image should be rejected")
	}
	if !strings.Contains(err.Error(), "limit") {
		t.Errorf("error %q should mention the limit", err)
	}

	if _, err := PrepareImage(image.NewGray(image.Rect(0, 0, 0, 0))); err == nil {
		t.Error("an empty image should be rejected")
	}
}

func TestPrepareImageHandlesATinyInput(t *testing.T) {
	// Smaller than the target box: the scaler must not divide by zero or drop
	// the digit entirely.
	tiny := drawDigit(6, 6, 2, 1, 2, 4, true)

	got, err := PrepareImage(tiny)
	if err != nil {
		t.Fatalf("PrepareImage: %v", err)
	}
	var mass float32
	for _, v := range got.Data() {
		mass += v
	}
	if mass == 0 {
		t.Error("a tiny digit came back blank")
	}
}

func TestPrepareImageFromPNG(t *testing.T) {
	img := drawDigit(120, 120, 40, 30, 30, 60, true)

	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatalf("png.Encode: %v", err)
	}

	got, err := PrepareImageFrom(bytes.NewReader(buf.Bytes()))
	if err != nil {
		t.Fatalf("PrepareImageFrom: %v", err)
	}
	if got.Len() != MNISTPixels {
		t.Errorf("got %d values, want %d", got.Len(), MNISTPixels)
	}

	if _, err := PrepareImageFrom(strings.NewReader("not an image")); err == nil {
		t.Error("undecodable input should be an error")
	}
}

func TestPrepareImageOnARealDigitLooksRight(t *testing.T) {
	// The end-to-end check: take a genuine MNIST digit, blow it up into an
	// image the way a drawing canvas would produce, put it back through
	// PrepareImage, and confirm what comes out still resembles the original.
	//
	// This is the property the whole file exists for. If preprocessing drifts,
	// a model trained on MNIST stops recognising its own data.
	ds, err := LoadMNIST("../../testdata/mnist-subset", Train)
	if err != nil {
		t.Fatalf("LoadMNIST: %v", err)
	}

	original, label := ds.Example(0)

	// Render at 10x, as a 280x280 canvas would.
	const scale = 10
	canvas := image.NewGray(image.Rect(0, 0, MNISTWidth*scale, MNISTHeight*scale))
	for row := range MNISTHeight {
		for col := range MNISTWidth {
			v := uint8(original.Data()[row*MNISTWidth+col] * 255)
			for dy := range scale {
				for dx := range scale {
					canvas.SetGray(col*scale+dx, row*scale+dy, color.Gray{Y: v})
				}
			}
		}
	}

	prepared, err := PrepareImage(canvas)
	if err != nil {
		t.Fatalf("PrepareImage: %v", err)
	}

	// Correlate the round-tripped image against the original. MNIST digits are
	// already cropped and centred, so a faithful pipeline changes them very
	// little.
	var dot, normA, normB float64
	for i := range MNISTPixels {
		a := float64(original.Data()[i])
		b := float64(prepared.Data()[i])
		dot += a * b
		normA += a * a
		normB += b * b
	}
	similarity := dot / (math.Sqrt(normA) * math.Sqrt(normB))

	if similarity < 0.85 {
		art, _ := RenderASCII(prepared.Reshape(MNISTPixels), MNISTWidth, MNISTHeight)
		t.Errorf("a round-tripped digit correlates only %.3f with the original (label %d):\n%s",
			similarity, label, art)
	}
	t.Logf("round-trip similarity %.3f for a %d", similarity, label)
}
