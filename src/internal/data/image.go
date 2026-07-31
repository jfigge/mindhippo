// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"fmt"
	"image"
	_ "image/jpeg" // register the JPEG decoder
	_ "image/png"  // register the PNG decoder
	"io"
	"math"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Turning an arbitrary image into something an MNIST-trained model recognises.
//
// This is the single most under-appreciated step in the whole project, and the
// most common reason a working digit classifier appears broken on real input.
//
// MNIST digits are **not raw scans**. Every one was put through a specific
// pipeline: rendered white-on-black, cropped to its ink, scaled to fit a 20x20
// box with the aspect ratio preserved, and placed in a 28x28 field centred by
// **centre of mass** rather than by bounding box. A model trained on that has
// never seen a digit that fills the frame, or sits in a corner, or is drawn dark
// on light — and it will confidently produce nonsense for all three.
//
// So PrepareImage reproduces those steps rather than simply resizing. And there
// is exactly one implementation of them, here, in Go: the training pipeline, the
// CLI, and feature 60's browser canvas all call this function. Reimplementing it
// in JavaScript for the canvas would produce a second version that drifts, and
// the resulting model would pass every test and fail in the browser.

// Constants of MNIST's own preprocessing.
const (
	// mnistInnerBox is the box the digit is scaled to fit, inside the 28x28
	// field. The 4-pixel margin on each side is part of the dataset's design.
	mnistInnerBox = 20

	// maxImageDimension rejects absurd input before it is decoded. An image
	// header claiming 50000x50000 must not become an allocation.
	maxImageDimension = 4096
)

// PrepareImage converts an arbitrary image into a 784-element tensor matching
// MNIST's conventions, ready to feed to a model trained on it.
//
// The returned tensor has shape (1, 784) — a batch of one, per the project's
// batch-first convention.
func PrepareImage(img image.Image) (*tensor.Tensor, error) {
	bounds := img.Bounds()
	width, height := bounds.Dx(), bounds.Dy()

	if width < 1 || height < 1 {
		return nil, fmt.Errorf("image is %dx%d", width, height)
	}
	if width > maxImageDimension || height > maxImageDimension {
		return nil, fmt.Errorf("image is %dx%d, over the %d pixel limit",
			width, height, maxImageDimension)
	}

	// 1. Greyscale, as ink intensity: 1 is a fully inked pixel.
	ink := make([]float64, width*height)
	var sum float64
	for y := range height {
		for x := range width {
			r, g, b, _ := img.At(bounds.Min.X+x, bounds.Min.Y+y).RGBA()
			// Rec. 601 luma. The colour weights matter less than consistency,
			// but a plain mean visibly misjudges reds and blues.
			luma := (0.299*float64(r) + 0.587*float64(g) + 0.114*float64(b)) / 65535
			ink[y*width+x] = luma
			sum += luma
		}
	}

	// 2. Invert if the image is dark ink on a light background, which is what a
	// scan or a photograph gives. MNIST is the other way round.
	if sum/float64(len(ink)) > 0.5 {
		for i := range ink {
			ink[i] = 1 - ink[i]
		}
	}

	// 3. Crop to the ink. Anything below the threshold is treated as background,
	// so JPEG noise in the margins does not become part of the digit.
	const inkThreshold = 0.08
	minX, minY, maxX, maxY := width, height, -1, -1
	for y := range height {
		for x := range width {
			if ink[y*width+x] > inkThreshold {
				minX, minY = min(minX, x), min(minY, y)
				maxX, maxY = max(maxX, x), max(maxY, y)
			}
		}
	}
	if maxX < 0 {
		return nil, fmt.Errorf("image is blank: no pixel is brighter than the ink threshold")
	}

	cropW, cropH := maxX-minX+1, maxY-minY+1

	// 4. Scale the crop to fit a 20x20 box, preserving the aspect ratio, by area
	// averaging. A 1 is tall and thin; stretching it to a square would make it
	// look like nothing in the training set.
	scale := float64(mnistInnerBox) / float64(max(cropW, cropH))
	boxW := max(1, int(math.Round(float64(cropW)*scale)))
	boxH := max(1, int(math.Round(float64(cropH)*scale)))
	scaled := resizeArea(ink, width, minX, minY, cropW, cropH, boxW, boxH)

	// 5. Place it in a 28x28 field, centred by centre of mass. MNIST centres by
	// the digit's mass, not its bounding box, which puts the heavy part of a 7
	// or a 4 where the model expects it.
	return placeByCentreOfMass(scaled, boxW, boxH)
}

// PrepareImageFrom decodes an image from r and prepares it.
func PrepareImageFrom(r io.Reader) (*tensor.Tensor, error) {
	img, format, err := image.Decode(r)
	if err != nil {
		return nil, fmt.Errorf("decoding image: %w", err)
	}
	out, err := PrepareImage(img)
	if err != nil {
		return nil, fmt.Errorf("%s image: %w", format, err)
	}
	return out, nil
}

// resizeArea scales a rectangle of src down to dstW x dstH by averaging the
// source pixels that fall into each destination pixel.
//
// Area averaging rather than nearest-neighbour or bilinear: when shrinking by a
// large factor — a 280x280 canvas to 20x20 is 14:1 — sampling throws away most
// of the image, and a thin stroke can vanish between the samples entirely.
// Averaging keeps every pixel's contribution.
func resizeArea(src []float64, srcStride, offsetX, offsetY, srcW, srcH, dstW, dstH int) []float64 {
	dst := make([]float64, dstW*dstH)

	for dy := range dstH {
		y0 := offsetY + dy*srcH/dstH
		y1 := max(offsetY+(dy+1)*srcH/dstH, y0+1)

		for dx := range dstW {
			x0 := offsetX + dx*srcW/dstW
			x1 := max(offsetX+(dx+1)*srcW/dstW, x0+1)

			var total float64
			var count int
			for y := y0; y < y1; y++ {
				for x := x0; x < x1; x++ {
					total += src[y*srcStride+x]
					count++
				}
			}
			dst[dy*dstW+dx] = total / float64(count)
		}
	}
	return dst
}

// placeByCentreOfMass drops a scaled digit into a 28x28 field so that its centre
// of mass sits at the centre.
func placeByCentreOfMass(box []float64, boxW, boxH int) (*tensor.Tensor, error) {
	var massX, massY, mass float64
	for y := range boxH {
		for x := range boxW {
			v := box[y*boxW+x]
			massX += float64(x) * v
			massY += float64(y) * v
			mass += v
		}
	}
	if mass == 0 {
		return nil, fmt.Errorf("image is blank after scaling")
	}

	// Offset so the centre of mass lands on the field's centre.
	centreX, centreY := massX/mass, massY/mass
	offsetX := int(math.Round(float64(MNISTWidth)/2 - centreX))
	offsetY := int(math.Round(float64(MNISTHeight)/2 - centreY))

	pixels := make([]float32, MNISTPixels)
	for y := range boxH {
		ty := y + offsetY
		if ty < 0 || ty >= MNISTHeight {
			continue
		}
		for x := range boxW {
			tx := x + offsetX
			if tx < 0 || tx >= MNISTWidth {
				continue
			}
			// Clamp: area averaging cannot exceed 1, but rounding in the luma
			// conversion can leave a value a hair above it.
			v := min(max(box[y*boxW+x], 0), 1)
			pixels[ty*MNISTWidth+tx] = float32(v)
		}
	}

	return tensor.New([]int{1, MNISTPixels}, pixels)
}
