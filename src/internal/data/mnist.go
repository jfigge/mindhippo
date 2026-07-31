// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"errors"
	"fmt"
	"os"
	"path/filepath"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// MNIST: 70 000 handwritten digits, 28x28 greyscale, split 60 000 train and
// 10 000 test. Assembled by LeCun, Cortes and Burges in 1998 from US Census
// Bureau employees and American high-school students, and the dataset every
// practitioner starts with — small enough to train on a laptop, hard enough that
// a linear model visibly falls short of a network.
//
// It is worth knowing that MNIST digits are **not raw scans**. They were
// size-normalised to fit a 20x20 box and centred by centre of mass in a 28x28
// field. A model trained on them expects that treatment, which is why feature
// 40's image preprocessing reproduces it step for step rather than simply
// resizing.

// MNIST image geometry.
const (
	MNISTWidth   = 28
	MNISTHeight  = 28
	MNISTPixels  = MNISTWidth * MNISTHeight
	MNISTClasses = 10
)

// TransformScale255 divides raw 0-255 pixel bytes by 255 to land in [0, 1].
//
// mindhippo deliberately stops there rather than also standardising to zero mean
// and unit variance, as many tutorials do. The extra step buys very little on
// MNIST, and it would have to be reproduced exactly at inference time — in the
// CLI and in the browser — where any mismatch produces a model that passes every
// test and fails on real input.
const TransformScale255 = "scale255"

// Part selects which half of MNIST to load.
type Part string

// The two MNIST splits.
const (
	Train Part = "train"
	Test  Part = "test"
)

// ErrDatasetMissing is returned when the MNIST files are not on disk.
var ErrDatasetMissing = errors.New("dataset not found")

// mnistFiles names the image and label file for each part.
func mnistFiles(part Part) (images, labels string, err error) {
	switch part {
	case Train:
		return "train-images-idx3-ubyte", "train-labels-idx1-ubyte", nil
	case Test:
		return "t10k-images-idx3-ubyte", "t10k-labels-idx1-ubyte", nil
	default:
		return "", "", fmt.Errorf("unknown MNIST part %q, want %q or %q", part, Train, Test)
	}
}

// LoadMNIST reads one part of MNIST from dir, scaling pixels to [0, 1] and
// flattening each image to a 784-element row.
//
// A missing dataset returns an error naming the command that fetches it, wrapped
// around ErrDatasetMissing. Library code in mindhippo never downloads anything on
// its own; see FetchMNIST.
func LoadMNIST(dir string, part Part) (*TensorDataset, error) {
	imageFile, labelFile, err := mnistFiles(part)
	if err != nil {
		return nil, err
	}

	imagePath := filepath.Join(dir, imageFile)
	labelPath := filepath.Join(dir, labelFile)

	if _, err := os.Stat(imagePath); err != nil {
		return nil, fmt.Errorf("%w: no MNIST %s images at %s — run `make dataset` to fetch them",
			ErrDatasetMissing, part, imagePath)
	}

	images, err := ReadIDXFile(imagePath)
	if err != nil {
		return nil, err
	}
	labels, err := ReadIDXFile(labelPath)
	if err != nil {
		return nil, err
	}

	return buildMNIST(string(part), images, labels)
}

// buildMNIST turns a parsed image and label pair into a dataset.
func buildMNIST(name string, images, labels *IDX) (*TensorDataset, error) {
	if len(images.Dims) != 3 {
		return nil, fmt.Errorf("MNIST images should have 3 dimensions, got %v", images.Dims)
	}
	if len(labels.Dims) != 1 {
		return nil, fmt.Errorf("MNIST labels should have 1 dimension, got %v", labels.Dims)
	}

	count := images.Dims[0]
	height, width := images.Dims[1], images.Dims[2]
	if height != MNISTHeight || width != MNISTWidth {
		return nil, fmt.Errorf("MNIST images should be %dx%d, got %dx%d",
			MNISTHeight, MNISTWidth, height, width)
	}
	if labels.Dims[0] != count {
		return nil, fmt.Errorf("MNIST has %d images but %d labels", count, labels.Dims[0])
	}

	pixels := make([]float32, len(images.Data))
	for i, b := range images.Data {
		pixels[i] = float32(b) / 255
	}

	classes := make([]int, count)
	for i, b := range labels.Data {
		if int(b) >= MNISTClasses {
			return nil, fmt.Errorf("MNIST label %d at index %d is not a digit", b, i)
		}
		classes[i] = int(b)
	}

	features, err := tensor.New([]int{count, MNISTPixels}, pixels)
	if err != nil {
		return nil, err
	}

	ds, err := NewTensorDataset("mnist-"+name, features, classes, MNISTClasses)
	if err != nil {
		return nil, err
	}
	ds.SetTransform(TransformScale255)
	return ds, nil
}
