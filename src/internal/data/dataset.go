// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"fmt"
	"math/rand/v2"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Dataset is a finite, indexable collection of labelled examples.
//
// The training loop in feature 40 is written once against this interface and
// never modified again: feature 80's text corpora and anything later implement
// the same four methods and drop straight in.
//
// Labels are **integer class indices**, not tensors. That matches
// nn.CrossEntropyLoss, which takes indices directly, and avoids wrapping a
// single int in a tensor only to unwrap it a moment later. Everything mindhippo
// trains — digit classification, intent classification, next-token prediction —
// is a choice among classes.
type Dataset interface {
	// Len is the number of examples.
	Len() int
	// Example returns one example's features and its class index. The returned
	// tensor may share memory with the dataset and must not be modified.
	Example(i int) (x *tensor.Tensor, label int)
	// Shape is the shape of a single example's features, without a batch axis.
	Shape() []int
	// Classes is the number of distinct labels.
	Classes() int
	// Name identifies the dataset for reporting.
	Name() string
}

// Transformer is implemented by datasets that record how their features were
// preprocessed.
//
// This is not decoration. The transform applied at training time must be applied
// identically at inference time, or the model works in every test and fails on
// real input. Feature 40 records this string in the model file so the server can
// apply the same one; see the package documentation.
type Transformer interface {
	Transform() string
}

// TensorDataset holds every example in memory, in one contiguous tensor.
type TensorDataset struct {
	features  *tensor.Tensor // (n, ...featureShape)
	labels    []int
	shape     []int
	classes   int
	name      string
	transform string
}

// NewTensorDataset builds a dataset from a features tensor whose first axis is
// the example index, and one label per example.
func NewTensorDataset(name string, features *tensor.Tensor, labels []int, classes int) (*TensorDataset, error) {
	if features.Dims() < 2 {
		return nil, fmt.Errorf("%s: features need an example axis and at least one feature axis, got shape %v",
			name, features.Shape())
	}
	shape := features.Shape()
	if shape[0] != len(labels) {
		return nil, fmt.Errorf("%s: %d examples but %d labels", name, shape[0], len(labels))
	}
	if classes < 1 {
		return nil, fmt.Errorf("%s: %d classes, want at least 1", name, classes)
	}
	for i, l := range labels {
		if l < 0 || l >= classes {
			return nil, fmt.Errorf("%s: label %d at example %d is out of range for %d classes",
				name, l, i, classes)
		}
	}

	return &TensorDataset{
		features:  features,
		labels:    labels,
		shape:     shape[1:],
		classes:   classes,
		name:      name,
		transform: "none",
	}, nil
}

// Len is the number of examples.
func (d *TensorDataset) Len() int { return len(d.labels) }

// Shape is the shape of one example.
func (d *TensorDataset) Shape() []int { return append([]int(nil), d.shape...) }

// Classes is the number of distinct labels.
func (d *TensorDataset) Classes() int { return d.classes }

// Name identifies the dataset.
func (d *TensorDataset) Name() string { return d.name }

// Transform names the preprocessing applied to the features.
func (d *TensorDataset) Transform() string { return d.transform }

// SetTransform records the preprocessing applied to the features.
func (d *TensorDataset) SetTransform(t string) { d.transform = t }

// Example returns a **view** onto example i — it shares memory with the dataset
// rather than copying, which is safe because no tensor operation mutates its
// inputs, and which keeps batching from allocating a copy of the epoch.
func (d *TensorDataset) Example(i int) (*tensor.Tensor, int) {
	stride := 1
	for _, dim := range d.shape {
		stride *= dim
	}
	window := d.features.Data()[i*stride : (i+1)*stride]
	return tensor.MustNew(d.shape, window), d.labels[i]
}

// Features returns the whole underlying tensor. Used by the batcher's fast path
// and by fixtures; treat it as read-only.
func (d *TensorDataset) Features() *tensor.Tensor { return d.features }

// Labels returns every label, in order. Treat it as read-only.
func (d *TensorDataset) Labels() []int { return d.labels }

// Subset is a view of some of another dataset's examples, selected by index.
// Splitting never copies data.
type Subset struct {
	parent  Dataset
	indices []int
	name    string
}

// NewSubset builds a view over the given indices of parent.
func NewSubset(parent Dataset, indices []int, name string) (*Subset, error) {
	for _, i := range indices {
		if i < 0 || i >= parent.Len() {
			return nil, fmt.Errorf("subset index %d out of range for a dataset of %d examples",
				i, parent.Len())
		}
	}
	return &Subset{parent: parent, indices: indices, name: name}, nil
}

// Len is the number of examples in the view.
func (s *Subset) Len() int { return len(s.indices) }

// Example returns the underlying example at the i'th selected index.
func (s *Subset) Example(i int) (*tensor.Tensor, int) { return s.parent.Example(s.indices[i]) }

// Shape is the shape of one example.
func (s *Subset) Shape() []int { return s.parent.Shape() }

// Classes is the number of distinct labels.
func (s *Subset) Classes() int { return s.parent.Classes() }

// Name identifies the subset.
func (s *Subset) Name() string { return s.name }

// Transform passes through the parent's preprocessing record.
func (s *Subset) Transform() string {
	if t, ok := s.parent.(Transformer); ok {
		return t.Transform()
	}
	return "none"
}

// Indices returns the parent indices this view selects. Used by tests that check
// a split is genuinely disjoint.
func (s *Subset) Indices() []int { return append([]int(nil), s.indices...) }

// Split partitions a dataset in two by a random permutation, with frac of the
// examples in the first part.
//
// The two parts are **disjoint** and together cover every example. That is worth
// stating as a guarantee rather than an intention: an overlap between a training
// set and a validation set produces a validation score that measures memory
// rather than learning, and nothing about the number looks wrong.
func Split(ds Dataset, frac float64, r *rand.Rand) (first, second *Subset, err error) {
	if frac <= 0 || frac >= 1 {
		return nil, nil, fmt.Errorf("Split: fraction %v must be between 0 and 1 exclusive", frac)
	}

	perm := r.Perm(ds.Len())
	cut := int(float64(ds.Len()) * frac)
	if cut == 0 || cut == ds.Len() {
		return nil, nil, fmt.Errorf("Split: fraction %v leaves one side empty for %d examples",
			frac, ds.Len())
	}

	first, err = NewSubset(ds, perm[:cut], ds.Name()+"[a]")
	if err != nil {
		return nil, nil, err
	}
	second, err = NewSubset(ds, perm[cut:], ds.Name()+"[b]")
	if err != nil {
		return nil, nil, err
	}
	return first, second, nil
}

// OneHot turns class indices into rows with a 1 in the labelled column.
//
// nn.CrossEntropyLoss does not need this — it takes indices directly, which is
// both faster and clearer. It is here for the occasional case that does, and to
// make the encoding concrete for anyone who has only read about it.
func OneHot(labels []int, classes int) (*tensor.Tensor, error) {
	out := tensor.Zeros(len(labels), classes)
	for i, l := range labels {
		if l < 0 || l >= classes {
			return nil, fmt.Errorf("OneHot: label %d at %d is out of range for %d classes", l, i, classes)
		}
		out.Data()[i*classes+l] = 1
	}
	return out, nil
}

// ClassCounts tallies how many examples carry each label — the first thing to
// look at when a model's accuracy is suspiciously close to the frequency of the
// most common class.
func ClassCounts(ds Dataset) []int {
	counts := make([]int, ds.Classes())
	for i := range ds.Len() {
		_, label := ds.Example(i)
		counts[label]++
	}
	return counts
}
