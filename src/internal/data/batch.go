// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"fmt"
	"math/rand/v2"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Batching and shuffling.
//
// # Why batches
//
// Two reasons, one statistical and one about hardware.
//
// Updating the weights after every single example makes each step cheap but
// wildly noisy — one odd example jerks the whole model. Updating after the
// entire dataset gives the true gradient but one step per pass, which is far too
// slow. A batch of a few dozen averages the noise down while still taking
// thousands of steps per epoch, and the noise that remains turns out to help:
// it shakes the model out of poor local minima.
//
// The hardware reason is that a batched forward pass is one matrix multiply of
// (batch x features) by (features x units), and a matrix multiply reuses each
// loaded value across the whole batch. One example at a time reloads the weights
// for every example and runs at a fraction of the speed.
//
// # Why shuffling
//
// MNIST arrives grouped in no particular order, but many datasets do not. Show a
// network every zero, then every one, and it learns the order rather than the
// digits: by the time it reaches the nines it has forgotten the zeros, because
// nothing has contradicted "everything is a nine" for thousands of steps.
// Shuffling every epoch removes the question.

// Batcher yields batches of examples from a dataset.
type Batcher struct {
	ds        Dataset
	batchSize int
	shuffle   bool
	dropLast  bool
	r         *rand.Rand

	order []int
	pos   int

	featureLen int
	batchShape []int
}

// BatcherOption customises a Batcher.
type BatcherOption func(*Batcher)

// WithShuffle reshuffles the example order at the start of every epoch. On by
// default for a batcher given a source of randomness.
func WithShuffle(on bool) BatcherOption {
	return func(b *Batcher) { b.shuffle = on }
}

// WithDropLast discards a final short batch.
//
// Off by default. A silently dropped tail is a silently wrong evaluation metric
// — the last 40 examples of a 10 000-example test set simply not counted — and
// that is a bad default to have.
func WithDropLast(on bool) BatcherOption {
	return func(b *Batcher) { b.dropLast = on }
}

// NewBatcher builds a batcher over ds. r may be nil, in which case the order is
// left as the dataset's own and shuffling is off.
func NewBatcher(ds Dataset, batchSize int, r *rand.Rand, opts ...BatcherOption) (*Batcher, error) {
	if batchSize < 1 {
		return nil, fmt.Errorf("NewBatcher: batch size %d, want at least 1", batchSize)
	}
	if ds.Len() == 0 {
		return nil, fmt.Errorf("NewBatcher: %s is empty", ds.Name())
	}

	featureLen := 1
	for _, d := range ds.Shape() {
		featureLen *= d
	}

	b := &Batcher{
		ds:         ds,
		batchSize:  batchSize,
		shuffle:    r != nil,
		r:          r,
		featureLen: featureLen,
		batchShape: append([]int{batchSize}, ds.Shape()...),
	}
	for _, opt := range opts {
		opt(b)
	}
	if b.shuffle && b.r == nil {
		return nil, fmt.Errorf("NewBatcher: shuffling needs a source of randomness")
	}

	b.order = make([]int, ds.Len())
	for i := range b.order {
		b.order[i] = i
	}
	b.Reset()
	return b, nil
}

// Reset starts a new epoch, reshuffling if shuffling is on.
func (b *Batcher) Reset() {
	if b.shuffle {
		b.r.Shuffle(len(b.order), func(i, j int) {
			b.order[i], b.order[j] = b.order[j], b.order[i]
		})
	}
	b.pos = 0
}

// Batches is the number of batches one epoch will yield.
func (b *Batcher) Batches() int {
	full := b.ds.Len() / b.batchSize
	if !b.dropLast && b.ds.Len()%b.batchSize != 0 {
		return full + 1
	}
	return full
}

// Next returns the next batch: features shaped (batch, ...featureShape) and one
// label per row. ok is false once the epoch is exhausted.
//
// The features tensor is freshly allocated per batch and does not require a
// gradient — it is data, not a parameter.
func (b *Batcher) Next() (x *tensor.Tensor, labels []int, ok bool) {
	remaining := len(b.order) - b.pos
	if remaining == 0 {
		return nil, nil, false
	}

	size := min(b.batchSize, remaining)
	if size < b.batchSize && b.dropLast {
		return nil, nil, false
	}

	data := make([]float32, size*b.featureLen)
	labels = make([]int, size)

	for row := range size {
		features, label := b.ds.Example(b.order[b.pos+row])
		copy(data[row*b.featureLen:], features.Data())
		labels[row] = label
	}
	b.pos += size

	shape := b.batchShape
	if size != b.batchSize {
		shape = append([]int{size}, b.ds.Shape()...)
	}
	return tensor.MustNew(shape, data), labels, true
}

// All collects an entire epoch's batches. Convenient for evaluation, where the
// whole set is walked once and the order does not matter.
func (b *Batcher) All() []Batch {
	b.Reset()
	var out []Batch
	for {
		x, labels, ok := b.Next()
		if !ok {
			return out
		}
		out = append(out, Batch{X: x, Labels: labels})
	}
}

// Batch is one batch of features and labels.
type Batch struct {
	X      *tensor.Tensor
	Labels []int
}

// Size is the number of examples in the batch.
func (b Batch) Size() int { return len(b.Labels) }
