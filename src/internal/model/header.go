// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"time"
)

// The .mh header: what a model file says about itself, and the checks that stop
// it from lying. The reading and writing of the file live in format.go.

// Config describes an architecture's shape. It is written into the header and
// handed back to the registry on load, so a model is rebuilt exactly as it was
// constructed.
type Config struct {
	Inputs  int   `json:"inputs"`
	Outputs int   `json:"outputs"`
	Hidden  []int `json:"hidden,omitempty"`
}

// Provenance records how a model was made. Every field here has been wanted at
// three in the morning by somebody holding two model files and no memory of
// which was which.
type Provenance struct {
	Dataset      string    `json:"dataset"`
	Examples     int       `json:"examples"`
	Epochs       int       `json:"epochs"`
	BatchSize    int       `json:"batch_size"`
	Optimizer    string    `json:"optimizer"`
	LearningRate float32   `json:"learning_rate"`
	Seed         uint64    `json:"seed"`
	MindhippoVer string    `json:"mindhippo_version"`
	Commit       string    `json:"commit"`
	CreatedAt    time.Time `json:"created_at"`
	TrainSeconds float64   `json:"train_seconds"`

	TrainLoss     float64 `json:"train_loss"`
	TrainAccuracy float64 `json:"train_accuracy"`
	TestLoss      float64 `json:"test_loss"`
	TestAccuracy  float64 `json:"test_accuracy"`
}

// TensorEntry locates one parameter within the payload.
type TensorEntry struct {
	Name   string `json:"name"`
	Shape  []int  `json:"shape"`
	Offset int64  `json:"offset"` // float32 elements from the start of the payload
	Length int    `json:"length"` // element count
}

// Header is the JSON block describing a model file.
type Header struct {
	Architecture string        `json:"architecture"`
	Config       Config        `json:"config"`
	Transform    string        `json:"transform"`
	Classes      []string      `json:"classes,omitempty"`
	Provenance   Provenance    `json:"provenance"`
	Tensors      []TensorEntry `json:"tensors"`
}

// ParameterCount totals the elements across every tensor in the header.
func (h *Header) ParameterCount() int {
	n := 0
	for _, t := range h.Tensors {
		n += t.Length
	}
	return n
}

// validate checks the manifest against the bytes that actually follow it.
//
// Every one of these checks exists because its absence is exploitable: a
// negative offset reads backwards out of the slice, a huge length allocates
// unbounded, and overlapping or gapped entries mean the payload the file claims
// to hold is not the payload it has.
func (h *Header) validate(payloadBytes int64) error {
	if h.Architecture == "" {
		return fmt.Errorf("model header names no architecture")
	}
	if len(h.Tensors) == 0 {
		return fmt.Errorf("model header lists no tensors")
	}

	var want int64
	for i, t := range h.Tensors {
		if t.Length < 0 {
			return fmt.Errorf("tensor %d (%q) has a negative length %d", i, t.Name, t.Length)
		}
		if t.Offset != want {
			return fmt.Errorf("tensor %d (%q) starts at element %d, expected %d — "+
				"the manifest has a gap or an overlap", i, t.Name, t.Offset, want)
		}

		elements := 1
		for _, d := range t.Shape {
			if d < 1 {
				return fmt.Errorf("tensor %d (%q) has shape %v with a non-positive dimension",
					i, t.Name, t.Shape)
			}
			elements *= d
			if elements < 0 || int64(elements) > payloadBytes/4 {
				return fmt.Errorf("tensor %d (%q) shape %v needs more elements than the file holds",
					i, t.Name, t.Shape)
			}
		}
		if elements != t.Length {
			return fmt.Errorf("tensor %d (%q) shape %v implies %d elements but the manifest says %d",
				i, t.Name, t.Shape, elements, t.Length)
		}
		want += int64(t.Length)
	}

	if got := payloadBytes / 4; want != got {
		return fmt.Errorf("manifest describes %d float32 values but the payload holds %d",
			want, got)
	}
	if payloadBytes%4 != 0 {
		return fmt.Errorf("payload is %d bytes, not a whole number of float32 values", payloadBytes)
	}
	return nil
}
