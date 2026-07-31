// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"fmt"
	"net/http"
	"time"

	"github.com/jfigge/mindhippo/internal/model"
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/tensor"
)

// Prediction.
//
// Three input encodings, negotiated by Content-Type, all landing on the same
// tensor:
//
//	application/json  {"pixels": [784 floats in 0..1]}   the raw form
//	application/json  {"image": "data:image/png;base64,…"} what a canvas sends
//	image/png | image/jpeg                                 a raw body, for curl
//
// The image paths go through data.PrepareImage — the **same function** the
// training pipeline and the CLI use. That is not tidiness; a second
// preprocessing implementation would drift from the first, and the model would
// pass every test while producing nonsense for the browser.

// predictRequest is the JSON body.
type predictRequest struct {
	Pixels []float32 `json:"pixels"`
	Image  string    `json:"image"`

	// IncludePreprocessed asks for the 28x28 the model actually saw. The console
	// displays it, and it turns "why did it say 3?" from a mystery into
	// something you can look at.
	IncludePreprocessed bool `json:"include_preprocessed"`

	// IncludeActivations asks for the first hidden layer's outputs, so the
	// console can render what the network is doing between input and answer.
	IncludeActivations bool `json:"include_activations"`
}

// predictResponse is the result.
//
// It returns the whole distribution, not just the winner. A prediction API that
// reports only the argmax cannot be debugged — "it said 8" tells you nothing
// about whether it was certain or picked 8 over 3 by a hair.
type predictResponse struct {
	Model        string    `json:"model"`
	Class        int       `json:"class"`
	Label        string    `json:"label"`
	Confidence   float64   `json:"confidence"`
	Classes      []string  `json:"classes"`
	Probability  []float64 `json:"probabilities"`
	InferenceUS  int64     `json:"inference_micros"`
	Preprocessed []float32 `json:"preprocessed,omitempty"`
	Activations  []float32 `json:"activations,omitempty"`
}

func (s *Server) handlePredict(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")

	loaded, ok := s.store.Get(name)
	if !ok {
		respondErrors(w, http.StatusNotFound, "model not found: "+name)
		return
	}
	if !loaded.OK() {
		respondErrors(w, http.StatusServiceUnavailable,
			fmt.Sprintf("model %q failed to load: %v", name, loaded.Err))
		return
	}

	input, opts, err := decodeInput(r, loaded.Header)
	if err != nil {
		respondError(w, statusForInputError(err), err)
		return
	}

	respondData(w, http.StatusOK, runPrediction(loaded, input, opts))
}

// runPrediction does the forward pass and assembles the response.
//
// This is safe from any number of goroutines at once, for two reasons. The model
// is read-only and every tensor operation allocates its own output rather than
// writing into its inputs; and the model was frozen when it entered the store,
// so no parameter requires a gradient and the forward pass records nothing.
//
// Note the deliberate absence of tensor.NoGrad. It would be redundant here — a
// frozen model builds no tape either way — and it would be **wrong**: NoGrad
// flips a package-level flag and restores it, so concurrent calls interleave and
// can leave recording disabled permanently. See model.Store.Add.
func runPrediction(loaded *model.Loaded, input *tensor.Tensor, opts outputOptions) predictResponse {
	var logits *tensor.Tensor
	var activations []float32

	start := time.Now()
	if seq, ok := loaded.Module.(*nn.Sequential); ok && opts.activations {
		trace := seq.ForwardTrace(input)
		logits = trace[len(trace)-1]
		activations = firstHiddenActivations(trace)
	} else {
		logits = loaded.Module.Forward(input)
	}
	elapsed := time.Since(start)

	// The model emits raw scores; the training loss fused its own softmax in.
	// This is where they become probabilities a human can read.
	probs := nn.NewSoftmax(1).Forward(logits)

	values := make([]float64, probs.Len())
	best := 0
	for i, v := range probs.Data() {
		values[i] = float64(v)
		if v > probs.Data()[best] {
			best = i
		}
	}

	resp := predictResponse{
		Model:       loaded.Name,
		Class:       best,
		Label:       labelFor(loaded.Header, best),
		Confidence:  values[best],
		Classes:     loaded.Header.Classes,
		Probability: values,
		InferenceUS: elapsed.Microseconds(),
	}
	if opts.preprocessed {
		resp.Preprocessed = append([]float32(nil), input.Data()...)
	}
	resp.Activations = activations
	return resp
}

// outputOptions selects the extra detail a caller asked for.
type outputOptions struct {
	preprocessed bool
	activations  bool
}

// firstHiddenActivations picks the output of the first non-final layer — for an
// MLP that is the first ReLU, the layer whose 128 units are what "hidden layer"
// actually refers to.
func firstHiddenActivations(trace []*tensor.Tensor) []float32 {
	if len(trace) < 2 {
		return nil
	}
	return append([]float32(nil), trace[len(trace)-2].Data()...)
}

func labelFor(header *model.Header, class int) string {
	if class >= 0 && class < len(header.Classes) {
		return header.Classes[class]
	}
	return fmt.Sprint(class)
}
