// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"strings"
	"time"

	"github.com/jfigge/mindhippo/internal/data"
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

	// IncludePreprocessed asks for the 28x28 the model actually saw. Feature
	// 60's console displays it, and it turns "why did it say 3?" from a mystery
	// into something you can look at.
	IncludePreprocessed bool `json:"include_preprocessed"`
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

	input, includePreprocessed, err := decodeInput(r, loaded.Header)
	if err != nil {
		respondError(w, statusForInputError(err), err)
		return
	}

	respondData(w, http.StatusOK, runPrediction(loaded, input, includePreprocessed))
}

// inputError carries the status a decoding failure should produce.
type inputError struct {
	status int
	err    error
}

func (e *inputError) Error() string { return e.err.Error() }
func (e *inputError) Unwrap() error { return e.err }

func badInput(status int, format string, args ...any) error {
	return &inputError{status: status, err: fmt.Errorf(format, args...)}
}

func statusForInputError(err error) int {
	var ie *inputError
	if errors.As(err, &ie) {
		return ie.status
	}
	return http.StatusBadRequest
}

// decodeInput turns a request into the tensor the model expects.
func decodeInput(r *http.Request, header *model.Header) (input *tensor.Tensor, includePreprocessed bool, err error) {
	contentType, _, _ := strings.Cut(r.Header.Get("Content-Type"), ";")
	contentType = strings.TrimSpace(strings.ToLower(contentType))

	switch contentType {
	case "image/png", "image/jpeg", "image/jpg":
		prepared, decodeErr := data.PrepareImageFrom(r.Body)
		if decodeErr != nil {
			return nil, false, wrapDecodeError(decodeErr)
		}
		return prepared, false, nil

	case "application/json", "":
		return decodeJSONInput(r, header)

	default:
		return nil, false, badInput(http.StatusUnsupportedMediaType,
			"unsupported content type %q; send application/json, image/png, or image/jpeg",
			contentType)
	}
}

func decodeJSONInput(r *http.Request, header *model.Header) (*tensor.Tensor, bool, error) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		// http.MaxBytesReader reports oversize through this path.
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			return nil, false, badInput(http.StatusRequestEntityTooLarge,
				"request body exceeds the %d byte limit", tooLarge.Limit)
		}
		return nil, false, badInput(http.StatusBadRequest, "reading request body: %v", err)
	}

	var req predictRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, false, badInput(http.StatusBadRequest, "malformed JSON: %v", err)
	}

	switch {
	case len(req.Pixels) > 0 && req.Image != "":
		return nil, false, badInput(http.StatusBadRequest,
			`send either "pixels" or "image", not both`)

	case len(req.Pixels) > 0:
		input, err := pixelsToTensor(req.Pixels, header)
		return input, req.IncludePreprocessed, err

	case req.Image != "":
		raw, err := decodeDataURL(req.Image)
		if err != nil {
			return nil, false, err
		}
		prepared, err := data.PrepareImageFrom(bytes.NewReader(raw))
		if err != nil {
			return nil, false, wrapDecodeError(err)
		}
		return prepared, req.IncludePreprocessed, nil

	default:
		return nil, false, badInput(http.StatusBadRequest,
			`request must contain "pixels" or "image"`)
	}
}

// pixelsToTensor validates a raw pixel array against what the model expects.
func pixelsToTensor(pixels []float32, header *model.Header) (*tensor.Tensor, error) {
	want := header.Config.Inputs
	if len(pixels) != want {
		return nil, badInput(http.StatusUnprocessableEntity,
			"model expects %d values, got %d", want, len(pixels))
	}
	for i, v := range pixels {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return nil, badInput(http.StatusUnprocessableEntity,
				"value %d is not a finite number", i)
		}
		if v < 0 || v > 1 {
			return nil, badInput(http.StatusUnprocessableEntity,
				"value %d is %v, outside the [0, 1] range the model was trained on", i, v)
		}
	}
	return tensor.New([]int{1, want}, pixels)
}

// decodeDataURL accepts a bare base64 string or a full data: URL.
func decodeDataURL(s string) ([]byte, error) {
	payload := s
	if strings.HasPrefix(s, "data:") {
		_, after, found := strings.Cut(s, ",")
		if !found {
			return nil, badInput(http.StatusBadRequest, "malformed data URL: no comma")
		}
		payload = after
	}

	raw, err := base64.StdEncoding.DecodeString(strings.TrimSpace(payload))
	if err != nil {
		return nil, badInput(http.StatusBadRequest, "image is not valid base64: %v", err)
	}
	return raw, nil
}

func wrapDecodeError(err error) error {
	// A blank canvas is a user mistake, not a malformed request.
	if strings.Contains(err.Error(), "blank") {
		return badInput(http.StatusUnprocessableEntity, "%v", err)
	}
	return badInput(http.StatusBadRequest, "%v", err)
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
func runPrediction(loaded *model.Loaded, input *tensor.Tensor, includePreprocessed bool) predictResponse {
	start := time.Now()
	logits := loaded.Module.Forward(input)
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
	if includePreprocessed {
		resp.Preprocessed = append([]float32(nil), input.Data()...)
	}
	return resp
}

func labelFor(header *model.Header, class int) string {
	if class >= 0 && class < len(header.Classes) {
		return header.Classes[class]
	}
	return fmt.Sprint(class)
}
