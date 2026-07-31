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

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/model"
	"github.com/jfigge/mindhippo/internal/tensor"
)

// Turning a request into a tensor.
//
// Three encodings arrive here and one thing leaves: the input the model expects.
// Everything that can go wrong with a request is decided in this file, including
// which HTTP status each failure deserves.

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
func decodeInput(r *http.Request, header *model.Header) (input *tensor.Tensor, opts outputOptions, err error) {
	contentType, _, _ := strings.Cut(r.Header.Get("Content-Type"), ";")
	contentType = strings.TrimSpace(strings.ToLower(contentType))

	switch contentType {
	case "image/png", "image/jpeg", "image/jpg":
		prepared, decodeErr := data.PrepareImageFrom(r.Body)
		if decodeErr != nil {
			return nil, outputOptions{}, wrapDecodeError(decodeErr)
		}
		return prepared, outputOptions{}, nil

	case "application/json", "":
		return decodeJSONInput(r, header)

	default:
		return nil, outputOptions{}, badInput(http.StatusUnsupportedMediaType,
			"unsupported content type %q; send application/json, image/png, or image/jpeg",
			contentType)
	}
}

func decodeJSONInput(r *http.Request, header *model.Header) (*tensor.Tensor, outputOptions, error) {
	body, err := io.ReadAll(r.Body)
	if err != nil {
		// http.MaxBytesReader reports oversize through this path.
		var tooLarge *http.MaxBytesError
		if errors.As(err, &tooLarge) {
			return nil, outputOptions{}, badInput(http.StatusRequestEntityTooLarge,
				"request body exceeds the %d byte limit", tooLarge.Limit)
		}
		return nil, outputOptions{}, badInput(http.StatusBadRequest, "reading request body: %v", err)
	}

	var req predictRequest
	if err := json.Unmarshal(body, &req); err != nil {
		return nil, outputOptions{}, badInput(http.StatusBadRequest, "malformed JSON: %v", err)
	}

	opts := outputOptions{
		preprocessed: req.IncludePreprocessed,
		activations:  req.IncludeActivations,
	}

	switch {
	case len(req.Pixels) > 0 && req.Image != "":
		return nil, outputOptions{}, badInput(http.StatusBadRequest,
			`send either "pixels" or "image", not both`)

	case len(req.Pixels) > 0:
		input, err := pixelsToTensor(req.Pixels, header)
		return input, opts, err

	case req.Image != "":
		raw, err := decodeDataURL(req.Image)
		if err != nil {
			return nil, outputOptions{}, err
		}
		prepared, err := data.PrepareImageFrom(bytes.NewReader(raw))
		if err != nil {
			return nil, outputOptions{}, wrapDecodeError(err)
		}
		return prepared, opts, nil

	default:
		return nil, outputOptions{}, badInput(http.StatusBadRequest,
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
