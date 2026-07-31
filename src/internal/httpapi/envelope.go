// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"encoding/json"
	"fmt"
	"log/slog"
	"net/http"
)

// The JSON envelope.
//
// Every response has one of two shapes, matching the sibling project keephippo
// so the two hippos read alike:
//
//	{"data": {...}, "warnings": []}
//	{"errors": ["model not found: digits"]}
//
// A consistent envelope is worth more than it looks. A client can tell success
// from failure without a table of endpoint-specific shapes, and "errors" being a
// list rather than a string means a request with three problems can report all
// three instead of the first one.

// dataResponse wraps a successful result.
type dataResponse struct {
	Data     any      `json:"data"`
	Warnings []string `json:"warnings,omitempty"`
}

// errorResponse wraps a failure.
type errorResponse struct {
	Errors []string `json:"errors"`
}

// respondData writes a success envelope.
func respondData(w http.ResponseWriter, status int, data any, warnings ...string) {
	writeJSON(w, status, dataResponse{Data: data, Warnings: warnings})
}

// respondErrors writes a failure envelope.
func respondErrors(w http.ResponseWriter, status int, messages ...string) {
	writeJSON(w, status, errorResponse{Errors: messages})
}

// respondError writes a failure envelope from an error value.
func respondError(w http.ResponseWriter, status int, err error) {
	respondErrors(w, status, err.Error())
}

// writeJSON serialises v and writes it.
//
// The body is encoded **before** the status line goes out, so an encoding
// failure can still be reported as a 500. Writing the header first and then
// failing to encode leaves a 200 with a truncated body, which is the worst
// possible outcome for a client.
func writeJSON(w http.ResponseWriter, status int, v any) {
	body, err := json.Marshal(v)
	if err != nil {
		slog.Error("encoding response", "error", err)
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(http.StatusInternalServerError)
		_, _ = fmt.Fprint(w, `{"errors":["internal error encoding the response"]}`)
		return
	}

	w.Header().Set("Content-Type", "application/json")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.WriteHeader(status)
	_, _ = w.Write(append(body, '\n'))
}
