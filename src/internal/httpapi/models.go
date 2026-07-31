// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"net/http"

	"github.com/jfigge/mindhippo/internal/model"
)

// Health, readiness, and model discovery.

// healthBody is the /v1/health payload.
type healthBody struct {
	Status string `json:"status"`
}

// readyBody is the /v1/ready payload.
type readyBody struct {
	Status string `json:"status"`
	Models int    `json:"models"`
	Usable int    `json:"usable"`
}

// handleHealth reports that the process is up. It says nothing about whether the
// server can do anything useful — that is what ready is for, and conflating the
// two is how a load balancer ends up routing traffic to a server with no models.
func (s *Server) handleHealth(w http.ResponseWriter, _ *http.Request) {
	respondData(w, http.StatusOK, healthBody{Status: "ok"})
}

// handleReady reports whether the server can actually serve a prediction.
// Up with zero usable models is not ready.
func (s *Server) handleReady(w http.ResponseWriter, _ *http.Request) {
	usable := s.store.Usable()

	body := readyBody{Status: "ready", Models: s.store.Len(), Usable: usable}
	if usable == 0 {
		body.Status = "no usable models"
		respondData(w, http.StatusServiceUnavailable, body,
			"no models loaded; train one with `mindhippo train`")
		return
	}
	respondData(w, http.StatusOK, body)
}

// modelSummary describes one model over the wire.
type modelSummary struct {
	Name         string   `json:"name"`
	Architecture string   `json:"architecture,omitempty"`
	Parameters   int      `json:"parameters,omitempty"`
	InputShape   []int    `json:"input_shape,omitempty"`
	Classes      []string `json:"classes,omitempty"`
	Transform    string   `json:"transform,omitempty"`
	Status       string   `json:"status"`
	Error        string   `json:"error,omitempty"`

	Provenance *provenanceSummary `json:"provenance,omitempty"`
}

// provenanceSummary is the part of a model's history worth putting on the wire.
type provenanceSummary struct {
	Dataset      string  `json:"dataset"`
	Examples     int     `json:"examples"`
	Epochs       int     `json:"epochs"`
	Optimizer    string  `json:"optimizer"`
	Seed         uint64  `json:"seed"`
	TestAccuracy float64 `json:"test_accuracy"`
	TrainSeconds float64 `json:"train_seconds"`
	CreatedAt    string  `json:"created_at"`
}

func summarise(l *model.Loaded) modelSummary {
	if !l.OK() {
		return modelSummary{Name: l.Name, Status: "error", Error: l.Err.Error()}
	}

	p := l.Header.Provenance
	return modelSummary{
		Name:         l.Name,
		Architecture: l.Header.Architecture,
		Parameters:   l.Header.ParameterCount(),
		InputShape:   []int{l.Header.Config.Inputs},
		Classes:      l.Header.Classes,
		Transform:    l.Header.Transform,
		Status:       "ready",
		Provenance: &provenanceSummary{
			Dataset:      p.Dataset,
			Examples:     p.Examples,
			Epochs:       p.Epochs,
			Optimizer:    p.Optimizer,
			Seed:         p.Seed,
			TestAccuracy: p.TestAccuracy,
			TrainSeconds: p.TrainSeconds,
			CreatedAt:    p.CreatedAt.Format("2006-01-02T15:04:05Z"),
		},
	}
}

// modelsBody is the /v1/models payload.
type modelsBody struct {
	Models []modelSummary `json:"models"`
}

func (s *Server) handleListModels(w http.ResponseWriter, _ *http.Request) {
	loaded := s.store.List()

	summaries := make([]modelSummary, 0, len(loaded))
	for _, l := range loaded {
		summaries = append(summaries, summarise(l))
	}
	respondData(w, http.StatusOK, modelsBody{Models: summaries})
}

func (s *Server) handleGetModel(w http.ResponseWriter, r *http.Request) {
	name := r.PathValue("name")

	l, ok := s.store.Get(name)
	if !ok {
		respondErrors(w, http.StatusNotFound, "model not found: "+name)
		return
	}
	respondData(w, http.StatusOK, summarise(l))
}
