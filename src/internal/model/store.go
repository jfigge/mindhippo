// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"path/filepath"
	"slices"
	"strings"
	"sync"

	"github.com/jfigge/mindhippo/internal/nn"
)

// The store of loaded models the inference server serves from.
//
// Distinct from the architecture registry in registry.go: that maps a *name* to
// a way of building a shape, and is fixed at compile time. This holds the actual
// trained artefacts read off disk at startup.
//
// Models here are **immutable**. Nothing mutates a module after it is loaded, no
// request writes to one, and the server never trains. That is what makes a
// forward pass safe to run from many goroutines at once with no locking beyond
// the map itself.

// Loaded is one model file's outcome. A model that failed to load still gets an
// entry, carrying its error: one broken file in a directory should not hide the
// working ones, nor take the server down at startup.
type Loaded struct {
	Name   string
	Path   string
	Module nn.Module
	Header *Header
	Err    error
}

// OK reports whether the model is usable.
func (l *Loaded) OK() bool { return l.Err == nil && l.Module != nil }

// Store holds the models a server can serve.
type Store struct {
	mu     sync.RWMutex
	models map[string]*Loaded
	names  []string
}

// NewStore returns an empty store.
func NewStore() *Store {
	return &Store{models: map[string]*Loaded{}}
}

// LoadDir reads every *.mh file in dir into a store, keyed by filename stem.
//
// It returns a store even when some — or all — of the files fail to load. The
// error return is reserved for a problem with the directory itself.
func LoadDir(dir string) (*Store, error) {
	matches, err := filepath.Glob(filepath.Join(dir, "*.mh"))
	if err != nil {
		return nil, fmt.Errorf("scanning %s: %w", dir, err)
	}
	slices.Sort(matches)

	store := NewStore()
	for _, path := range matches {
		name := strings.TrimSuffix(filepath.Base(path), ".mh")

		module, header, loadErr := LoadFile(path)
		store.Add(&Loaded{
			Name:   name,
			Path:   path,
			Module: module,
			Header: header,
			Err:    loadErr,
		})
	}
	return store, nil
}

// Add puts a model into the store, replacing any model of the same name.
//
// It **freezes** the module first: every parameter is marked as not requiring a
// gradient. A model in this store is a served artefact, and the server never
// trains, so nothing here should ever accumulate one.
//
// That is not merely tidy. With no parameter requiring a gradient, a forward
// pass records nothing on the autograd tape at all — see tensor.newFromOp — so
// inference allocates less and, crucially, needs no call to tensor.NoGrad.
// NoGrad flips a package-level flag and restores it, which is safe in a training
// loop and **not** safe from many goroutines at once: two concurrent calls
// interleave their save and restore and can leave recording disabled for good.
// Freezing at the door removes the need for it on the serving path entirely.
func (s *Store) Add(l *Loaded) {
	if l.Module != nil {
		for _, p := range l.Module.Parameters() {
			p.RequiresGrad(false)
		}
	}

	s.mu.Lock()
	defer s.mu.Unlock()

	if _, exists := s.models[l.Name]; !exists {
		s.names = append(s.names, l.Name)
		slices.Sort(s.names)
	}
	s.models[l.Name] = l
}

// Get returns a model by name.
func (s *Store) Get(name string) (*Loaded, bool) {
	s.mu.RLock()
	defer s.mu.RUnlock()

	l, ok := s.models[name]
	return l, ok
}

// List returns every model, in name order, including the ones that failed.
func (s *Store) List() []*Loaded {
	s.mu.RLock()
	defer s.mu.RUnlock()

	out := make([]*Loaded, 0, len(s.names))
	for _, name := range s.names {
		out = append(out, s.models[name])
	}
	return out
}

// Len is the number of entries, loaded or not.
func (s *Store) Len() int {
	s.mu.RLock()
	defer s.mu.RUnlock()
	return len(s.names)
}

// Usable is the number of models that actually loaded. A server with entries but
// none usable is up but not ready — see the /v1/ready handler.
func (s *Store) Usable() int {
	s.mu.RLock()
	defer s.mu.RUnlock()

	n := 0
	for _, l := range s.models {
		if l.OK() {
			n++
		}
	}
	return n
}
