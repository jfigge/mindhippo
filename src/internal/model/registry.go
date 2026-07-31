// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"fmt"
	"math/rand/v2"
	"slices"
	"sync"

	"github.com/jfigge/mindhippo/internal/nn"
)

// The architecture registry.
//
// Architectures are registered by name at init and built by name on demand. That
// indirection is what makes `mindhippo train mlp` work — and, more importantly,
// it is what makes loading a model file safe. The file names an architecture;
// the registry builds it. **No structure is ever constructed from file
// contents**, so a hostile .mh cannot describe a model into existence, only
// select one that this binary already contains.

// Builder constructs an architecture from its configuration, drawing initial
// weights from r.
type Builder func(cfg Config, r *rand.Rand) (nn.Module, error)

// Architecture is a registered model shape.
type Architecture struct {
	Name        string
	Description string
	Build       Builder
	// Defaults is the configuration used when the user gives none.
	Defaults Config
}

var (
	registryMu sync.RWMutex
	registry   = map[string]Architecture{}
)

// Register adds an architecture. Call it from an init function; registering the
// same name twice is a programming error and panics.
func Register(a Architecture) {
	registryMu.Lock()
	defer registryMu.Unlock()

	if a.Name == "" {
		panic("model.Register: architecture has no name")
	}
	if a.Build == nil {
		panic("model.Register: architecture " + a.Name + " has no builder")
	}
	if _, exists := registry[a.Name]; exists {
		panic("model.Register: architecture " + a.Name + " is already registered")
	}
	registry[a.Name] = a
}

// Build constructs a registered architecture.
func Build(name string, cfg Config, r *rand.Rand) (nn.Module, error) {
	registryMu.RLock()
	a, ok := registry[name]
	registryMu.RUnlock()

	if !ok {
		return nil, fmt.Errorf("unknown architecture %q; this build knows %v", name, Architectures())
	}
	return a.Build(cfg, r)
}

// Lookup returns a registered architecture by name.
func Lookup(name string) (Architecture, bool) {
	registryMu.RLock()
	defer registryMu.RUnlock()

	a, ok := registry[name]
	return a, ok
}

// Architectures lists every registered name, sorted.
func Architectures() []string {
	registryMu.RLock()
	defer registryMu.RUnlock()

	names := make([]string, 0, len(registry))
	for name := range registry {
		names = append(names, name)
	}
	slices.Sort(names)
	return names
}
