// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
	"github.com/jfigge/mindhippo/internal/tensor"
)

// TestStoreFreezesModels covers the property the concurrent serving path rests
// on, and which is not obvious from reading either package alone.
//
// A served model must not accumulate gradients. With no parameter requiring one,
// a forward pass records nothing on the tape — which is what lets the server
// answer many requests at once without tensor.NoGrad, whose package-level flag
// is not safe to flip concurrently.
func TestStoreFreezesModels(t *testing.T) {
	module, err := model.Build("mlp", model.Config{Inputs: 4, Outputs: 2, Hidden: []int{3}},
		rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}

	// Freshly built, parameters are learnable.
	for i, p := range module.Parameters() {
		if !p.NeedsGrad() {
			t.Fatalf("parameter %d should require a gradient before being served", i)
		}
	}

	store := model.NewStore()
	store.Add(&model.Loaded{Name: "m", Module: module})

	for i, p := range module.Parameters() {
		if p.NeedsGrad() {
			t.Errorf("parameter %d still requires a gradient after entering the store", i)
		}
	}

	// And the consequence: a forward pass builds no graph at all.
	out := module.Forward(tensor.Zeros(1, 4))
	if out.NeedsGrad() {
		t.Error("a frozen model should record nothing on the tape")
	}
	if !out.IsLeaf() {
		t.Error("a frozen model's output should have no parents")
	}
}

func TestStoreAddIsIdempotentByName(t *testing.T) {
	store := model.NewStore()
	store.Add(&model.Loaded{Name: "m", Path: "first.mh"})
	store.Add(&model.Loaded{Name: "m", Path: "second.mh"})

	if store.Len() != 1 {
		t.Errorf("Len() = %d, want 1 — adding the same name should replace", store.Len())
	}
	got, ok := store.Get("m")
	if !ok || got.Path != "second.mh" {
		t.Errorf("got %+v, want the second entry", got)
	}
}

func TestStoreListIsSorted(t *testing.T) {
	store := model.NewStore()
	for _, name := range []string{"zebra", "alpha", "middle"} {
		store.Add(&model.Loaded{Name: name})
	}

	want := []string{"alpha", "middle", "zebra"}
	for i, l := range store.List() {
		if l.Name != want[i] {
			t.Errorf("List()[%d] = %q, want %q", i, l.Name, want[i])
		}
	}
}

func TestLoadDir(t *testing.T) {
	dir := t.TempDir()

	// One good model...
	module, err := model.Build("mlp", model.Config{Inputs: 4, Outputs: 2}, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	if err := model.SaveFile(filepath.Join(dir, "good.mh"), module, model.Header{
		Architecture: "mlp",
		Config:       model.Config{Inputs: 4, Outputs: 2},
	}); err != nil {
		t.Fatalf("SaveFile: %v", err)
	}
	// ...and one that is not a model at all.
	if err := os.WriteFile(filepath.Join(dir, "bad.mh"), []byte("nope"), 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}

	store, err := model.LoadDir(dir)
	if err != nil {
		t.Fatalf("LoadDir: %v", err)
	}
	if store.Len() != 2 {
		t.Errorf("Len() = %d, want 2", store.Len())
	}
	if store.Usable() != 1 {
		t.Errorf("Usable() = %d, want 1", store.Usable())
	}

	good, ok := store.Get("good")
	if !ok || !good.OK() {
		t.Error("the good model should have loaded")
	}
	bad, ok := store.Get("bad")
	if !ok {
		t.Fatal("the broken model should still have an entry")
	}
	if bad.OK() || bad.Err == nil {
		t.Error("the broken model should carry its error")
	}

	// An empty directory is fine; a missing one is too, since Glob matches
	// nothing rather than failing.
	empty, err := model.LoadDir(t.TempDir())
	if err != nil {
		t.Fatalf("LoadDir on an empty directory: %v", err)
	}
	if empty.Len() != 0 || empty.Usable() != 0 {
		t.Error("an empty directory should give an empty store")
	}
}
