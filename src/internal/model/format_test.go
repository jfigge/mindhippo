// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package model_test

import (
	"bytes"
	"encoding/binary"
	"encoding/json"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/tensor"
)

func seeded() *rand.Rand { return rand.New(rand.NewPCG(42, 7)) }

// tinyConfig is a small MLP, so tests are fast and their files are readable.
var tinyConfig = model.Config{Inputs: 8, Outputs: 3, Hidden: []int{5}}

func buildTiny(t *testing.T) nn.Module {
	t.Helper()

	m, err := model.Build("mlp", tinyConfig, seeded())
	if err != nil {
		t.Fatalf("Build: %v", err)
	}
	return m
}

func tinyHeader() model.Header {
	return model.Header{
		Architecture: "mlp",
		Config:       tinyConfig,
		Transform:    "scale255",
		Classes:      []string{"a", "b", "c"},
		Provenance: model.Provenance{
			Dataset:      "fixture",
			Examples:     100,
			Epochs:       2,
			BatchSize:    8,
			Optimizer:    "adam",
			LearningRate: 0.001,
			Seed:         42,
			CreatedAt:    time.Unix(1700000000, 0).UTC(),
			TestAccuracy: 0.9,
		},
	}
}

func TestSaveLoadRoundTripsExactly(t *testing.T) {
	original := buildTiny(t)

	var buf bytes.Buffer
	if err := model.Save(&buf, original, tinyHeader()); err != nil {
		t.Fatalf("Save: %v", err)
	}

	loaded, header, err := model.Load(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	before, after := original.Parameters(), loaded.Parameters()
	if len(before) != len(after) {
		t.Fatalf("%d parameters saved, %d loaded", len(before), len(after))
	}
	for i := range before {
		// Bit-identical, not approximately equal. float32 written and read as
		// its own bit pattern loses nothing, and anything less would mean a
		// model behaves differently after a save.
		if !slices.Equal(before[i].Data(), after[i].Data()) {
			t.Errorf("parameter %d changed across the round trip", i)
		}
		if !slices.Equal(before[i].Shape(), after[i].Shape()) {
			t.Errorf("parameter %d shape changed", i)
		}
	}

	if header.Architecture != "mlp" || header.Transform != "scale255" {
		t.Errorf("header lost fields: %+v", header)
	}
	if header.Provenance.Seed != 42 || header.Provenance.TestAccuracy != 0.9 {
		t.Errorf("provenance lost fields: %+v", header.Provenance)
	}
}

func TestLoadedModelPredictsIdentically(t *testing.T) {
	original := buildTiny(t)

	var buf bytes.Buffer
	if err := model.Save(&buf, original, tinyHeader()); err != nil {
		t.Fatalf("Save: %v", err)
	}
	loaded, _, err := model.Load(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatalf("Load: %v", err)
	}

	x := tensor.Rand(seeded(), 4, tinyConfig.Inputs)
	var want, got *tensor.Tensor
	tensor.NoGrad(func() {
		want = original.Forward(x)
		got = loaded.Forward(x)
	})

	if !slices.Equal(want.Data(), got.Data()) {
		t.Errorf("a loaded model produced different outputs:\n want %v\n got  %v",
			want.Data(), got.Data())
	}
}

func TestSaveFileAndLoadFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.mh")

	original := buildTiny(t)
	if err := model.SaveFile(path, original, tinyHeader()); err != nil {
		t.Fatalf("SaveFile: %v", err)
	}

	loaded, header, err := model.LoadFile(path)
	if err != nil {
		t.Fatalf("LoadFile: %v", err)
	}
	if header.Architecture != "mlp" {
		t.Errorf("architecture = %q", header.Architecture)
	}
	if nn.ParameterCount(loaded) != nn.ParameterCount(original) {
		t.Error("parameter count changed")
	}

	if _, _, err := model.LoadFile(filepath.Join(t.TempDir(), "absent.mh")); err == nil {
		t.Error("a missing file should be an error")
	}
}

func TestReadHeaderDoesNotNeedTheWeights(t *testing.T) {
	// The header must be parseable from the prefix alone — that is what makes
	// `model inspect` instant on a large file. Truncating the payload entirely
	// still leaves a readable header, so ReadHeader is given the full size but
	// only the header bytes are consumed.
	var buf bytes.Buffer
	if err := model.Save(&buf, buildTiny(t), tinyHeader()); err != nil {
		t.Fatalf("Save: %v", err)
	}

	full := buf.Bytes()
	header, err := model.ReadHeader(bytes.NewReader(full), int64(len(full)))
	if err != nil {
		t.Fatalf("ReadHeader: %v", err)
	}
	if header.ParameterCount() != 8*5+5+5*3+3 {
		t.Errorf("ParameterCount() = %d", header.ParameterCount())
	}

	if _, err := model.ReadHeaderFile(filepath.Join(t.TempDir(), "absent")); err == nil {
		t.Error("a missing file should be an error")
	}
}

// corrupt returns a valid model file with one mutation applied.
func corrupt(t *testing.T, mutate func(header *model.Header)) []byte {
	t.Helper()

	var buf bytes.Buffer
	if err := model.Save(&buf, buildTiny(t), tinyHeader()); err != nil {
		t.Fatalf("Save: %v", err)
	}
	raw := buf.Bytes()

	headerLen := binary.LittleEndian.Uint32(raw[8:12])
	var header model.Header
	if err := json.Unmarshal(raw[12:12+headerLen], &header); err != nil {
		t.Fatalf("unmarshal header: %v", err)
	}
	mutate(&header)

	encoded, err := json.Marshal(&header)
	if err != nil {
		t.Fatalf("marshal header: %v", err)
	}

	out := make([]byte, 0, 12+len(encoded)+len(raw)-12-int(headerLen))
	out = append(out, raw[0:8]...)
	out = binary.LittleEndian.AppendUint32(out, uint32(len(encoded)))
	out = append(out, encoded...)
	return append(out, raw[12+headerLen:]...)
}

func TestLoadRejectsMalformedFiles(t *testing.T) {
	valid := func() []byte {
		var buf bytes.Buffer
		if err := model.Save(&buf, buildTiny(t), tinyHeader()); err != nil {
			t.Fatalf("Save: %v", err)
		}
		return buf.Bytes()
	}

	for _, tc := range []struct {
		name  string
		raw   []byte
		wants string
	}{
		{"empty", nil, "too short"},
		{"prefix only", valid()[:8], "too short"},
		{"bad magic", append([]byte("XXXX"), valid()[4:]...), "magic"},
		{
			"wrong version",
			func() []byte {
				raw := slices.Clone(valid())
				binary.LittleEndian.PutUint32(raw[4:8], 99)
				return raw
			}(),
			"version",
		},
		{
			"header length beyond the file",
			func() []byte {
				raw := slices.Clone(valid())
				binary.LittleEndian.PutUint32(raw[8:12], 1<<19)
				return raw
			}(),
			"holds only",
		},
		{
			"header length over the limit",
			func() []byte {
				raw := slices.Clone(valid())
				binary.LittleEndian.PutUint32(raw[8:12], 1<<21)
				return raw
			}(),
			"limit",
		},
		{
			"zero header length",
			func() []byte {
				raw := slices.Clone(valid())
				binary.LittleEndian.PutUint32(raw[8:12], 0)
				return raw
			}(),
			"empty",
		},
		{
			"header is not JSON",
			func() []byte {
				raw := slices.Clone(valid())
				headerLen := binary.LittleEndian.Uint32(raw[8:12])
				for i := range headerLen {
					raw[12+i] = '{'
				}
				return raw
			}(),
			"parsing",
		},
		{
			"no architecture named",
			corrupt(t, func(h *model.Header) { h.Architecture = "" }),
			"architecture",
		},
		{
			"no tensors listed",
			corrupt(t, func(h *model.Header) { h.Tensors = nil }),
			"no tensors",
		},
		{
			"negative tensor length",
			corrupt(t, func(h *model.Header) { h.Tensors[0].Length = -1 }),
			"negative",
		},
		{
			"offsets with a gap",
			corrupt(t, func(h *model.Header) { h.Tensors[1].Offset += 7 }),
			"gap or an overlap",
		},
		{
			"shape disagrees with length",
			corrupt(t, func(h *model.Header) { h.Tensors[0].Shape = []int{2, 2} }),
			"implies",
		},
		{
			"non-positive dimension",
			corrupt(t, func(h *model.Header) { h.Tensors[0].Shape = []int{0, 40} }),
			"non-positive",
		},
		{
			"absurd shape",
			corrupt(t, func(h *model.Header) { h.Tensors[0].Shape = []int{1 << 20, 1 << 20} }),
			"more elements than the file holds",
		},
		{
			"manifest longer than the payload",
			corrupt(t, func(h *model.Header) { h.Tensors[0].Length *= 2 }),
			"",
		},
		{
			"unknown architecture",
			corrupt(t, func(h *model.Header) { h.Architecture = "transformer-9000" }),
			"unknown architecture",
		},
		{
			"architecture the file does not match",
			corrupt(t, func(h *model.Header) { h.Config.Inputs = 999 }),
			"",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			// Must be an error, must not panic, must not hang.
			_, _, err := model.Load(bytes.NewReader(tc.raw), int64(len(tc.raw)))
			if err == nil {
				t.Fatal("expected an error")
			}
			if tc.wants != "" && !strings.Contains(err.Error(), tc.wants) {
				t.Errorf("error %q should mention %q", err, tc.wants)
			}
		})
	}
}

func TestLoadRejectsTruncatedPayload(t *testing.T) {
	var buf bytes.Buffer
	if err := model.Save(&buf, buildTiny(t), tinyHeader()); err != nil {
		t.Fatalf("Save: %v", err)
	}

	raw := buf.Bytes()
	truncated := raw[:len(raw)-8]

	if _, _, err := model.Load(bytes.NewReader(truncated), int64(len(truncated))); err == nil {
		t.Error("a truncated payload should be an error")
	}
}

func TestSaveRejectsAnOversizedHeader(t *testing.T) {
	header := tinyHeader()
	header.Classes = make([]string, 200000)
	for i := range header.Classes {
		header.Classes[i] = "class-with-a-long-name"
	}

	if err := model.Save(&bytes.Buffer{}, buildTiny(t), header); err == nil {
		t.Error("a header over the limit should be rejected")
	}
}

func TestParameterNamesAreStructural(t *testing.T) {
	var buf bytes.Buffer
	if err := model.Save(&buf, buildTiny(t), tinyHeader()); err != nil {
		t.Fatalf("Save: %v", err)
	}

	header, err := model.ReadHeader(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatalf("ReadHeader: %v", err)
	}

	want := []string{"layer0.weight", "layer0.bias", "layer2.weight", "layer2.bias"}
	got := make([]string, len(header.Tensors))
	for i, tensorEntry := range header.Tensors {
		got[i] = tensorEntry.Name
	}
	if !slices.Equal(got, want) {
		t.Errorf("tensor names %v, want %v", got, want)
	}
}

// FuzzLoad is the guard on the only place in mindhippo that parses untrusted
// bytes. It does not check that anything loads — most inputs will not — only
// that nothing **panics**, hangs, or allocates unboundedly on the way to
// rejecting them.
func FuzzLoad(f *testing.F) {
	var buf bytes.Buffer
	if err := model.Save(&buf, buildTiny(&testing.T{}), tinyHeader()); err == nil {
		f.Add(buf.Bytes())
	}
	f.Add([]byte("MNDH"))
	f.Add([]byte("MNDH\x01\x00\x00\x00\x02\x00\x00\x00{}"))
	f.Add([]byte{})

	f.Fuzz(func(t *testing.T, raw []byte) {
		// The contract: an error, or a model. Never a panic.
		m, header, err := model.Load(bytes.NewReader(raw), int64(len(raw)))
		if err != nil {
			return
		}
		if m == nil || header == nil {
			t.Fatal("Load returned no error but no model")
		}
		// Anything that does load must be self-consistent.
		if len(m.Parameters()) != len(header.Tensors) {
			t.Fatalf("loaded %d parameters for %d manifest entries",
				len(m.Parameters()), len(header.Tensors))
		}
	})
}

func TestReadHeaderFileReadsFromDisk(t *testing.T) {
	path := filepath.Join(t.TempDir(), "tiny.mh")
	if err := model.SaveFile(path, buildTiny(t), tinyHeader()); err != nil {
		t.Fatalf("SaveFile: %v", err)
	}

	header, err := model.ReadHeaderFile(path)
	if err != nil {
		t.Fatalf("ReadHeaderFile: %v", err)
	}
	if header.Architecture != "mlp" || header.Provenance.Seed != 42 {
		t.Errorf("header = %+v", header)
	}

	// A malformed file's error must name the path.
	bad := filepath.Join(t.TempDir(), "bad.mh")
	if err := os.WriteFile(bad, []byte("nope"), 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}
	_, err = model.ReadHeaderFile(bad)
	if err == nil {
		t.Fatal("a malformed file should be an error")
	}
	if !strings.Contains(err.Error(), "bad.mh") {
		t.Errorf("error %q should name the file", err)
	}
}

func TestLoadRejectsAShapeOfTheRightSizeButWrongRank(t *testing.T) {
	// 8x5 and 40 hold the same number of values, so the length check passes and
	// only the shape comparison catches it. That is the check that stops a
	// weight matrix being loaded as a bias vector.
	raw := corrupt(t, func(h *model.Header) {
		h.Tensors[0].Shape = []int{h.Tensors[0].Length}
	})

	_, _, err := model.Load(bytes.NewReader(raw), int64(len(raw)))
	if err == nil {
		t.Fatal("a shape of the wrong rank should be rejected")
	}
	if !strings.Contains(err.Error(), "shape") {
		t.Errorf("error %q should mention the shape", err)
	}
}

func TestParameterNamesFallBackToPositions(t *testing.T) {
	// A module that is not a Sequential has no layer structure to name from, so
	// the manifest falls back to positional names.
	bare := &bareModule{params: []*tensor.Tensor{
		tensor.Zeros(2, 2),
		tensor.Zeros(3),
	}}

	var buf bytes.Buffer
	if err := model.Save(&buf, bare, tinyHeader()); err != nil {
		t.Fatalf("Save: %v", err)
	}

	header, err := model.ReadHeader(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatalf("ReadHeader: %v", err)
	}

	want := []string{"param0", "param1"}
	got := make([]string, len(header.Tensors))
	for i, entry := range header.Tensors {
		got[i] = entry.Name
	}
	if !slices.Equal(got, want) {
		t.Errorf("names %v, want %v", got, want)
	}
}

// bareModule is a Module with parameters but no layer structure.
type bareModule struct{ params []*tensor.Tensor }

func (b *bareModule) Forward(x *tensor.Tensor) *tensor.Tensor { return x }
func (b *bareModule) Parameters() []*tensor.Tensor            { return b.params }
func (b *bareModule) Name() string                            { return "bare" }

func TestWriteToAFailingWriter(t *testing.T) {
	// Save must report a write error rather than losing it.
	err := model.Save(failingWriter{}, buildTiny(t), tinyHeader())
	if err == nil {
		t.Error("a failing writer should produce an error")
	}

	if err := model.SaveFile(filepath.Join(t.TempDir(), "no", "such", "dir", "m.mh"),
		buildTiny(t), tinyHeader()); err == nil {
		t.Error("an unwritable path should produce an error")
	}
}

type failingWriter struct{}

func (failingWriter) Write([]byte) (int, error) { return 0, os.ErrPermission }
