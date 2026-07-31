// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package model

import (
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"

	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/tensor"
)

// The .mh model file format.
//
//	offset 0   magic "MNDH"                    4 bytes
//	offset 4   format version, uint32 LE       4 bytes
//	offset 8   header length, uint32 LE        4 bytes
//	offset 12  JSON header                     headerLen bytes
//	then       raw little-endian float32 payload
//
// # Why not gob, and why not JSON
//
// encoding/gob is Go-specific and couples the file to the exact shape of the Go
// types that wrote it, so a refactor silently invalidates every saved model.
// JSON is hopeless for a few hundred thousand float32s — twenty times the size
// and lossy on the round trip unless every value is printed to full precision.
//
// A self-describing binary format costs about two hundred lines and buys three
// things worth having: the header can be read without touching the weights (so
// `model inspect` is instant on a large file), the payload round-trips exactly,
// and the file records how it was made.
//
// # Security
//
// A .mh file is **data**. The architecture is looked up by name from a fixed
// compile-time registry and never constructed from file contents, so loading a
// model cannot execute anything. Every offset, length and shape in the header is
// validated against the real file size before a single byte is allocated. This
// is the only place in mindhippo that parses untrusted input, and it is
// fuzz-tested.

// Magic and version.
const (
	magic         = "MNDH"
	FormatVersion = 1

	headerOffset = 12
	// maxHeaderBytes bounds the JSON header. Real headers are a few kilobytes;
	// this is generous, and it stops a four-byte length field from asking for
	// four gigabytes.
	maxHeaderBytes = 1 << 20
)

// Save writes a model and its header.
//
// The tensor manifest is built from the module's own Parameters() in order, and
// that order is a tested guarantee of package nn — a model saved by one build
// loads into another built the same way.
func Save(w io.Writer, m nn.Module, header Header) error {
	params := m.Parameters()
	names := parameterNames(m)

	header.Tensors = make([]TensorEntry, len(params))
	offset := int64(0)
	for i, p := range params {
		header.Tensors[i] = TensorEntry{
			Name:   names[i],
			Shape:  p.Shape(),
			Offset: offset,
			Length: p.Len(),
		}
		offset += int64(p.Len())
	}

	encoded, err := json.Marshal(&header)
	if err != nil {
		return fmt.Errorf("encoding header: %w", err)
	}
	if len(encoded) > maxHeaderBytes {
		return fmt.Errorf("header is %d bytes, over the %d limit", len(encoded), maxHeaderBytes)
	}

	if _, err := io.WriteString(w, magic); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(FormatVersion)); err != nil {
		return err
	}
	if err := binary.Write(w, binary.LittleEndian, uint32(len(encoded))); err != nil {
		return err
	}
	if _, err := w.Write(encoded); err != nil {
		return err
	}

	// Payload: every parameter's values, in manifest order.
	buf := make([]byte, 4)
	for _, p := range params {
		for _, v := range p.Data() {
			binary.LittleEndian.PutUint32(buf, math.Float32bits(v))
			if _, err := w.Write(buf); err != nil {
				return err
			}
		}
	}
	return nil
}

// SaveFile writes a model to path.
func SaveFile(path string, m nn.Module, header Header) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := Save(f, m, header); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// ReadHeader parses only the header, without reading or allocating the weights.
//
// This is what makes `mindhippo model inspect` instant on a large file, and it
// is why the header sits at the front and describes itself.
func ReadHeader(r io.Reader, size int64) (*Header, error) {
	if size < headerOffset {
		return nil, fmt.Errorf("file is %d bytes, too short to be a model", size)
	}

	var prefix [headerOffset]byte
	if _, err := io.ReadFull(r, prefix[:]); err != nil {
		return nil, fmt.Errorf("reading model prefix: %w", err)
	}
	if string(prefix[0:4]) != magic {
		return nil, fmt.Errorf("not a mindhippo model: expected magic %q, got %q", magic, prefix[0:4])
	}

	version := binary.LittleEndian.Uint32(prefix[4:8])
	if version != FormatVersion {
		return nil, fmt.Errorf("model format version %d, this build reads version %d",
			version, FormatVersion)
	}

	headerLen := int64(binary.LittleEndian.Uint32(prefix[8:12]))
	if headerLen == 0 {
		return nil, fmt.Errorf("model header is empty")
	}
	if headerLen > maxHeaderBytes {
		return nil, fmt.Errorf("model header claims %d bytes, over the %d limit", headerLen, maxHeaderBytes)
	}
	if headerOffset+headerLen > size {
		return nil, fmt.Errorf("model header claims %d bytes but the file holds only %d after the prefix",
			headerLen, size-headerOffset)
	}

	encoded := make([]byte, headerLen)
	if _, err := io.ReadFull(r, encoded); err != nil {
		return nil, fmt.Errorf("reading model header: %w", err)
	}

	var header Header
	if err := json.Unmarshal(encoded, &header); err != nil {
		return nil, fmt.Errorf("parsing model header: %w", err)
	}
	if err := header.validate(size - headerOffset - headerLen); err != nil {
		return nil, err
	}
	return &header, nil
}

// Load reads a model file, rebuilds its architecture from the registry, and
// fills in the saved weights.
func Load(r io.Reader, size int64) (nn.Module, *Header, error) {
	header, err := ReadHeader(r, size)
	if err != nil {
		return nil, nil, err
	}

	// The architecture comes from a compile-time registry, keyed by the name in
	// the file. Nothing about the model's structure is built from file contents.
	// The seed is irrelevant — every weight is about to be overwritten.
	module, err := Build(header.Architecture, header.Config, rand.New(rand.NewPCG(0, 0)))
	if err != nil {
		return nil, nil, err
	}

	params := module.Parameters()
	if len(params) != len(header.Tensors) {
		return nil, nil, fmt.Errorf(
			"architecture %q has %d parameters but the file describes %d — "+
				"the file was written by a different version of this architecture",
			header.Architecture, len(params), len(header.Tensors),
		)
	}

	for i, p := range params {
		entry := header.Tensors[i]
		if p.Len() != entry.Length {
			return nil, nil, fmt.Errorf("parameter %d (%q): architecture wants %d values, file has %d",
				i, entry.Name, p.Len(), entry.Length)
		}
		if got := p.Shape(); !sameShape(got, entry.Shape) {
			return nil, nil, fmt.Errorf("parameter %d (%q): architecture wants shape %v, file has %v",
				i, entry.Name, got, entry.Shape)
		}
	}

	// Read the payload in one pass, in manifest order.
	buf := make([]byte, 4)
	for _, p := range params {
		data := p.Data()
		for j := range data {
			if _, err := io.ReadFull(r, buf); err != nil {
				return nil, nil, fmt.Errorf("reading weights: %w", err)
			}
			data[j] = math.Float32frombits(binary.LittleEndian.Uint32(buf))
		}
	}
	return module, header, nil
}

// LoadFile reads a model from path, using the file's real size to validate the
// header before anything is allocated.
func LoadFile(path string) (nn.Module, *Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil {
		return nil, nil, err
	}

	module, header, err := Load(f, info.Size())
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return module, header, nil
}

// ReadHeaderFile parses just the header of a model file.
func ReadHeaderFile(path string) (*Header, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil {
		return nil, err
	}

	header, err := ReadHeader(f, info.Size())
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return header, nil
}

// parameterNames derives a readable name for each parameter, for display in
// `model inspect`. Matching on load is by position, not by name — see Save.
func parameterNames(m nn.Module) []string {
	seq, ok := m.(*nn.Sequential)
	if !ok {
		return positionalNames(m.Parameters())
	}

	var names []string
	for i, layer := range seq.Layers() {
		params := layer.Parameters()
		for j := range params {
			suffix := "weight"
			if j == 1 {
				suffix = "bias"
			} else if j > 1 {
				suffix = fmt.Sprintf("param%d", j)
			}
			names = append(names, fmt.Sprintf("layer%d.%s", i, suffix))
		}
	}
	if len(names) != len(m.Parameters()) {
		return positionalNames(m.Parameters())
	}
	return names
}

func positionalNames(params []*tensor.Tensor) []string {
	names := make([]string, len(params))
	for i := range params {
		names[i] = fmt.Sprintf("param%d", i)
	}
	return names
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
