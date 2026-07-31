// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"bytes"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

// buildIDX assembles a well-formed IDX byte stream for tests.
func buildIDX(elemType byte, dims []int, payload []byte) []byte {
	out := []byte{0, 0, elemType, byte(len(dims))}
	for _, d := range dims {
		out = append(out, byte(d>>24), byte(d>>16), byte(d>>8), byte(d))
	}
	return append(out, payload...)
}

func TestReadIDX(t *testing.T) {
	raw := buildIDX(idxUint8, []int{2, 3}, []byte{1, 2, 3, 4, 5, 6})

	got, err := ReadIDX(bytes.NewReader(raw), int64(len(raw)))
	if err != nil {
		t.Fatalf("ReadIDX: %v", err)
	}
	if !slices.Equal(got.Dims, []int{2, 3}) {
		t.Errorf("Dims = %v, want [2 3]", got.Dims)
	}
	if !slices.Equal(got.Data, []byte{1, 2, 3, 4, 5, 6}) {
		t.Errorf("Data = %v", got.Data)
	}
	if got.Len() != 6 {
		t.Errorf("Len() = %d, want 6", got.Len())
	}
}

func TestReadIDXRejectsMalformedFiles(t *testing.T) {
	for _, tc := range []struct {
		name  string
		raw   []byte
		size  int64
		wants string
	}{
		{
			"truncated header",
			[]byte{0, 0},
			2,
			"header",
		},
		{
			"bad magic",
			append([]byte{0xde, 0xad, idxUint8, 1}, 0, 0, 0, 1, 9),
			9,
			"magic",
		},
		{
			"unsupported element type",
			buildIDX(idxFloat32, []int{2}, []byte{1, 2, 3, 4, 5, 6, 7, 8}),
			16,
			"unsupported",
		},
		{
			"zero dimensions declared",
			[]byte{0, 0, idxUint8, 0},
			4,
			"dimensions",
		},
		{
			"too many dimensions",
			[]byte{0, 0, idxUint8, 99},
			4,
			"dimensions",
		},
		{
			"a dimension of zero",
			buildIDX(idxUint8, []int{0}, nil),
			8,
			"zero",
		},
		{
			// Caught while the dimensions are still being multiplied out, so
			// the allocation is never reached at all.
			"payload shorter than the header claims",
			buildIDX(idxUint8, []int{2, 3}, []byte{1, 2, 3}),
			15,
			"the file holds",
		},
		{
			"payload longer than the header claims",
			buildIDX(idxUint8, []int{2}, []byte{1, 2, 3, 4, 5}),
			17,
			"payload",
		},
		{
			"header too short for its dimension count",
			[]byte{0, 0, idxUint8, 3, 0, 0},
			6,
			"too short",
		},
	} {
		t.Run(tc.name, func(t *testing.T) {
			got, err := ReadIDX(bytes.NewReader(tc.raw), tc.size)
			if err == nil {
				t.Fatalf("expected an error, got dims %v", got.Dims)
			}
			if !strings.Contains(err.Error(), tc.wants) {
				t.Errorf("error %q should mention %q", err, tc.wants)
			}
		})
	}
}

func TestReadIDXRefusesAbsurdDimensions(t *testing.T) {
	// The whole point of validating against the real size: a tiny file claiming
	// enormous dimensions must be rejected before anything is allocated. Without
	// the check this asks for 216 terabytes.
	raw := buildIDX(idxUint8, []int{60000, 60000, 60000}, nil)

	if _, err := ReadIDX(bytes.NewReader(raw), int64(len(raw))); err == nil {
		t.Fatal("a file claiming 60000^3 elements should be rejected")
	}
}

func TestWriteIDXRoundTrips(t *testing.T) {
	payload := []byte{9, 8, 7, 6, 5, 4}

	var buf bytes.Buffer
	if err := WriteIDX(&buf, []int{3, 2}, payload); err != nil {
		t.Fatalf("WriteIDX: %v", err)
	}

	got, err := ReadIDX(bytes.NewReader(buf.Bytes()), int64(buf.Len()))
	if err != nil {
		t.Fatalf("ReadIDX: %v", err)
	}
	if !slices.Equal(got.Dims, []int{3, 2}) || !slices.Equal(got.Data, payload) {
		t.Errorf("round trip gave dims %v data %v", got.Dims, got.Data)
	}
}

func TestWriteIDXRejectsBadInput(t *testing.T) {
	var buf bytes.Buffer

	if err := WriteIDX(&buf, nil, nil); err == nil {
		t.Error("no dimensions should be rejected")
	}
	if err := WriteIDX(&buf, []int{1, 2, 3, 4, 5}, nil); err == nil {
		t.Error("too many dimensions should be rejected")
	}
	if err := WriteIDX(&buf, []int{0}, nil); err == nil {
		t.Error("a zero dimension should be rejected")
	}
	if err := WriteIDX(&buf, []int{3}, []byte{1, 2}); err == nil {
		t.Error("a payload of the wrong length should be rejected")
	}
}

func TestReadIDXFile(t *testing.T) {
	dir := t.TempDir()
	path := filepath.Join(dir, "fixture-idx1-ubyte")

	raw := buildIDX(idxUint8, []int{4}, []byte{1, 2, 3, 4})
	if err := os.WriteFile(path, raw, 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}

	got, err := ReadIDXFile(path)
	if err != nil {
		t.Fatalf("ReadIDXFile: %v", err)
	}
	if !slices.Equal(got.Data, []byte{1, 2, 3, 4}) {
		t.Errorf("Data = %v", got.Data)
	}

	if _, err := ReadIDXFile(filepath.Join(dir, "absent")); err == nil {
		t.Error("a missing file should be an error")
	}

	// A malformed file's error should name the path, so the message is useful.
	bad := filepath.Join(dir, "bad-idx1-ubyte")
	if err := os.WriteFile(bad, []byte{0xde, 0xad, 0, 0}, 0o600); err != nil {
		t.Fatalf("write: %v", err)
	}
	if _, err = ReadIDXFile(bad); err == nil {
		t.Fatal("a malformed file should be an error")
	}
	if !strings.Contains(err.Error(), "bad-idx1-ubyte") {
		t.Errorf("error %q should name the file", err)
	}
}

func TestIDXTypeNames(t *testing.T) {
	for code, want := range map[byte]string{
		idxInt8:    "signed byte",
		idxInt16:   "int16",
		idxInt32:   "int32",
		idxFloat32: "float32",
		idxFloat64: "float64",
		0x77:       "unknown",
	} {
		if got := idxTypeName(code); got != want {
			t.Errorf("idxTypeName(0x%02x) = %q, want %q", code, got, want)
		}
	}
}
