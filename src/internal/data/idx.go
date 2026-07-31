// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"encoding/binary"
	"fmt"
	"io"
	"os"
)

// The IDX file format.
//
// MNIST ships in a format designed in 1998 with a minimalism worth admiring: a
// four-byte magic number, a big-endian dimension list, then the bytes. No
// compression, no metadata, no schema. Writing a reader for it is an afternoon
// rather than a dependency, which is exactly why this package has one.
//
//	byte 0    0x00
//	byte 1    0x00
//	byte 2    element type code
//	byte 3    number of dimensions
//	then      one big-endian int32 per dimension
//	then      the payload, row-major
//
// The two leading zero bytes exist so that a file read on a machine of the wrong
// endianness announces itself immediately rather than producing plausible
// nonsense.

// IDX element type codes, from the format's specification.
const (
	idxUint8   = 0x08
	idxInt8    = 0x09
	idxInt16   = 0x0B
	idxInt32   = 0x0C
	idxFloat32 = 0x0D
	idxFloat64 = 0x0E
)

// maxIDXDims bounds the declared dimension count. The format allows up to 255;
// nothing this project reads has more than three, and a wild value is a
// corrupted file rather than an exotic one.
const maxIDXDims = 4

// IDX is a parsed IDX file: its dimensions and its raw unsigned-byte payload.
type IDX struct {
	Dims []int
	Data []byte
}

// Len returns the number of elements in the payload.
func (x *IDX) Len() int { return len(x.Data) }

// ReadIDXFile reads and parses an IDX file.
//
// The file's real size is used to validate the header's claims before anything
// is allocated — see ReadIDX.
func ReadIDXFile(path string) (*IDX, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()

	info, err := f.Stat()
	if err != nil {
		return nil, err
	}

	idx, err := ReadIDX(f, info.Size())
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return idx, nil
}

// ReadIDX parses an IDX stream. size is the total number of bytes available from
// r, and is what makes this safe against a hostile or truncated file: the
// dimensions are multiplied out and checked against the bytes that actually
// exist **before** the payload buffer is allocated.
//
// Without that check, a four-byte header claiming dimensions of 60000 x 60000 x
// 60000 would ask for 200 terabytes, and the reader would either take the
// machine down or spend a long time trying.
func ReadIDX(r io.Reader, size int64) (*IDX, error) {
	var header [4]byte
	if _, err := io.ReadFull(r, header[:]); err != nil {
		return nil, fmt.Errorf("reading IDX header: %w", err)
	}

	if header[0] != 0 || header[1] != 0 {
		return nil, fmt.Errorf(
			"not an IDX file: expected a magic number starting 0x0000, got 0x%02x%02x",
			header[0], header[1],
		)
	}

	elemType, dims := header[2], int(header[3])
	if elemType != idxUint8 {
		return nil, fmt.Errorf("unsupported IDX element type 0x%02x (%s); "+
			"mindhippo reads unsigned bytes only", elemType, idxTypeName(elemType))
	}
	if dims < 1 || dims > maxIDXDims {
		return nil, fmt.Errorf("IDX file declares %d dimensions, want 1 to %d", dims, maxIDXDims)
	}

	headerBytes := int64(4 + 4*dims)
	if size < headerBytes {
		return nil, fmt.Errorf("IDX file is %d bytes, too short for a %d-dimension header", size, dims)
	}

	shape := make([]int, dims)
	want := int64(1)
	for i := range shape {
		var d uint32
		if err := binary.Read(r, binary.BigEndian, &d); err != nil {
			return nil, fmt.Errorf("reading IDX dimension %d: %w", i, err)
		}
		if d == 0 {
			return nil, fmt.Errorf("IDX dimension %d is zero", i)
		}
		shape[i] = int(d)

		// Multiply with an overflow check rather than after the fact: on a
		// 64-bit platform the product of four uint32s can wrap.
		want *= int64(d)
		if want > size-headerBytes {
			return nil, fmt.Errorf(
				"IDX header claims dimensions %v needing at least %d bytes, but the file holds %d",
				shape[:i+1], want, size-headerBytes,
			)
		}
	}

	available := size - headerBytes
	if want != available {
		return nil, fmt.Errorf(
			"IDX dimensions %v need %d bytes of payload, but the file holds %d",
			shape, want, available,
		)
	}

	data := make([]byte, want)
	if _, err := io.ReadFull(r, data); err != nil {
		return nil, fmt.Errorf("reading IDX payload: %w", err)
	}
	return &IDX{Dims: shape, Data: data}, nil
}

// WriteIDX writes an IDX file with an unsigned-byte payload. It exists so the
// committed test fixtures are produced by the same code path that reads them,
// and so those fixtures are regenerable rather than mystery blobs.
func WriteIDX(w io.Writer, dims []int, payload []byte) error {
	if len(dims) < 1 || len(dims) > maxIDXDims {
		return fmt.Errorf("WriteIDX: %d dimensions, want 1 to %d", len(dims), maxIDXDims)
	}

	want := 1
	for i, d := range dims {
		if d < 1 {
			return fmt.Errorf("WriteIDX: dimension %d is %d, want >= 1", i, d)
		}
		want *= d
	}
	if want != len(payload) {
		return fmt.Errorf("WriteIDX: dimensions %v need %d bytes, got %d", dims, want, len(payload))
	}

	header := []byte{0, 0, idxUint8, byte(len(dims))}
	if _, err := w.Write(header); err != nil {
		return err
	}
	for _, d := range dims {
		if err := binary.Write(w, binary.BigEndian, uint32(d)); err != nil {
			return err
		}
	}
	_, err := w.Write(payload)
	return err
}

func idxTypeName(code byte) string {
	switch code {
	case idxInt8:
		return "signed byte"
	case idxInt16:
		return "int16"
	case idxInt32:
		return "int32"
	case idxFloat32:
		return "float32"
	case idxFloat64:
		return "float64"
	default:
		return "unknown"
	}
}
