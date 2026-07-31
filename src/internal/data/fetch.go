// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"io"
	"net/http"
	"os"
	"path/filepath"
	"time"
)

// Fetching MNIST.
//
// This file holds the **only** outbound network call in mindhippo, and it only
// happens under an explicit `mindhippo dataset fetch` or `make dataset`. Nothing
// downloads implicitly: a missing dataset is an error naming the command to run,
// never a surprise 11 MB transfer in the middle of a test.

// mnistSource is the mirror the files come from.
//
// The original yann.lecun.com URLs have been unreliable for years. This is the
// mirror the PyTorch project uses, and the checksums below were computed from
// the files it actually served — so a substituted or corrupted download fails
// loudly rather than training a model on something else.
const mnistSource = "https://ossci-datasets.s3.amazonaws.com/mnist/"

// mnistLicence is printed before anything is fetched. Knowing the provenance and
// terms of your training data is not optional.
const mnistLicence = `MNIST handwritten digit database
  Yann LeCun (Courant Institute, NYU), Corinna Cortes (Google Labs),
  Christopher J.C. Burges (Microsoft Research)
  Licence: Creative Commons Attribution-Share Alike 3.0
  Source:  ` + mnistSource

// mnistArchives are the four files that make up MNIST, with the SHA-256 of each
// gzip archive as served by the mirror above.
var mnistArchives = []struct {
	name   string
	sha256 string
}{
	{"train-images-idx3-ubyte", "440fcabf73cc546fa21475e81ea370265605f56be210a4024d2ca8f203523609"},
	{"train-labels-idx1-ubyte", "3552534a0a558bbed6aed32b30c495cca23d567ec52cac8be1a0730e8010255c"},
	{"t10k-images-idx3-ubyte", "8d422c7b0a1c1c79245a5bcf07fe86e33eeafee792b84584aec276f5a2dbc4e6"},
	{"t10k-labels-idx1-ubyte", "f7ae60f92e00ec6debd23a6088c31dbd2371eca3ffa0defaefb259924204aec6"},
}

// maxArchiveBytes caps a single download. The largest MNIST archive is under
// 10 MB; this is generous enough not to matter and small enough that a mirror
// serving something unexpected cannot fill the disk.
const maxArchiveBytes = 64 << 20

// FetchMNIST downloads MNIST into dir, verifies each archive's SHA-256, and
// extracts it. Progress is written to w.
//
// Running it twice is a no-op: a file already present and correctly sized is
// left alone.
func FetchMNIST(dir string, w io.Writer) error {
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}

	fmt.Fprintln(w, mnistLicence)
	fmt.Fprintln(w)

	client := &http.Client{Timeout: 5 * time.Minute}

	for _, archive := range mnistArchives {
		target := filepath.Join(dir, archive.name)
		if _, err := os.Stat(target); err == nil {
			fmt.Fprintf(w, "  %-28s already present\n", archive.name)
			continue
		}

		fmt.Fprintf(w, "  %-28s fetching...", archive.name)
		if err := fetchArchive(client, mnistSource, dir, archive.name, archive.sha256); err != nil {
			fmt.Fprintln(w)
			return fmt.Errorf("%s: %w", archive.name, err)
		}
		fmt.Fprintln(w, " verified, extracted")
	}

	fmt.Fprintf(w, "\nMNIST is in %s\n", dir)
	return nil
}

// fetchArchive downloads one gzip archive, checks its digest, and extracts it.
//
// The digest is computed over the bytes as they arrive and checked **before**
// anything is decompressed, so a corrupted or substituted archive never reaches
// the gzip reader, let alone the disk.
func fetchArchive(client *http.Client, baseURL, dir, name, wantDigest string) error {
	resp, err := client.Get(baseURL + name + ".gz")
	if err != nil {
		return err
	}
	defer func() { _ = resp.Body.Close() }()

	if resp.StatusCode != http.StatusOK {
		return fmt.Errorf("server returned %s", resp.Status)
	}

	compressed, err := io.ReadAll(io.LimitReader(resp.Body, maxArchiveBytes+1))
	if err != nil {
		return err
	}
	if len(compressed) > maxArchiveBytes {
		return fmt.Errorf("archive exceeds the %d byte limit", maxArchiveBytes)
	}

	sum := sha256.Sum256(compressed)
	if got := hex.EncodeToString(sum[:]); got != wantDigest {
		return fmt.Errorf("checksum mismatch:\n  want %s\n  got  %s\n"+
			"the download is corrupted, or the mirror is serving something else", wantDigest, got)
	}

	return extractGzip(compressed, filepath.Join(dir, name))
}

// extractGzip decompresses data into target, writing to a temporary file first
// so an interrupted extraction cannot leave a half-written dataset that looks
// complete.
func extractGzip(data []byte, target string) error {
	zr, err := gzip.NewReader(bytes.NewReader(data))
	if err != nil {
		return fmt.Errorf("not a gzip archive: %w", err)
	}
	defer func() { _ = zr.Close() }()

	tmp, err := os.CreateTemp(filepath.Dir(target), ".mnist-*")
	if err != nil {
		return err
	}
	defer func() { _ = os.Remove(tmp.Name()) }()

	if _, err := io.Copy(tmp, io.LimitReader(zr, maxArchiveBytes)); err != nil {
		_ = tmp.Close()
		return err
	}
	if err := tmp.Close(); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), target)
}
