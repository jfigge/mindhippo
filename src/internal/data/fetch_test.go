// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package data

import (
	"bytes"
	"compress/gzip"
	"crypto/sha256"
	"encoding/hex"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"testing"
)

// gzipOf compresses payload and returns the archive with its SHA-256, so a test
// server can serve a well-formed archive whose digest is known.
func gzipOf(t *testing.T, payload []byte) (archive []byte, digest string) {
	t.Helper()

	var buf bytes.Buffer
	zw := gzip.NewWriter(&buf)
	if _, err := zw.Write(payload); err != nil {
		t.Fatalf("gzip write: %v", err)
	}
	if err := zw.Close(); err != nil {
		t.Fatalf("gzip close: %v", err)
	}

	sum := sha256.Sum256(buf.Bytes())
	return buf.Bytes(), hex.EncodeToString(sum[:])
}

// serving starts a test server returning body for any request.
func serving(t *testing.T, status int, body []byte) string {
	t.Helper()

	srv := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, _ *http.Request) {
		w.WriteHeader(status)
		_, _ = w.Write(body)
	}))
	t.Cleanup(srv.Close)
	return srv.URL + "/"
}

func TestFetchArchiveVerifiesAndExtracts(t *testing.T) {
	payload := []byte("the extracted contents")
	archive, digest := gzipOf(t, payload)

	dir := t.TempDir()
	base := serving(t, http.StatusOK, archive)

	if err := fetchArchive(http.DefaultClient, base, dir, "fixture", digest); err != nil {
		t.Fatalf("fetchArchive: %v", err)
	}

	got, err := os.ReadFile(filepath.Join(dir, "fixture"))
	if err != nil {
		t.Fatalf("read extracted file: %v", err)
	}
	if !bytes.Equal(got, payload) {
		t.Errorf("extracted %q, want %q", got, payload)
	}
}

func TestFetchArchiveRejectsAWrongChecksum(t *testing.T) {
	// The check that matters: a mirror serving something else must fail loudly
	// rather than quietly training a model on it.
	archive, _ := gzipOf(t, []byte("not what was expected"))

	dir := t.TempDir()
	base := serving(t, http.StatusOK, archive)
	wrong := strings.Repeat("0", 64)

	err := fetchArchive(http.DefaultClient, base, dir, "fixture", wrong)
	if err == nil {
		t.Fatal("a checksum mismatch should be an error")
	}
	if !strings.Contains(err.Error(), "checksum mismatch") {
		t.Errorf("error %q should name the problem", err)
	}

	// And nothing should have been written.
	if _, err := os.Stat(filepath.Join(dir, "fixture")); err == nil {
		t.Error("a failed download should leave no file behind")
	}
}

func TestFetchArchiveRejectsAServerError(t *testing.T) {
	dir := t.TempDir()
	base := serving(t, http.StatusNotFound, []byte("nope"))

	err := fetchArchive(http.DefaultClient, base, dir, "fixture", strings.Repeat("0", 64))
	if err == nil {
		t.Fatal("a 404 should be an error")
	}
	if !strings.Contains(err.Error(), "404") {
		t.Errorf("error %q should report the status", err)
	}
}

func TestFetchArchiveRejectsNonGzip(t *testing.T) {
	body := []byte("this is not a gzip archive")
	sum := sha256.Sum256(body)

	dir := t.TempDir()
	base := serving(t, http.StatusOK, body)

	err := fetchArchive(http.DefaultClient, base, dir, "fixture", hex.EncodeToString(sum[:]))
	if err == nil {
		t.Fatal("a non-gzip body should be an error")
	}
	if !strings.Contains(err.Error(), "gzip") {
		t.Errorf("error %q should mention gzip", err)
	}
}

func TestFetchArchiveRejectsAnOversizedBody(t *testing.T) {
	// A mirror that starts streaming forever must not fill the disk.
	huge := make([]byte, maxArchiveBytes+1)

	dir := t.TempDir()
	base := serving(t, http.StatusOK, huge)

	err := fetchArchive(http.DefaultClient, base, dir, "fixture", strings.Repeat("0", 64))
	if err == nil {
		t.Fatal("an oversized archive should be an error")
	}
	if !strings.Contains(err.Error(), "limit") {
		t.Errorf("error %q should mention the limit", err)
	}
}

func TestFetchMNISTSkipsFilesAlreadyPresent(t *testing.T) {
	// Running fetch twice must be a no-op. Every file is pre-created here, so a
	// single skipped-everything pass proves it without touching the network.
	dir := t.TempDir()
	for _, archive := range mnistArchives {
		if err := os.WriteFile(filepath.Join(dir, archive.name), []byte("present"), 0o600); err != nil {
			t.Fatalf("seed %s: %v", archive.name, err)
		}
	}

	var out bytes.Buffer
	if err := FetchMNIST(dir, &out); err != nil {
		t.Fatalf("FetchMNIST: %v", err)
	}

	if got := strings.Count(out.String(), "already present"); got != len(mnistArchives) {
		t.Errorf("reported %d files as present, want %d\n%s", got, len(mnistArchives), out.String())
	}
	// The licence and source must be printed whether or not anything is fetched.
	for _, want := range []string{"LeCun", "Creative Commons", mnistSource} {
		if !strings.Contains(out.String(), want) {
			t.Errorf("output should record %q:\n%s", want, out.String())
		}
	}
}

func TestExtractGzipIsAtomic(t *testing.T) {
	// Extraction goes via a temporary file, so an interrupted run cannot leave a
	// half-written dataset that looks complete. Truncated input must therefore
	// leave no target file at all.
	archive, _ := gzipOf(t, []byte("some contents"))
	truncated := archive[:len(archive)-4]

	dir := t.TempDir()
	target := filepath.Join(dir, "out")

	if err := extractGzip(truncated, target); err == nil {
		t.Fatal("a truncated archive should be an error")
	}
	if _, err := os.Stat(target); err == nil {
		t.Error("a failed extraction should leave no target file")
	}

	// And the temporary file should be cleaned up too.
	entries, err := os.ReadDir(dir)
	if err != nil {
		t.Fatalf("readdir: %v", err)
	}
	if len(entries) != 0 {
		t.Errorf("left %d files behind: %v", len(entries), entries)
	}
}

func TestMNISTChecksumsAreWellFormed(t *testing.T) {
	// Cheap guard against a typo in a constant that is only otherwise exercised
	// by a real download.
	seen := map[string]bool{}
	for _, archive := range mnistArchives {
		if len(archive.sha256) != 64 {
			t.Errorf("%s: digest is %d characters, want 64", archive.name, len(archive.sha256))
		}
		if _, err := hex.DecodeString(archive.sha256); err != nil {
			t.Errorf("%s: digest is not hex: %v", archive.name, err)
		}
		if seen[archive.sha256] {
			t.Errorf("%s: duplicate digest — a copy-paste slip", archive.name)
		}
		seen[archive.sha256] = true
	}
	if len(mnistArchives) != 4 {
		t.Errorf("MNIST has 4 files, the list has %d", len(mnistArchives))
	}
}
