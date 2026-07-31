// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package web

import (
	"io/fs"
	"path"
	"regexp"
	"strings"
	"testing"
)

// TestEveryReferencedAssetIsEmbedded is the guard against the failure go:embed
// makes easy: rename a stylesheet, forget the tag that points at it, and the
// build stays green while the console serves a blank page.
//
// It scans the console's HTML for every src and href it pulls from /ui and
// checks each one is actually in the embedded filesystem.
func TestEveryReferencedAssetIsEmbedded(t *testing.T) {
	page := string(Console())

	// Matches href="/ui/styles/app.css" and src="/ui/scripts/app.js".
	refs := regexp.MustCompile(`(?:src|href)="(/ui/[^"]+)"`).FindAllStringSubmatch(page, -1)
	if len(refs) == 0 {
		t.Fatal("the console page references no assets at all — that cannot be right")
	}

	for _, match := range refs {
		name := strings.TrimPrefix(match[1], "/ui/")
		if _, err := ConsoleAsset(name); err != nil {
			t.Errorf("index.html references %s but it is not embedded: %v", match[1], err)
		}
	}
	t.Logf("checked %d referenced assets", len(refs))
}

// TestEveryImportResolves does the same for the ES module graph. A module that
// imports a file that is not embedded fails at runtime in the browser, silently
// as far as the server is concerned.
func TestEveryImportResolves(t *testing.T) {
	importPattern := regexp.MustCompile(`from\s+"(\./[^"]+)"`)

	err := fs.WalkDir(assets, "scripts", func(name string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() || !strings.HasSuffix(name, ".js") {
			return err
		}
		if strings.HasSuffix(name, ".test.js") {
			return nil // tests are not shipped to the browser
		}

		body, readErr := assets.ReadFile(name)
		if readErr != nil {
			return readErr
		}
		for _, match := range importPattern.FindAllStringSubmatch(string(body), -1) {
			target := path.Join(path.Dir(name), match[1])
			if _, err := assets.ReadFile(target); err != nil {
				t.Errorf("%s imports %s, which is not embedded", name, match[1])
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking the embedded scripts: %v", err)
	}
}

// TestConsoleMakesNoExternalRequests is the "works offline" guarantee, checked
// rather than asserted in a comment. The console must not reach a CDN for a
// font, a framework, or anything else.
func TestConsoleMakesNoExternalRequests(t *testing.T) {
	err := fs.WalkDir(assets, ".", func(name string, d fs.DirEntry, err error) error {
		if err != nil || d.IsDir() {
			return err
		}
		body, readErr := assets.ReadFile(name)
		if readErr != nil {
			return readErr
		}

		text := string(body)
		for _, forbidden := range []string{
			"https://cdn", "http://cdn", "unpkg.com", "jsdelivr", "googleapis.com",
			"cdnjs", "//fonts.",
		} {
			if strings.Contains(text, forbidden) {
				t.Errorf("%s references %q — every asset must be served from the binary",
					name, forbidden)
			}
		}
		return nil
	})
	if err != nil {
		t.Fatalf("walking the embedded assets: %v", err)
	}
}

func TestAssetsArePresent(t *testing.T) {
	for _, name := range []string{
		"index.html", "api.html", "openapi.yaml",
		"styles/theme.css", "styles/app.css",
		"scripts/app.js", "scripts/canvas.js", "scripts/api.js",
		"scripts/views.js", "scripts/stroke.js", "scripts/format.js",
	} {
		if _, err := ConsoleAsset(name); err != nil {
			t.Errorf("%s is not embedded: %v", name, err)
		}
	}

	if len(OpenAPI()) == 0 || len(APIReference()) == 0 || len(Console()) == 0 {
		t.Error("an embedded page is empty")
	}
	if _, err := ConsoleAsset("no/such/file"); err == nil {
		t.Error("a missing asset should be an error")
	}
}

func TestConsolePageIsAccessible(t *testing.T) {
	page := string(Console())

	for _, want := range []string{
		`aria-live="polite"`, // the prediction is announced
		`role="status"`,      // ...as a status region
		`aria-label=`,        // the canvas describes itself
		`<label for=`,        // controls are labelled
		`lang="en"`,          // the document declares its language
	} {
		if !strings.Contains(page, want) {
			t.Errorf("the console page should contain %q for accessibility", want)
		}
	}

	// The chart is decorative; the live region is what gets read out. If the
	// chart were exposed too, a screen reader would recite thirty numbers.
	if !strings.Contains(page, `id="chart" aria-hidden="true"`) {
		t.Error("the probability chart should be aria-hidden, with the live region announcing instead")
	}
}
