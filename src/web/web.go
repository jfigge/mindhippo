// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package web

import (
	"embed"
	"io/fs"
)

// Embedded assets.
//
// Everything the browser needs is compiled into the binary. There is no build
// step, no bundler, and no CDN — the console and the API reference work with the
// machine offline, which for a project whose whole premise is "no hosted
// service" is the only consistent choice.

//go:embed openapi.yaml api.html index.html styles scripts
var assets embed.FS

// Assets are resolved at init rather than on every request.
//
// They return no error, because there is no runtime condition under which they
// could fail: go:embed resolves at compile time, so a missing file is a build
// error long before anything runs. Returning an error the caller must handle
// would add a branch that can never be taken and can never be tested.
var (
	openAPISpec  = mustAsset("openapi.yaml")
	apiReference = mustAsset("api.html")
)

// OpenAPI returns the machine-readable API specification.
//
// The spec is part of the API, not documentation of it: any change to a path, a
// method, a request field, or a response shape updates this file in the same
// change, and a test asserts every registered route appears in it.
func OpenAPI() []byte { return openAPISpec }

// APIReference returns the human-readable API page served at /docs.
func APIReference() []byte { return apiReference }

// Console returns the console's index page.
func Console() []byte { return consolePage }

var consolePage = mustAsset("index.html")

// ConsoleAsset returns one of the console's stylesheets or scripts by its path
// relative to this package, or an error if there is no such asset.
func ConsoleAsset(name string) ([]byte, error) { return assets.ReadFile(name) }

// Assets exposes the embedded filesystem for callers that want to walk it — the
// `make ui` check reads every file to verify the page's references resolve.
func Assets() fs.FS { return assets }

func mustAsset(name string) []byte {
	b, err := assets.ReadFile(name)
	if err != nil {
		panic("web: embedded asset " + name + " is missing from the build: " + err.Error())
	}
	return b
}
