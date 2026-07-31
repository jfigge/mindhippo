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

//go:embed openapi.yaml api.html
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

func mustAsset(name string) []byte {
	b, err := assets.ReadFile(name)
	if err != nil {
		panic("web: embedded asset " + name + " is missing from the build: " + err.Error())
	}
	return b
}

// Assets exposes the embedded filesystem, for serving the console in feature 60.
func Assets() fs.FS { return assets }
