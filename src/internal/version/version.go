// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package version carries the build metadata stamped into the binary at link
// time.
//
// The four exported variables are set by the Makefile through
// -ldflags "-X github.com/jfigge/mindhippo/internal/version.Version=…". When the
// binary is built any other way — `go run`, `go test`, an editor — they keep the
// placeholder values below, which is how you can tell a development build from a
// released one.
package version

import (
	"fmt"
	"runtime"
)

// Injected at build time via -ldflags. See the Makefile's LDFLAGS.
var (
	Version   = "dev"
	Commit    = "none"
	Branch    = "none"
	BuildTime = "unknown"
)

// Info is the full build description, shaped for both the `info` command's text
// output and its --format=json output.
type Info struct {
	Version   string `json:"version"`
	Commit    string `json:"commit"`
	Branch    string `json:"branch"`
	BuildTime string `json:"build_time"`
	GoVersion string `json:"go_version"`
	Platform  string `json:"platform"`
}

// Current returns the build metadata for this binary.
func Current() Info {
	return Info{
		Version:   Version,
		Commit:    Commit,
		Branch:    Branch,
		BuildTime: BuildTime,
		GoVersion: runtime.Version(),
		Platform:  fmt.Sprintf("%s/%s", runtime.GOOS, runtime.GOARCH),
	}
}

// String returns the version string on its own — what `mindhippo version` prints.
func String() string {
	return Version
}
