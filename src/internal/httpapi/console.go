// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"net/http"
	"path"
	"strings"

	"github.com/jfigge/mindhippo/web"
)

// The console at /ui.
//
// Where the project stops being abstract: you draw a digit with the mouse and
// watch the network decide what it is, with the full probability distribution
// beside it, the 28x28 the model actually received underneath, and the hidden
// layer's activity rendered as a strip that shifts while you draw.
//
// Assets are vanilla ES modules and plain CSS, embedded at compile time. No
// framework, no bundler, no CDN — the console works with the machine offline,
// which for a project whose whole premise is "no hosted service" is the only
// consistent choice.

func (s *Server) registerConsole() {
	s.route("GET /ui", s.handleConsole)
	s.route("GET /ui/{path...}", s.handleConsoleAsset)
}

func (s *Server) handleConsole(w http.ResponseWriter, _ *http.Request) {
	writeHTML(w, web.Console())
}

// handleConsoleAsset serves the console's stylesheets and scripts.
//
// Paths are cleaned and confined to the embedded filesystem, which cannot
// contain anything but the console's own assets — but the check stays, because
// "the input is trusted" is the assumption every path traversal begins with.
func (s *Server) handleConsoleAsset(w http.ResponseWriter, r *http.Request) {
	name := path.Clean("/" + r.PathValue("path"))[1:]

	if name == "" || strings.HasPrefix(name, "..") {
		respondErrors(w, http.StatusNotFound, "no such asset")
		return
	}

	body, err := web.ConsoleAsset(name)
	if err != nil {
		respondErrors(w, http.StatusNotFound, "no such asset: "+name)
		return
	}

	w.Header().Set("Content-Type", contentTypeOf(name))
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Security-Policy", consoleCSP)
	_, _ = w.Write(body)
}

// consoleCSP blocks every outbound request the console could make.
//
// No analytics, no fonts from a CDN, no telemetry — enforced rather than
// promised. `connect-src 'self'` still allows the console's own fetch calls to
// the API, which is the only network access it needs.
const consoleCSP = "default-src 'self'; script-src 'self'; style-src 'self'; " +
	"img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'"

func contentTypeOf(name string) string {
	switch path.Ext(name) {
	case ".css":
		return "text/css; charset=utf-8"
	case ".js":
		return "text/javascript; charset=utf-8"
	case ".html":
		return "text/html; charset=utf-8"
	case ".svg":
		return "image/svg+xml"
	case ".png":
		return "image/png"
	default:
		return "application/octet-stream"
	}
}
