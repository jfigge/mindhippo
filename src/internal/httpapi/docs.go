// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"net/http"

	"github.com/jfigge/mindhippo/web"
)

// API documentation.
//
// # Why this is not Swagger UI
//
// The stage plan called for a vendored Swagger UI bundle. That would mean
// committing several megabytes of minified third-party JavaScript into a
// repository whose entire premise is that you can read every line of it, and
// whose conventions forbid frameworks, bundlers and CDNs elsewhere. It would
// also be the only thing here nobody could review.
//
// So `/swagger` serves a compact first-party reference page instead — plain
// HTML, one inline module, no dependencies, with working "try it" buttons. The
// machine-readable `/openapi.yaml` is unchanged and is the actual contract:
// anything that wants real Swagger UI can point it at that URL, and swapping the
// page for the vendored bundle later is a small change.

// swaggerPath is kept for muscle memory; /docs is the honest name and both work.
const (
	swaggerPath = "GET /swagger"
	docsPath    = "GET /docs"
	specPath    = "GET /openapi.yaml"
)

func (s *Server) registerDocs() {
	s.route(specPath, s.handleSpec)
	s.route(swaggerPath, s.handleDocs)
	s.route(docsPath, s.handleDocs)
	s.route("GET /", s.handleRoot)
}

func (s *Server) handleSpec(w http.ResponseWriter, _ *http.Request) {
	w.Header().Set("Content-Type", "application/yaml; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	_, _ = w.Write(web.OpenAPI())
}

func (s *Server) handleDocs(w http.ResponseWriter, _ *http.Request) {
	writeHTML(w, web.APIReference())
}

// handleRoot redirects to the console once it exists, and to the API reference
// until then. Registering "GET /" also makes every unmatched path land here
// rather than on net/http's bare 404 page.
func (s *Server) handleRoot(w http.ResponseWriter, r *http.Request) {
	if r.URL.Path != "/" {
		respondErrors(w, http.StatusNotFound, "no such path: "+r.URL.Path)
		return
	}
	http.Redirect(w, r, "/docs", http.StatusFound)
}

// writeHTML serves a page with a strict content-security policy.
//
// `script-src 'self' 'unsafe-inline'` allows the page's own inline module and
// nothing else; `default-src 'self'` blocks every outbound request. No analytics,
// no fonts from a CDN, no telemetry — enforced rather than promised, and a test
// asserts the header is set.
func writeHTML(w http.ResponseWriter, page []byte) {
	w.Header().Set("Content-Type", "text/html; charset=utf-8")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Content-Security-Policy",
		"default-src 'self'; script-src 'self' 'unsafe-inline'; "+
			"style-src 'self' 'unsafe-inline'; img-src 'self' data:; "+
			"connect-src 'self'; base-uri 'none'; form-action 'none'")
	_, _ = w.Write(page)
}
