// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"fmt"
	"log/slog"
	"net/http"
	"runtime/debug"
	"strconv"
	"strings"
	"sync/atomic"
	"time"
)

// Middleware, applied outermost-first.

// requestCounter gives each request a small monotonic id, so a log line can be
// tied to the response a user saw without a UUID dependency.
var requestCounter atomic.Uint64

// statusRecorder captures the status code for the access log, since
// http.ResponseWriter does not expose what was written.
type statusRecorder struct {
	http.ResponseWriter
	status int
	bytes  int
}

func (r *statusRecorder) WriteHeader(status int) {
	r.status = status
	r.ResponseWriter.WriteHeader(status)
}

func (r *statusRecorder) Write(b []byte) (int, error) {
	if r.status == 0 {
		r.status = http.StatusOK
	}
	n, err := r.ResponseWriter.Write(b)
	r.bytes += n
	return n, err
}

// recoverPanics turns a panic in a handler into a 500 and a logged stack.
//
// Go's default is to log the panic and close the connection, leaving the client
// with no response at all. Worse, a panic in a handler goroutine that is not
// recovered takes the whole process down — one malformed request should not stop
// the server answering every other one.
func recoverPanics(logger *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		defer func() {
			if v := recover(); v != nil {
				logger.Error("handler panicked",
					"path", r.URL.Path,
					"panic", fmt.Sprint(v),
					"stack", string(debug.Stack()))
				respondErrors(w, http.StatusInternalServerError, "internal error")
			}
		}()
		next.ServeHTTP(w, r)
	})
}

// logRequests writes one structured line per request.
//
// It deliberately logs no request body. The bodies here are images and pixel
// arrays — large, useless in a log, and the sort of thing that should not be
// written to disk by default.
func logRequests(logger *slog.Logger, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		id := requestCounter.Add(1)
		started := time.Now()

		rec := &statusRecorder{ResponseWriter: w}
		rec.Header().Set("X-Request-Id", strconv.FormatUint(id, 10))
		next.ServeHTTP(rec, r)

		if rec.status == 0 {
			rec.status = http.StatusOK
		}
		logger.Info("request",
			"id", id,
			"method", r.Method,
			"path", r.URL.Path,
			"status", rec.status,
			"bytes", rec.bytes,
			"duration_ms", float64(time.Since(started).Microseconds())/1000)
	})
}

// limitBody caps how much a client can send.
func limitBody(maxBytes int64, next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		r.Body = http.MaxBytesReader(w, r.Body, maxBytes)
		next.ServeHTTP(w, r)
	})
}

// allowLoopbackCORS lets the embedded console call the API from a browser.
//
// Only loopback origins are allowed. The server binds 127.0.0.1 by default and
// has no authentication, so reflecting arbitrary origins would let any page the
// user visits reach it.
func allowLoopbackCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		if origin := r.Header.Get("Origin"); isLoopbackOrigin(origin) {
			w.Header().Set("Access-Control-Allow-Origin", origin)
			w.Header().Set("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
			w.Header().Set("Vary", "Origin")
		}
		if r.Method == http.MethodOptions {
			w.WriteHeader(http.StatusNoContent)
			return
		}
		next.ServeHTTP(w, r)
	})
}

func isLoopbackOrigin(origin string) bool {
	if origin == "" {
		return false
	}
	rest, ok := strings.CutPrefix(origin, "http://")
	if !ok {
		rest, ok = strings.CutPrefix(origin, "https://")
		if !ok {
			return false
		}
	}
	host, _, found := strings.Cut(rest, ":")
	if !found {
		host = rest
	}
	return host == "localhost" || host == "127.0.0.1" || host == "[::1]" || host == "::1"
}
