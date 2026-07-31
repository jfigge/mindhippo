// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package httpapi

import (
	"context"
	"errors"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"strings"
	"time"

	"github.com/jfigge/mindhippo/internal/model"
)

// The inference server.
//
// It never trains. It loads immutable .mh artefacts and runs forward passes with
// gradients disabled — which is what makes it safe to serve concurrently, quick
// to start, and impossible to corrupt with a request.
//
// Routing is plain net/http with method-aware patterns. Go's ServeMux has done
// "POST /v1/models/{name}/predict" natively since 1.22, and the project's
// dependency budget is cobra and nothing else.

// Defaults for the server's limits and address.
const (
	DefaultAddr     = "127.0.0.1:8300"
	DefaultMaxBytes = 4 << 20 // 4 MiB: a generous 280x280 PNG is a few tens of KB

	readTimeout     = 15 * time.Second
	writeTimeout    = 30 * time.Second
	idleTimeout     = 60 * time.Second
	shutdownTimeout = 10 * time.Second
)

// Config configures a Server.
type Config struct {
	Addr     string
	MaxBytes int64
	Logger   *slog.Logger
}

// Server serves the mindhippo API.
type Server struct {
	store  *model.Store
	cfg    Config
	logger *slog.Logger

	mux    *http.ServeMux
	routes []string
	http   *http.Server
}

// New builds a server over a store of loaded models.
func New(store *model.Store, cfg Config) *Server {
	if cfg.Addr == "" {
		cfg.Addr = DefaultAddr
	}
	if cfg.MaxBytes == 0 {
		cfg.MaxBytes = DefaultMaxBytes
	}
	if cfg.Logger == nil {
		cfg.Logger = slog.New(slog.NewTextHandler(io.Discard, nil))
	}

	s := &Server{store: store, cfg: cfg, logger: cfg.Logger, mux: http.NewServeMux()}
	s.registerRoutes()

	s.http = &http.Server{
		Addr:              cfg.Addr,
		Handler:           s.Handler(),
		ReadTimeout:       readTimeout,
		ReadHeaderTimeout: readTimeout,
		WriteTimeout:      writeTimeout,
		IdleTimeout:       idleTimeout,
	}
	return s
}

// route registers a pattern and records it, so the OpenAPI parity test can
// assert every live route is documented.
func (s *Server) route(pattern string, handler http.HandlerFunc) {
	s.mux.HandleFunc(pattern, handler)
	s.routes = append(s.routes, pattern)
}

func (s *Server) registerRoutes() {
	s.route("GET /v1/health", s.handleHealth)
	s.route("GET /v1/ready", s.handleReady)
	s.route("GET /v1/models", s.handleListModels)
	s.route("GET /v1/models/{name}", s.handleGetModel)
	s.route("POST /v1/models/{name}/predict", s.handlePredict)

	s.registerDocs()
	s.registerConsole()
}

// Routes returns every registered pattern.
func (s *Server) Routes() []string {
	return append([]string(nil), s.routes...)
}

// Handler returns the fully wrapped handler, for tests and for embedding.
func (s *Server) Handler() http.Handler {
	var h http.Handler = s.mux
	h = allowLoopbackCORS(h)
	h = limitBody(s.cfg.MaxBytes, h)
	h = logRequests(s.logger, h)
	h = recoverPanics(s.logger, h)
	return h
}

// Banner describes what the server is about to serve. Printed at startup,
// because "which model is this actually running?" should not need a second
// command to answer.
func (s *Server) Banner() string {
	var b strings.Builder

	fmt.Fprintf(&b, "mindhippo serving on http://%s\n", s.cfg.Addr)
	if !isLoopbackAddr(s.cfg.Addr) {
		fmt.Fprintf(&b, "\n  WARNING: %s is not a loopback address. The API has no\n"+
			"  authentication; anyone who can reach this port can use it.\n\n", s.cfg.Addr)
	}

	models := s.store.List()
	if len(models) == 0 {
		b.WriteString("\n  no models loaded — train one with `mindhippo train`\n")
		return b.String()
	}

	b.WriteString("\nmodels:\n")
	for _, m := range models {
		if !m.OK() {
			fmt.Fprintf(&b, "  %-16s FAILED: %v\n", m.Name, m.Err)
			continue
		}
		fmt.Fprintf(&b, "  %-16s %s, %d parameters, %.2f%% test accuracy\n",
			m.Name, m.Header.Architecture, m.Header.ParameterCount(),
			100*m.Header.Provenance.TestAccuracy)
	}
	return b.String()
}

// ListenAndServe runs the server until ctx is cancelled, then drains.
func (s *Server) ListenAndServe(ctx context.Context) error {
	listener, err := net.Listen("tcp", s.cfg.Addr)
	if err != nil {
		return err
	}
	return s.Serve(ctx, listener)
}

// Serve runs the server on an existing listener until ctx is cancelled.
func (s *Server) Serve(ctx context.Context, listener net.Listener) error {
	errs := make(chan error, 1)
	go func() {
		if err := s.http.Serve(listener); err != nil && !errors.Is(err, http.ErrServerClosed) {
			errs <- err
			return
		}
		errs <- nil
	}()

	select {
	case err := <-errs:
		return err
	case <-ctx.Done():
		// Drain in-flight requests rather than cutting them off.
		shutdownCtx, cancel := context.WithTimeout(context.Background(), shutdownTimeout)
		defer cancel()

		s.logger.Info("shutting down")
		if err := s.http.Shutdown(shutdownCtx); err != nil {
			return err
		}
		return <-errs
	}
}

// isLoopbackAddr reports whether an address is safely local.
func isLoopbackAddr(addr string) bool {
	host, _, err := net.SplitHostPort(addr)
	if err != nil {
		host = addr
	}
	if host == "" {
		return false // an empty host means every interface
	}
	if host == "localhost" {
		return true
	}
	ip := net.ParseIP(strings.Trim(host, "[]"))
	return ip != nil && ip.IsLoopback()
}
