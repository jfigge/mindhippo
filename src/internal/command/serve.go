// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"fmt"
	"log/slog"
	"os"
	"os/signal"
	"syscall"

	"github.com/spf13/cobra"

	"github.com/jfigge/mindhippo/internal/httpapi"
	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
)

func newServeCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "serve",
		Short: "Serve trained models over HTTP",
		Long: `Load every .mh file in a directory and serve them.

The server never trains. It loads immutable model files and runs forward passes,
so a request cannot change what a model does — which is also what makes it safe
to answer many requests at once.

There is no authentication. It binds 127.0.0.1 by default; binding anything else
prints a warning, because anyone who can reach the port can use it.

  /v1/health · /v1/ready · /v1/models · /v1/models/{name}/predict
  /docs      · the API reference        /openapi.yaml · the spec`,
		Args: cobra.NoArgs,
		RunE: runServe,
	}

	cmd.Flags().String("addr", envOr("MINDHIPPO_ADDR", httpapi.DefaultAddr), "address to listen on")
	cmd.Flags().String("models", envOr("MINDHIPPO_MODELS", "build"), "directory to load *.mh from")
	cmd.Flags().String("log-level", envOr("MINDHIPPO_LOG_LEVEL", "info"), "debug, info, warn, or error")
	cmd.Flags().Int64("max-bytes", httpapi.DefaultMaxBytes, "maximum request body size")

	return cmd
}

func runServe(cmd *cobra.Command, _ []string) error {
	flags := cmd.Flags()
	addr, _ := flags.GetString("addr")
	modelsDir, _ := flags.GetString("models")
	logLevel, _ := flags.GetString("log-level")
	maxBytes, _ := flags.GetInt64("max-bytes")

	level, err := parseLogLevel(logLevel)
	if err != nil {
		return err
	}

	out := cmd.OutOrStdout()
	logger := slog.New(slog.NewTextHandler(cmd.ErrOrStderr(), &slog.HandlerOptions{Level: level}))

	store, err := model.LoadDir(modelsDir)
	if err != nil {
		return err
	}

	server := httpapi.New(store, httpapi.Config{
		Addr:     addr,
		MaxBytes: maxBytes,
		Logger:   logger,
	})

	fmt.Fprintln(out, server.Banner())

	// Drain in-flight requests on SIGINT or SIGTERM rather than cutting them off.
	ctx, stop := signal.NotifyContext(cmd.Context(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	if err := server.ListenAndServe(ctx); err != nil {
		return err
	}
	fmt.Fprintln(out, "stopped")
	return nil
}

func parseLogLevel(name string) (slog.Level, error) {
	switch name {
	case "debug":
		return slog.LevelDebug, nil
	case "info":
		return slog.LevelInfo, nil
	case "warn":
		return slog.LevelWarn, nil
	case "error":
		return slog.LevelError, nil
	default:
		return 0, fmt.Errorf("unknown log level %q: want debug, info, warn, or error", name)
	}
}
