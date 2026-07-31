// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Package command implements the mindhippo command-line interface.
//
// The CLI is the project's primary surface until feature 50 adds the HTTP
// server. Every command is constructed by a New*Command function and attached to
// the root in [NewRootCommand], so the whole tree can be built fresh — which is
// what makes it testable against a buffer instead of a terminal.
//
// Commands land here as the stages that need them arrive: train and predict in
// feature 40, model in 40, serve in 50, dataset in 30, chat in 90.
package command

import (
	"encoding/json"
	"fmt"
	"io"
	"os"

	"github.com/spf13/cobra"
)

// Output formats accepted by the persistent --format flag.
const (
	formatText = "text"
	formatJSON = "json"
)

const rootLong = `mindhippo is a machine-learning runtime written from scratch in pure Go.

Every tensor operation, every derivative, every layer, and every model in this
program is first-party code written against the Go standard library. There is no
PyTorch, no TensorFlow, no BLAS binding, no GPU — and no hosted language model
behind any of it. mindhippo trains its own small models on a laptop CPU and
serves them over HTTP.

It is an educational build. The point is not to beat anyone's benchmark; it is
that when mindhippo answers "that's a 7", you can follow the arithmetic that
produced the answer all the way down.`

// NewRootCommand builds the mindhippo command tree.
func NewRootCommand() *cobra.Command {
	root := &cobra.Command{
		Use:   "mindhippo",
		Short: "A from-scratch machine-learning runtime and inference server",
		Long:  rootLong,
		// Errors are printed once, by main, in a consistent shape. Usage on a
		// runtime error is noise — it is shown for flag and argument errors,
		// which cobra reports before RunE.
		SilenceUsage:  true,
		SilenceErrors: true,
	}

	root.PersistentFlags().String("format", formatText,
		`output format: "text" or "json"`)

	root.AddCommand(
		newVersionCommand(),
		newInfoCommand(),
	)

	return root
}

// Execute builds and runs the command tree. It returns the error rather than
// exiting so main owns the process's exit code.
func Execute() error {
	return NewRootCommand().Execute()
}

// outputFormat reads and validates the inherited --format flag.
func outputFormat(cmd *cobra.Command) (string, error) {
	format, err := cmd.Flags().GetString("format")
	if err != nil {
		return "", err
	}
	switch format {
	case formatText, formatJSON:
		return format, nil
	default:
		return "", fmt.Errorf("unknown format %q: want %q or %q", format, formatText, formatJSON)
	}
}

// writeJSON emits v as indented JSON with a trailing newline, so piping to jq
// and reading in a terminal both behave.
func writeJSON(w io.Writer, v any) error {
	enc := json.NewEncoder(w)
	enc.SetIndent("", "  ")
	return enc.Encode(v)
}

// stdout is the writer a command should print to. Going through the cobra
// command rather than os.Stdout directly is what lets tests capture output.
func stdout(cmd *cobra.Command) io.Writer {
	if out := cmd.OutOrStdout(); out != nil {
		return out
	}
	return os.Stdout
}
