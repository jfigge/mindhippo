// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Command mindhippo is the entrypoint for the mindhippo machine-learning
// runtime: a tensor engine, an autodiff implementation, a neural-network
// toolkit, and an inference server, all written from scratch in pure Go.
//
// Run `mindhippo --help` for the command tree.
package main

import (
	"fmt"
	"os"

	"github.com/jfigge/mindhippo/internal/command"
)

func main() {
	if err := command.Execute(); err != nil {
		fmt.Fprintln(os.Stderr, "mindhippo:", err)
		os.Exit(1)
	}
}
