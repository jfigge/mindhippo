// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"fmt"
	"os"
	"path/filepath"
	"text/tabwriter"

	"github.com/spf13/cobra"

	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
)

func newModelCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "model",
		Short: "Inspect trained model files",
	}
	cmd.AddCommand(newModelInspectCommand(), newModelListCommand(), newModelArchCommand())
	return cmd
}

func newModelInspectCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "inspect <model.mh>",
		Short: "Describe a model file without loading its weights",
		Long: `Print a model's architecture, provenance and metrics.

Only the header is read. That is the point of putting a self-describing header
at the front of the file: inspecting a model is instant however large it is, and
tells you what it was trained on, with what settings, from what seed, and how
well it did.`,
		Args: cobra.ExactArgs(1),
		RunE: runModelInspect,
	}
}

func runModelInspect(cmd *cobra.Command, args []string) error {
	format, err := outputFormat(cmd)
	if err != nil {
		return err
	}

	header, err := model.ReadHeaderFile(args[0])
	if err != nil {
		return err
	}
	out := cmd.OutOrStdout()

	if format == formatJSON {
		return writeJSON(out, header)
	}

	info, err := os.Stat(args[0])
	if err != nil {
		return err
	}

	p := header.Provenance
	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)

	fmt.Fprintf(tw, "file:\t%s (%s)\n", args[0], humanBytes(info.Size()))
	fmt.Fprintf(tw, "architecture:\t%s\n", header.Architecture)
	fmt.Fprintf(tw, "shape:\t%d inputs -> %v -> %d outputs\n",
		header.Config.Inputs, header.Config.Hidden, header.Config.Outputs)
	fmt.Fprintf(tw, "parameters:\t%d\n", header.ParameterCount())
	fmt.Fprintf(tw, "transform:\t%s\n", header.Transform)
	fmt.Fprintf(tw, "classes:\t%v\n", header.Classes)
	fmt.Fprintln(tw, "\ntrained on:\t"+p.Dataset)
	fmt.Fprintf(tw, "examples:\t%d\n", p.Examples)
	fmt.Fprintf(tw, "epochs:\t%d (batch %d)\n", p.Epochs, p.BatchSize)
	fmt.Fprintf(tw, "optimizer:\t%s at lr %g\n", p.Optimizer, p.LearningRate)
	fmt.Fprintf(tw, "seed:\t%d\n", p.Seed)
	fmt.Fprintf(tw, "built by:\tmindhippo %s (%s)\n", p.MindhippoVer, p.Commit)
	fmt.Fprintf(tw, "created:\t%s\n", p.CreatedAt.Format("2006-01-02 15:04:05 MST"))
	fmt.Fprintf(tw, "train time:\t%.1fs\n", p.TrainSeconds)
	fmt.Fprintf(tw, "\ntrain accuracy:\t%.2f%% (loss %.4f)\n", 100*p.TrainAccuracy, p.TrainLoss)
	fmt.Fprintf(tw, "test accuracy:\t%.2f%% (loss %.4f)\n", 100*p.TestAccuracy, p.TestLoss)

	fmt.Fprintln(tw, "\ntensors:")
	for _, t := range header.Tensors {
		fmt.Fprintf(tw, "  %s\t%v\t%d values\n", t.Name, t.Shape, t.Length)
	}
	return tw.Flush()
}

func newModelListCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "list [directory]",
		Short: "List the model files in a directory",
		Args:  cobra.MaximumNArgs(1),
		RunE:  runModelList,
	}
}

func runModelList(cmd *cobra.Command, args []string) error {
	dir := "build"
	if len(args) == 1 {
		dir = args[0]
	}

	format, err := outputFormat(cmd)
	if err != nil {
		return err
	}

	matches, err := filepath.Glob(filepath.Join(dir, "*.mh"))
	if err != nil {
		return err
	}

	type entry struct {
		Path         string  `json:"path"`
		Architecture string  `json:"architecture"`
		Parameters   int     `json:"parameters"`
		TestAccuracy float64 `json:"test_accuracy"`
		Error        string  `json:"error,omitempty"`
	}

	entries := make([]entry, 0, len(matches))
	for _, path := range matches {
		header, headerErr := model.ReadHeaderFile(path)
		if headerErr != nil {
			// One unreadable file should not hide the rest.
			entries = append(entries, entry{Path: path, Error: headerErr.Error()})
			continue
		}
		entries = append(entries, entry{
			Path:         path,
			Architecture: header.Architecture,
			Parameters:   header.ParameterCount(),
			TestAccuracy: header.Provenance.TestAccuracy,
		})
	}

	out := cmd.OutOrStdout()
	if format == formatJSON {
		return writeJSON(out, entries)
	}

	if len(entries) == 0 {
		fmt.Fprintf(out, "no .mh files in %s\n", dir)
		return nil
	}

	tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
	fmt.Fprintln(tw, "MODEL\tARCHITECTURE\tPARAMETERS\tTEST ACCURACY")
	for _, e := range entries {
		if e.Error != "" {
			fmt.Fprintf(tw, "%s\t-\t-\t(unreadable: %s)\n", e.Path, e.Error)
			continue
		}
		fmt.Fprintf(tw, "%s\t%s\t%d\t%.2f%%\n",
			e.Path, e.Architecture, e.Parameters, 100*e.TestAccuracy)
	}
	return tw.Flush()
}

func newModelArchCommand() *cobra.Command {
	return &cobra.Command{
		Use:   "architectures",
		Short: "List the architectures this build can train and load",
		Long: `List the registered architectures.

A model file names one of these; the registry builds it. Nothing about a
model's structure is ever constructed from file contents, which is what makes
loading an untrusted .mh safe.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			format, err := outputFormat(cmd)
			if err != nil {
				return err
			}
			out := cmd.OutOrStdout()

			names := model.Architectures()
			if format == formatJSON {
				return writeJSON(out, names)
			}

			tw := tabwriter.NewWriter(out, 0, 0, 2, ' ', 0)
			fmt.Fprintln(tw, "NAME\tDEFAULT SHAPE\tDESCRIPTION")
			for _, name := range names {
				a, _ := model.Lookup(name)
				fmt.Fprintf(tw, "%s\t%d -> %v -> %d\t%s\n",
					a.Name, a.Defaults.Inputs, a.Defaults.Hidden, a.Defaults.Outputs, a.Description)
			}
			return tw.Flush()
		},
	}
}

// humanBytes renders a size the way a person reads one.
func humanBytes(n int64) string {
	const unit = 1024
	if n < unit {
		return fmt.Sprintf("%d B", n)
	}
	div, exp := int64(unit), 0
	for size := n / unit; size >= unit; size /= unit {
		div *= unit
		exp++
	}
	return fmt.Sprintf("%.1f %cB", float64(n)/float64(div), "KMGT"[exp])
}
