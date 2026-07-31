// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"fmt"
	"os"
	"path/filepath"

	"github.com/spf13/cobra"

	"github.com/jfigge/mindhippo/internal/data"
)

// defaultDataDir is where datasets live. It is git-ignored; see .gitignore.
const defaultDataDir = "data"

func newDatasetCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "dataset",
		Short: "Fetch and inspect training datasets",
		Long: `Fetch and inspect the datasets mindhippo trains on.

Datasets are never downloaded implicitly. Library code that needs data it cannot
find reports an error naming this command; nothing in mindhippo reaches the
network except "dataset fetch", and that prints its source and licence and
verifies a checksum before writing anything.`,
	}
	cmd.AddCommand(newDatasetFetchCommand(), newDatasetInfoCommand())
	return cmd
}

func newDatasetFetchCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "fetch",
		Short: "Download MNIST into the data directory",
		Long: `Download the MNIST handwritten digit database.

Four files, about 11 MB. Each archive's SHA-256 is verified against a constant
computed from the real files before it is extracted, so a corrupted download or
a substituted mirror fails loudly rather than quietly training a model on
something else.

Running it twice is a no-op.`,
		Args: cobra.NoArgs,
		RunE: func(cmd *cobra.Command, _ []string) error {
			dir, err := cmd.Flags().GetString("dir")
			if err != nil {
				return err
			}
			return data.FetchMNIST(filepath.Join(dir, "mnist"), cmd.OutOrStdout())
		},
	}
	cmd.Flags().String("dir", envOr("MINDHIPPO_DATA", defaultDataDir), "directory to download into")
	return cmd
}

func newDatasetInfoCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "info",
		Short: "Describe a dataset on disk",
		Long: `Report what is actually in a dataset: how many examples, what shape they
are, how the classes are balanced, and the range the feature values fall in.

With --show, draw the first few examples as terminal art. That is the quickest
way to confirm the labels are attached to the images you think they are — a
transposed image or an off-by-one label offset passes every shape check ever
written and is obvious the moment you look at it.`,
		Args: cobra.NoArgs,
		RunE: runDatasetInfo,
	}
	cmd.Flags().String("dir", envOr("MINDHIPPO_DATA", defaultDataDir), "directory holding the dataset")
	cmd.Flags().String("part", string(data.Train), `which split: "train" or "test"`)
	cmd.Flags().Int("show", 0, "draw this many examples as ASCII art")
	return cmd
}

func runDatasetInfo(cmd *cobra.Command, _ []string) error {
	dir, err := cmd.Flags().GetString("dir")
	if err != nil {
		return err
	}
	part, err := cmd.Flags().GetString("part")
	if err != nil {
		return err
	}
	show, err := cmd.Flags().GetInt("show")
	if err != nil {
		return err
	}
	format, err := outputFormat(cmd)
	if err != nil {
		return err
	}

	// Accept either the data root (which holds mnist/) or the dataset directory
	// itself, so --dir works with both `data` and `src/testdata/mnist-subset`.
	root := dir
	if _, statErr := os.Stat(filepath.Join(dir, "mnist")); statErr == nil {
		root = filepath.Join(dir, "mnist")
	}

	ds, err := data.LoadMNIST(root, data.Part(part))
	if err != nil {
		return err
	}

	summary := datasetSummary(ds)
	out := cmd.OutOrStdout()

	if format == formatJSON {
		return writeJSON(out, summary)
	}

	fmt.Fprintf(out, "name:       %s\n", summary.Name)
	fmt.Fprintf(out, "examples:   %d\n", summary.Examples)
	fmt.Fprintf(out, "shape:      %v\n", summary.Shape)
	fmt.Fprintf(out, "classes:    %d\n", summary.Classes)
	fmt.Fprintf(out, "transform:  %s\n", summary.Transform)
	fmt.Fprintf(out, "value range: [%g, %g]\n", summary.Min, summary.Max)
	fmt.Fprintln(out, "class balance:")
	for class, count := range summary.ClassCounts {
		fmt.Fprintf(out, "  %d: %d\n", class, count)
	}

	for i := range min(show, ds.Len()) {
		art, renderErr := data.RenderExample(ds, i)
		if renderErr != nil {
			return renderErr
		}
		fmt.Fprintf(out, "\n%s\n", art)
	}
	return nil
}

// summary is the machine-readable shape of `dataset info`.
type summary struct {
	Name        string  `json:"name"`
	Examples    int     `json:"examples"`
	Shape       []int   `json:"shape"`
	Classes     int     `json:"classes"`
	Transform   string  `json:"transform"`
	ClassCounts []int   `json:"class_counts"`
	Min         float32 `json:"min"`
	Max         float32 `json:"max"`
}

func datasetSummary(ds *data.TensorDataset) summary {
	values := ds.Features().Data()
	lo, hi := values[0], values[0]
	for _, v := range values {
		lo, hi = min(lo, v), max(hi, v)
	}

	return summary{
		Name:        ds.Name(),
		Examples:    ds.Len(),
		Shape:       ds.Shape(),
		Classes:     ds.Classes(),
		Transform:   ds.Transform(),
		ClassCounts: data.ClassCounts(ds),
		Min:         lo,
		Max:         hi,
	}
}

// envOr returns the environment variable's value, or fallback when it is unset.
func envOr(key, fallback string) string {
	if v := os.Getenv(key); v != "" {
		return v
	}
	return fallback
}
