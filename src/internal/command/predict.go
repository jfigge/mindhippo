// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"sort"
	"time"

	"github.com/spf13/cobra"

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/tensor"
)

func newPredictCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "predict [image]",
		Short: "Classify an image with a trained model",
		Long: `Classify a handwritten digit.

Give it a PNG or JPEG, or "-" for standard input. The image is put through the
same preprocessing the training data went through — cropped to its ink, scaled
to a 20x20 box, and centred by centre of mass in a 28x28 field — because a
model trained on MNIST has never seen a digit that fills the frame or sits in a
corner, and will confidently produce nonsense for one that does.

With --dataset-index, classify an example straight out of a dataset instead,
which needs no image file at all.`,
		Args: cobra.MaximumNArgs(1),
		RunE: runPredict,
	}

	cmd.Flags().String("model", "", "path to a .mh model file (required)")
	cmd.Flags().Int("top-k", 3, "how many candidates to list")
	cmd.Flags().Int("dataset-index", -1, "classify this example from the dataset instead of an image")
	cmd.Flags().String("data", defaultDataDir, "directory holding the dataset")
	cmd.Flags().String("part", string(data.Test), `dataset split to index into: "train" or "test"`)
	cmd.Flags().Bool("show", false, "draw the input as it reaches the model")
	_ = cmd.MarkFlagRequired("model")

	return cmd
}

// prediction is one classification result.
type prediction struct {
	Class       int       `json:"class"`
	Label       string    `json:"label"`
	Confidence  float64   `json:"confidence"`
	Probability []float64 `json:"probabilities"`
	Micros      int64     `json:"inference_micros"`
}

func runPredict(cmd *cobra.Command, args []string) error {
	flags := cmd.Flags()
	modelPath, _ := flags.GetString("model")
	topK, _ := flags.GetInt("top-k")
	index, _ := flags.GetInt("dataset-index")
	dataDir, _ := flags.GetString("data")
	part, _ := flags.GetString("part")
	show, _ := flags.GetBool("show")

	format, err := outputFormat(cmd)
	if err != nil {
		return err
	}
	out := cmd.OutOrStdout()

	module, header, err := model.LoadFile(modelPath)
	if err != nil {
		return err
	}

	input, err := resolveInput(args, index, dataDir, part)
	if err != nil {
		return err
	}

	if show {
		art, renderErr := data.RenderASCII(input, data.MNISTWidth, data.MNISTHeight)
		if renderErr != nil {
			return renderErr
		}
		fmt.Fprintf(out, "%s\n\n", art)
	}

	result := classify(module, input, header)

	if format == formatJSON {
		return writeJSON(out, result)
	}

	fmt.Fprintf(out, "prediction: %s  (%.2f%% confident, %dus)\n",
		result.Label, 100*result.Confidence, result.Micros)

	ranked := rankClasses(result.Probability, header.Classes)
	for _, c := range ranked[:min(topK, len(ranked))] {
		fmt.Fprintf(out, "  %-4s %6.2f%%  %s\n", c.label, 100*c.probability, bar(c.probability))
	}
	return nil
}

// resolveInput produces the 784-value input, from an image file, standard
// input, or a dataset index.
func resolveInput(args []string, index int, dataDir, part string) (*tensor.Tensor, error) {
	if index >= 0 {
		root := dataDir
		if !hasMNISTFiles(root) {
			root = filepath.Join(dataDir, "mnist")
		}
		ds, err := data.LoadMNIST(root, data.Part(part))
		if err != nil {
			return nil, err
		}
		if index >= ds.Len() {
			return nil, fmt.Errorf("index %d is out of range for %d examples", index, ds.Len())
		}
		x, _ := ds.Example(index)
		return x.Reshape(1, x.Len()), nil
	}

	if len(args) == 0 {
		return nil, fmt.Errorf("give an image path, \"-\" for standard input, or --dataset-index")
	}

	if args[0] == "-" {
		return data.PrepareImageFrom(os.Stdin)
	}

	f, err := os.Open(args[0])
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	return data.PrepareImageFrom(f)
}

// classify runs one forward pass and turns the scores into probabilities.
func classify(module nn.Module, input *tensor.Tensor, header *model.Header) prediction {
	var logits *tensor.Tensor
	start := time.Now()
	tensor.NoGrad(func() {
		logits = module.Forward(input)
	})
	elapsed := time.Since(start)

	// Softmax here, not in the model: the training loss fuses its own in, so the
	// network emits raw scores. This is where they become readable.
	probs := nn.NewSoftmax(1).Forward(logits)

	values := make([]float64, probs.Len())
	best := 0
	for i, v := range probs.Data() {
		values[i] = float64(v)
		if v > probs.Data()[best] {
			best = i
		}
	}

	return prediction{
		Class:       best,
		Label:       classLabel(header, best),
		Confidence:  values[best],
		Probability: values,
		Micros:      elapsed.Microseconds(),
	}
}

func classLabel(header *model.Header, class int) string {
	if class < len(header.Classes) {
		return header.Classes[class]
	}
	return fmt.Sprint(class)
}

type rankedClass struct {
	label       string
	probability float64
}

func rankClasses(probs []float64, labels []string) []rankedClass {
	ranked := make([]rankedClass, len(probs))
	for i, p := range probs {
		label := fmt.Sprint(i)
		if i < len(labels) {
			label = labels[i]
		}
		ranked[i] = rankedClass{label: label, probability: p}
	}
	sort.SliceStable(ranked, func(i, j int) bool {
		return ranked[i].probability > ranked[j].probability
	})
	return ranked
}

// bar draws a proportional bar, so a confidence is legible at a glance.
func bar(fraction float64) string {
	const width = 32
	filled := int(fraction*width + 0.5)
	return string(slices.Repeat([]byte("#"), max(filled, 0))) +
		string(slices.Repeat([]byte("."), max(width-filled, 0)))
}

// ensureDir creates a directory if it is missing.
func ensureDir(path string) error { return os.MkdirAll(path, 0o755) }
