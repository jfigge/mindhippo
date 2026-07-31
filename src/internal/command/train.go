// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package command

import (
	"fmt"
	"io"
	"math/rand/v2"
	"path/filepath"
	"time"

	"github.com/spf13/cobra"

	"github.com/jfigge/mindhippo/internal/data"
	"github.com/jfigge/mindhippo/internal/model"
	_ "github.com/jfigge/mindhippo/internal/models" // register the architectures
	"github.com/jfigge/mindhippo/internal/nn"
	"github.com/jfigge/mindhippo/internal/train"
	"github.com/jfigge/mindhippo/internal/version"
)

func newTrainCommand() *cobra.Command {
	cmd := &cobra.Command{
		Use:   "train [architecture]",
		Short: "Train a model on MNIST",
		Long: `Train a model and write it to a .mh file.

The run is reproducible: the same --seed, data and settings produce the same
weights and the same final accuracy, every time. That is what makes "did that
change help?" an answerable question.

The held-out set is reported after every epoch and used for nothing else. No
early stopping on it, no setting chosen by it — the moment a test number changes
what the model does, it stops measuring generalisation.`,
		Args: cobra.MaximumNArgs(1),
		RunE: runTrain,
	}

	cmd.Flags().String("data", defaultDataDir, "directory holding the dataset")
	cmd.Flags().String("out", "", "where to write the model (default build/<arch>.mh)")
	cmd.Flags().Int("epochs", 15, "passes over the training set")
	cmd.Flags().Int("batch", 64, "examples per gradient step")
	cmd.Flags().Float32("lr", nn.DefaultAdamLR, "learning rate")
	cmd.Flags().Uint64("seed", 42, "random seed; the same seed reproduces the run exactly")
	cmd.Flags().IntSlice("hidden", nil, "hidden layer sizes (default: the architecture's own)")
	cmd.Flags().Int("limit", 0, "train on only the first N examples (for a quick smoke run)")

	return cmd
}

func runTrain(cmd *cobra.Command, args []string) error {
	arch := "mlp"
	if len(args) == 1 {
		arch = args[0]
	}

	flags := cmd.Flags()
	dataDir, _ := flags.GetString("data")
	outPath, _ := flags.GetString("out")
	epochs, _ := flags.GetInt("epochs")
	batch, _ := flags.GetInt("batch")
	lr, _ := flags.GetFloat32("lr")
	seed, _ := flags.GetUint64("seed")
	hidden, _ := flags.GetIntSlice("hidden")
	limit, _ := flags.GetInt("limit")

	out := cmd.OutOrStdout()

	architecture, ok := model.Lookup(arch)
	if !ok {
		return fmt.Errorf("unknown architecture %q; this build knows %v", arch, model.Architectures())
	}

	trainSet, testSet, err := loadTrainingData(dataDir, limit)
	if err != nil {
		return err
	}

	cfg := architecture.Defaults
	if len(hidden) > 0 {
		cfg.Hidden = hidden
	}

	// One seeded source for the weights; the training loop seeds its own for the
	// batch order. Both come from --seed, so the whole run is reproducible.
	weightSource := rand.New(rand.NewPCG(seed, seed^0x2545f4914f6cdd1d))
	module, err := model.Build(arch, cfg, weightSource)
	if err != nil {
		return err
	}

	fmt.Fprintf(out, "%s\n\n", nn.Summary(module))
	fmt.Fprintf(out, "training on %d examples, evaluating on %d\n",
		trainSet.Len(), testSet.Len())
	fmt.Fprintf(out, "epochs %d · batch %d · lr %g · seed %d\n\n", epochs, batch, lr, seed)

	optimizer := nn.NewAdam(module.Parameters(), lr)
	trainer := &train.Trainer{
		Model:     module,
		Optimizer: optimizer,
		Reporter:  &terminalReporter{out: out},
	}

	result, err := trainer.Fit(trainSet, testSet, train.Config{
		Epochs:    epochs,
		BatchSize: batch,
		Seed:      seed,
	})
	if err != nil {
		return err
	}

	fmt.Fprintf(out, "\n%s\n", result.Confusion)

	if outPath == "" {
		outPath = filepath.Join("build", arch+".mh")
	}
	if err := saveTrained(outPath, module, arch, cfg, trainSet, result, epochs, batch, lr, seed); err != nil {
		return err
	}

	final := result.Final()
	fmt.Fprintf(out, "\nwrote %s\n", outPath)
	fmt.Fprintf(out, "final: test accuracy %.2f%%, test loss %.4f, %s total\n",
		100*final.Eval.Accuracy(), final.Eval.Loss(), result.Duration.Round(time.Millisecond))
	return nil
}

// loadTrainingData loads MNIST, optionally trimmed to the first N examples.
func loadTrainingData(dir string, limit int) (train, test data.Dataset, err error) {
	root := dir
	if !hasMNISTFiles(root) {
		root = filepath.Join(dir, "mnist")
	}

	trainSet, err := data.LoadMNIST(root, data.Train)
	if err != nil {
		return nil, nil, err
	}
	testSet, err := data.LoadMNIST(root, data.Test)
	if err != nil {
		return nil, nil, err
	}

	if limit <= 0 {
		return trainSet, testSet, nil
	}
	return trimmed(trainSet, limit), trimmed(testSet, limit), nil
}

func hasMNISTFiles(dir string) bool {
	_, err := data.LoadMNIST(dir, data.Train)
	return err == nil
}

// trimmed takes the first n examples of a dataset, or all of them if it is
// smaller.
func trimmed(ds data.Dataset, n int) data.Dataset {
	if n >= ds.Len() {
		return ds
	}
	indices := make([]int, n)
	for i := range indices {
		indices[i] = i
	}
	sub, err := data.NewSubset(ds, indices, ds.Name())
	if err != nil {
		return ds
	}
	return sub
}

// saveTrained writes the model with a full provenance record.
func saveTrained(
	path string, module nn.Module, arch string, cfg model.Config,
	trainSet data.Dataset, result *train.Result,
	epochs, batch int, lr float32, seed uint64,
) error {
	final := result.Final()

	transform := "none"
	if t, ok := trainSet.(data.Transformer); ok {
		transform = t.Transform()
	}

	classes := make([]string, cfg.Outputs)
	for i := range classes {
		classes[i] = fmt.Sprint(i)
	}

	header := model.Header{
		Architecture: arch,
		Config:       cfg,
		Transform:    transform,
		Classes:      classes,
		Provenance: model.Provenance{
			Dataset:       trainSet.Name(),
			Examples:      trainSet.Len(),
			Epochs:        epochs,
			BatchSize:     batch,
			Optimizer:     "adam",
			LearningRate:  lr,
			Seed:          seed,
			MindhippoVer:  version.Version,
			Commit:        version.Commit,
			CreatedAt:     time.Now().UTC(),
			TrainSeconds:  result.Duration.Seconds(),
			TrainLoss:     final.Train.Loss(),
			TrainAccuracy: final.Train.Accuracy(),
			TestLoss:      final.Eval.Loss(),
			TestAccuracy:  final.Eval.Accuracy(),
		},
	}

	if dir := filepath.Dir(path); dir != "." {
		if err := ensureDir(dir); err != nil {
			return err
		}
	}
	return model.SaveFile(path, module, header)
}

// terminalReporter prints one line per epoch.
type terminalReporter struct{ out io.Writer }

func (r *terminalReporter) EpochDone(epoch int, e train.EpochResult) {
	fmt.Fprintf(r.out,
		"epoch %3d  train loss %.4f acc %6.2f%%   test loss %.4f acc %6.2f%%   %5.1fs  %.0f ex/s\n",
		epoch,
		e.Train.Loss(), 100*e.Train.Accuracy(),
		e.Eval.Loss(), 100*e.Eval.Accuracy(),
		e.Duration.Seconds(), e.ExamplesPS)
}
