// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package models

import (
	"fmt"
	"math/rand/v2"

	"github.com/jfigge/mindhippo/internal/model"
	"github.com/jfigge/mindhippo/internal/nn"
)

// The multi-layer perceptron: mindhippo's first real model, and the one that
// answers "what handwritten number is this?".
//
// 784 inputs (a 28x28 image flattened), one hidden layer of 128 ReLU units, ten
// outputs — one score per digit. About 101 770 parameters, which reaches roughly
// 97-98 % on MNIST after a few minutes of laptop CPU.
//
// It is deliberately the boring architecture. Feature 70's convolutional network
// will beat it, and that comparison is the lesson — so this one has to be
// genuinely well trained rather than a strawman set up to lose.
//
// # Why 128 hidden units
//
// Nothing magic. Enough capacity that the hidden layer can represent a useful
// set of stroke-like features, few enough that the model does not simply
// memorise 60 000 examples. The number is a starting point that works, not a
// tuned optimum, and that is worth saying rather than implying otherwise.

func init() {
	model.Register(model.Architecture{
		Name:        "mlp",
		Description: "Multi-layer perceptron: dense layers with ReLU between them",
		Build:       buildMLP,
		Defaults: model.Config{
			Inputs:  784,
			Outputs: 10,
			Hidden:  []int{128},
		},
	})
}

// buildMLP assembles Dense -> ReLU -> ... -> Dense.
//
// The final layer has no activation: it emits raw scores, and
// nn.CrossEntropyLoss applies the softmax internally for numerical reasons of
// its own. Adding a Softmax here would be the classic mistake.
func buildMLP(cfg model.Config, r *rand.Rand) (nn.Module, error) {
	if cfg.Inputs < 1 || cfg.Outputs < 1 {
		return nil, fmt.Errorf("mlp: inputs=%d outputs=%d, both must be positive",
			cfg.Inputs, cfg.Outputs)
	}
	for i, h := range cfg.Hidden {
		if h < 1 {
			return nil, fmt.Errorf("mlp: hidden layer %d has %d units, must be positive", i, h)
		}
	}

	var layers []nn.Module
	width := cfg.Inputs

	for _, hidden := range cfg.Hidden {
		// He initialisation, because the activation is ReLU. See nn/init.go.
		layers = append(
			layers,
			nn.NewDense(width, hidden, r, nn.WithInit(nn.HeNormal)),
			nn.ReLU{},
		)
		width = hidden
	}

	layers = append(layers, nn.NewDense(width, cfg.Outputs, r, nn.WithInit(nn.HeNormal)))
	return nn.NewSequential(layers...), nil
}
