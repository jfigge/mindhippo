// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"math"
	"math/rand/v2"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Weight initialisation.
//
// It is tempting to treat the starting values as arbitrary — the network is
// going to learn better ones, after all. They are not arbitrary, and getting
// them wrong produces a network that trains badly for reasons that look exactly
// like a bad learning rate.
//
// # Why the scale matters
//
// A dense layer computes y = x·W. If x has n components each with variance σ²,
// and the weights are independent with variance w², then each output has
// variance n·σ²·w². Stack ten such layers and the signal's variance is
// multiplied by (n·w²) ten times over: if that factor is above 1 the activations
// explode, and if it is below 1 they decay to nothing. Either way the gradient,
// which travels the same path in reverse, does the same thing.
//
// So choose w² ≈ 1/n and the variance stays put. That is the whole idea, and
// both schemes below are refinements of it:
//
//   - **Xavier/Glorot** uses 2/(fan_in + fan_out), balancing the forward and
//     backward passes. It assumes the activation is roughly linear near zero,
//     which tanh and sigmoid are.
//   - **He/Kaiming** uses 2/fan_in. ReLU zeroes half its inputs, halving the
//     variance, so the extra factor of 2 compensates. Use it with ReLU.
//
// Biases start at zero: there is no symmetry to break, since the weights have
// already broken it.

// Initializer produces a parameter tensor of the given shape.
//
// The shape convention is (fan_in, fan_out) — mindhippo is batch-first, so a
// dense layer's weight matrix multiplies on the right.
type Initializer func(r *rand.Rand, shape ...int) *tensor.Tensor

// fans returns the fan-in and fan-out implied by a parameter shape.
func fans(shape []int) (in, out float64) {
	switch len(shape) {
	case 0:
		return 1, 1
	case 1:
		return float64(shape[0]), float64(shape[0])
	default:
		return float64(shape[0]), float64(shape[1])
	}
}

// XavierNormal draws from N(0, 2/(fan_in + fan_out)). Use it with tanh or
// sigmoid activations.
func XavierNormal(r *rand.Rand, shape ...int) *tensor.Tensor {
	in, out := fans(shape)
	std := math.Sqrt(2 / (in + out))
	return tensor.Randn(r, shape...).MulScalar(float32(std))
}

// XavierUniform draws uniformly from [-limit, limit] with limit chosen to give
// the same variance as XavierNormal. A uniform distribution over [-a, a] has
// variance a²/3, so a = sqrt(6/(fan_in + fan_out)).
func XavierUniform(r *rand.Rand, shape ...int) *tensor.Tensor {
	in, out := fans(shape)
	limit := math.Sqrt(6 / (in + out))
	return uniform(r, float32(limit), shape...)
}

// HeNormal draws from N(0, 2/fan_in). Use it with ReLU — the factor of 2
// compensates for ReLU discarding half the signal.
func HeNormal(r *rand.Rand, shape ...int) *tensor.Tensor {
	in, _ := fans(shape)
	std := math.Sqrt(2 / in)
	return tensor.Randn(r, shape...).MulScalar(float32(std))
}

// HeUniform is HeNormal's uniform counterpart, with limit sqrt(6/fan_in).
func HeUniform(r *rand.Rand, shape ...int) *tensor.Tensor {
	in, _ := fans(shape)
	limit := math.Sqrt(6 / in)
	return uniform(r, float32(limit), shape...)
}

// Zeros initialises everything to zero. Correct for biases, catastrophic for
// weights: every unit in a layer would compute the same thing and receive the
// same gradient forever, so the layer would behave as though it had one unit.
func Zeros(_ *rand.Rand, shape ...int) *tensor.Tensor {
	return tensor.Zeros(shape...)
}

// Constant initialises everything to v. Useful for tests, where reproducible
// beats realistic.
func Constant(v float32) Initializer {
	return func(_ *rand.Rand, shape ...int) *tensor.Tensor {
		return tensor.Full(v, shape...)
	}
}

func uniform(r *rand.Rand, limit float32, shape ...int) *tensor.Tensor {
	// Rand gives [0, 1); map it to [-limit, limit).
	return tensor.Rand(r, shape...).MulScalar(2 * limit).AddScalar(-limit)
}
