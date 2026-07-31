// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package nn

import (
	"math"

	"github.com/jfigge/mindhippo/internal/tensor"
)

// Optimisers.
//
// Backward fills in every parameter's gradient — the direction in which the loss
// increases fastest. An optimiser decides what to do with that. The naive answer
// is "take a small step the other way", and everything else in this file is a
// refinement of that one idea.

// Optimizer updates a set of parameters from their accumulated gradients.
type Optimizer interface {
	// Step applies one update to every parameter.
	Step()
	// ZeroGrad clears the parameters' gradients, ready for the next backward
	// pass.
	ZeroGrad()
	// LearningRate reports the current step size.
	LearningRate() float32
	// SetLearningRate changes it, for schedules and warmup.
	SetLearningRate(lr float32)
}

// zeroGradOf clears every parameter's gradient.
//
// Only the parameters need clearing, not the whole graph: the intermediate
// tensors of a forward pass are freshly allocated each time and start with no
// gradient at all. Parameters are the tensors that persist between steps, and
// therefore the only ones that can carry a stale gradient into the next one.
func zeroGradOf(params []*tensor.Tensor) {
	for _, p := range params {
		for i := range p.Grad() {
			p.Grad()[i] = 0
		}
	}
}

// SGD is stochastic gradient descent, optionally with momentum and weight decay.
//
//	plain:     p -= lr · g
//	momentum:  v  = μ·v + g ;  p -= lr · v
//
// # What momentum buys
//
// Plain descent treats each step independently, so in a narrow valley — steep
// across, shallow along — it oscillates between the walls and creeps along the
// floor. Momentum accumulates a running average of recent gradients: the
// oscillating components cancel out, the consistent component along the floor
// builds up, and progress accelerates in the direction that has been paying off.
// The physical analogy is exact enough to be useful — it is a ball with inertia
// rather than a point that teleports downhill.
type SGD struct {
	params []*tensor.Tensor

	LR          float32
	Momentum    float32 // 0 disables; 0.9 is the usual choice
	WeightDecay float32 // L2 penalty pulling weights toward zero

	velocity [][]float32
}

// NewSGD builds a plain gradient-descent optimiser over params.
func NewSGD(params []*tensor.Tensor, lr float32) *SGD {
	return &SGD{params: params, LR: lr, velocity: buffers(params)}
}

// WithMomentum sets the momentum coefficient and returns the optimiser.
func (o *SGD) WithMomentum(m float32) *SGD { o.Momentum = m; return o }

// WithWeightDecay sets the L2 penalty and returns the optimiser.
func (o *SGD) WithWeightDecay(wd float32) *SGD { o.WeightDecay = wd; return o }

// Step applies one update.
func (o *SGD) Step() {
	for i, p := range o.params {
		grads := p.Grad()
		if grads == nil {
			continue // this parameter took no part in the last forward pass
		}
		data := p.Data()

		for j, g := range grads {
			if o.WeightDecay != 0 {
				// L2 regularisation: the derivative of (λ/2)·p² is λ·p, so it
				// enters as a gradient pulling every weight toward zero.
				g += o.WeightDecay * data[j]
			}
			if o.Momentum != 0 {
				o.velocity[i][j] = o.Momentum*o.velocity[i][j] + g
				g = o.velocity[i][j]
			}
			data[j] -= o.LR * g
		}
	}
}

// ZeroGrad clears the parameters' gradients.
func (o *SGD) ZeroGrad() { zeroGradOf(o.params) }

// LearningRate reports the current step size.
func (o *SGD) LearningRate() float32 { return o.LR }

// SetLearningRate changes the step size.
func (o *SGD) SetLearningRate(lr float32) { o.LR = lr }

// Adam adapts the step size per parameter, which is why it works well with far
// less tuning than SGD.
//
//	m = β₁·m + (1-β₁)·g          first moment  — a smoothed gradient
//	v = β₂·v + (1-β₂)·g²         second moment — a smoothed squared gradient
//	m̂ = m / (1-β₁ᵗ),  v̂ = v / (1-β₂ᵗ)          bias correction
//	p -= lr · m̂ / (√v̂ + ε)
//
// # The idea
//
// Dividing by √v̂ makes each parameter's step roughly scale-free: a weight whose
// gradient is consistently tiny still moves, and one whose gradient is large and
// erratic is damped. So a single learning rate can suit parameters whose natural
// scales differ by orders of magnitude — which, in a deep network, they do.
//
// # Why bias correction is not optional
//
// m and v start at zero, so early on they are biased badly toward zero — the
// first step's m is only (1-β₁)·g, a twentieth of the gradient at β₁=0.9.
// Dividing by (1-β₁ᵗ) removes exactly that bias. Without it the first few dozen
// updates are far too small, which looks indistinguishable from a learning rate
// set too low.
type Adam struct {
	params []*tensor.Tensor

	LR          float32
	Beta1       float32
	Beta2       float32
	Eps         float32
	WeightDecay float32

	m, v [][]float32
	step int
}

// Adam's defaults, from Kingma & Ba (2015). They are unusually robust; reach for
// the learning rate before touching the betas.
const (
	DefaultAdamLR    = 1e-3
	DefaultAdamBeta1 = 0.9
	DefaultAdamBeta2 = 0.999
	DefaultAdamEps   = 1e-8
)

// NewAdam builds an Adam optimiser over params with the standard defaults.
func NewAdam(params []*tensor.Tensor, lr float32) *Adam {
	return &Adam{
		params: params,
		LR:     lr,
		Beta1:  DefaultAdamBeta1,
		Beta2:  DefaultAdamBeta2,
		Eps:    DefaultAdamEps,
		m:      buffers(params),
		v:      buffers(params),
	}
}

// WithWeightDecay sets the L2 penalty and returns the optimiser.
func (o *Adam) WithWeightDecay(wd float32) *Adam { o.WeightDecay = wd; return o }

// Step applies one update.
func (o *Adam) Step() {
	o.step++

	// Bias correction depends only on the step number, so it is computed once.
	correction1 := float32(1 - math.Pow(float64(o.Beta1), float64(o.step)))
	correction2 := float32(1 - math.Pow(float64(o.Beta2), float64(o.step)))

	for i, p := range o.params {
		grads := p.Grad()
		if grads == nil {
			continue
		}
		data := p.Data()

		for j, g := range grads {
			if o.WeightDecay != 0 {
				g += o.WeightDecay * data[j]
			}

			o.m[i][j] = o.Beta1*o.m[i][j] + (1-o.Beta1)*g
			o.v[i][j] = o.Beta2*o.v[i][j] + (1-o.Beta2)*g*g

			mHat := o.m[i][j] / correction1
			vHat := o.v[i][j] / correction2

			data[j] -= o.LR * mHat / (float32(math.Sqrt(float64(vHat))) + o.Eps)
		}
	}
}

// ZeroGrad clears the parameters' gradients.
func (o *Adam) ZeroGrad() { zeroGradOf(o.params) }

// LearningRate reports the current step size.
func (o *Adam) LearningRate() float32 { return o.LR }

// SetLearningRate changes the step size.
func (o *Adam) SetLearningRate(lr float32) { o.LR = lr }

// buffers allocates one zeroed slice per parameter, matching its size — the
// per-parameter state momentum and Adam carry between steps.
func buffers(params []*tensor.Tensor) [][]float32 {
	out := make([][]float32, len(params))
	for i, p := range params {
		out[i] = make([]float32, p.Len())
	}
	return out
}
