// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package tensor

import (
	"fmt"
	"strings"
)

// Reverse-mode automatic differentiation.
//
// The whole mechanism is three ideas:
//
//  1. Every operation, as it computes its result, records what it was and what
//     it was applied to. That record is the "tape".
//  2. Each recorded operation carries a closure that knows one thing: given the
//     gradient of the final result with respect to *its output*, what is the
//     gradient with respect to *its inputs*? That is just the chain rule,
//     written once per operation.
//  3. Backward walks the tape from the result back to the leaves, calling those
//     closures in an order that guarantees a node's gradient is complete before
//     it is used.
//
// There is nothing else. No symbolic differentiation, no numerical
// approximation at runtime, no magic.

// gradEnabled controls whether operations record themselves on the tape.
//
// It is a package-level flag rather than something threaded through a context,
// because mindhippo has exactly one training loop at a time by design. If that
// ever stops being true, this is the thing to revisit — and NoGrad's save and
// restore is what makes nesting safe in the meantime.
var gradEnabled = true

// NoGrad runs fn with tape recording disabled. Use it for inference and for
// evaluation passes: without it, every forward pass over a validation set builds
// a graph that is never used and never freed until the tensors go out of scope.
//
// **NoGrad is not safe to call from several goroutines at once.** Two concurrent
// calls interleave their save and restore of the package-level flag, and the
// loser can leave recording disabled for the rest of the process — a failure
// that shows up much later, as a training run whose loss never moves.
//
// This is a real constraint rather than a theoretical one: the inference server
// serves concurrently, and it deliberately does not use NoGrad. It freezes each
// model's parameters instead, so no tape is recorded in the first place. See
// model.Store.Add. If a concurrent caller ever genuinely needs this, the fix is
// to stop building the tape at the source rather than to lock the flag.
func NoGrad(fn func()) {
	prev := gradEnabled
	gradEnabled = false
	defer func() { gradEnabled = prev }()
	fn()
}

// GradEnabled reports whether operations are currently recording.
func GradEnabled() bool { return gradEnabled }

// RequiresGrad marks a leaf as something to compute gradients for — an input
// under study, or a learnable parameter. It returns the tensor so it can be
// chained onto a constructor.
func (t *Tensor) RequiresGrad(on bool) *Tensor {
	t.requiresGrad = on
	return t
}

// NeedsGrad reports whether this tensor accumulates a gradient.
func (t *Tensor) NeedsGrad() bool { return t.requiresGrad }

// IsLeaf reports whether this tensor was created directly rather than produced
// by an operation. Leaves are what optimisers update.
func (t *Tensor) IsLeaf() bool { return len(t.parents) == 0 }

// newFromOp is the single constructor every differentiable operation funnels
// through. It wires the result into the tape — but only if recording is on and
// at least one parent actually needs a gradient, so inference builds no graph at
// all and neither does arithmetic on plain data.
//
// backward receives this node's accumulated gradient and is responsible for
// pushing contributions to the parents.
func newFromOp(shape []int, data []float32, op string, parents []*Tensor, backward func(grad []float32)) *Tensor {
	out := newRaw(shape, data)
	if !gradEnabled {
		return out
	}
	needed := false
	for _, p := range parents {
		if p.requiresGrad {
			needed = true
			break
		}
	}
	if !needed {
		return out
	}

	out.requiresGrad = true
	out.op = op
	out.parents = parents
	out.backward = func() { backward(out.grad) }
	return out
}

// ensureGrad allocates the gradient buffer on first use. Gradients are lazy
// because most tensors in a forward pass never need one.
func (t *Tensor) ensureGrad() {
	if t.grad == nil {
		t.grad = make([]float32, len(t.data))
	}
}

// accumulate adds a contribution, already reduced to this tensor's shape, into
// the gradient buffer.
//
// It **adds**. That is the single most important line in this file. A tensor
// used in two places influences the result through both, and the chain rule says
// those influences sum. Overwriting instead of adding produces a model that
// trains — just to the wrong place — and nothing anywhere will tell you.
//
// The corollary is that gradients persist between passes, which is why every
// training loop must call ZeroGrad before Backward.
func (t *Tensor) accumulate(src []float32) {
	if !t.requiresGrad {
		return
	}
	t.ensureGrad()
	for i, v := range src {
		t.grad[i] += v
	}
}

// accumulateBroadcast sums a contribution shaped `from` back down to this
// tensor's shape before accumulating it — the backward pass of broadcasting.
func (t *Tensor) accumulateBroadcast(src []float32, from []int) {
	if !t.requiresGrad {
		return
	}
	t.accumulate(unbroadcast(src, from, t.shape))
}

// topoOrder returns the nodes of the graph rooted at t in depth-first
// post-order, so every node appears after all of its parents.
func topoOrder(root *Tensor) []*Tensor {
	var order []*Tensor
	seen := make(map[*Tensor]bool)

	// Explicit stack rather than recursion: a deep network is a deep graph, and
	// blowing the Go stack inside Backward would be a poor way to find out.
	type frame struct {
		node     *Tensor
		expanded bool
	}
	stack := []frame{{node: root}}

	for len(stack) > 0 {
		f := stack[len(stack)-1]
		stack = stack[:len(stack)-1]

		if f.expanded {
			order = append(order, f.node)
			continue
		}
		if seen[f.node] {
			continue
		}
		seen[f.node] = true

		stack = append(stack, frame{node: f.node, expanded: true})
		for _, p := range f.node.parents {
			if !seen[p] {
				stack = append(stack, frame{node: p})
			}
		}
	}
	return order
}

// Backward computes the gradient of this tensor with respect to every tensor in
// the graph behind it that asked for one.
//
// It may only be called on a single-element tensor. That is not an
// implementation limit — it is what differentiation means here. The gradient of
// a vector with respect to a vector is a Jacobian matrix, and "the direction to
// nudge the weights" only has an answer when there is one number to improve.
// That number is the loss.
func (t *Tensor) Backward() error {
	if len(t.data) != 1 {
		return fmt.Errorf(
			"Backward: called on a tensor of shape %s with %d elements; "+
				"it must be a single value (reduce with Sum or Mean first) — "+
				"the gradient of a vector with respect to a vector is a matrix, not a direction",
			shapeString(t.shape), len(t.data),
		)
	}
	if !t.requiresGrad {
		return fmt.Errorf("Backward: no tensor in this graph requires a gradient " +
			"(mark the inputs or parameters with RequiresGrad(true))")
	}

	order := topoOrder(t)

	// Seed: the derivative of the result with respect to itself is 1.
	t.ensureGrad()
	t.grad[0] = 1

	// Reverse post-order is a topological order on the child->parent edges, so
	// every consumer of a node runs before the node itself. That is what makes
	// the accumulated gradient complete by the time it is used.
	for i := len(order) - 1; i >= 0; i-- {
		n := order[i]
		if n.backward != nil && n.grad != nil {
			n.backward()
		}
	}
	return nil
}

// ZeroGrad clears the gradient of every tensor in the graph behind this one.
//
// Call it before every Backward. Gradients accumulate by design (see
// accumulate), so skipping this silently sums this batch's gradient onto the
// last one's, and the model drifts in a direction that is a blend of everything
// it has ever seen.
func (t *Tensor) ZeroGrad() {
	for _, n := range topoOrder(t) {
		for i := range n.grad {
			n.grad[i] = 0
		}
	}
}

// Detach returns a tensor sharing this one's data but cut out of the graph.
// Gradients do not flow through it. Use it for metrics, for reporting, and
// wherever a value should be read without becoming part of what is optimised.
func (t *Tensor) Detach() *Tensor {
	return newRaw(t.shape, t.data)
}

// GraphString renders the computation graph behind this tensor as an indented
// tree — the first thing worth looking at when a gradient goes missing.
func (t *Tensor) GraphString() string {
	var b strings.Builder
	t.writeGraph(&b, 0, make(map[*Tensor]bool))
	return strings.TrimRight(b.String(), "\n")
}

func (t *Tensor) writeGraph(b *strings.Builder, depth int, seen map[*Tensor]bool) {
	indent := strings.Repeat("  ", depth)

	label := t.op
	if label == "" {
		label = "leaf"
	}
	fmt.Fprintf(b, "%s%s %s", indent, label, shapeString(t.shape))
	if t.requiresGrad {
		b.WriteString(" [grad]")
	}
	if seen[t] {
		b.WriteString(" (shared, shown above)\n")
		return
	}
	b.WriteString("\n")
	seen[t] = true

	for _, p := range t.parents {
		p.writeGraph(b, depth+1, seen)
	}
}
