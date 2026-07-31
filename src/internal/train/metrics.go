// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

package train

import (
	"fmt"
	"strings"
)

// Metrics accumulates loss and accuracy over a pass, weighting by batch size so
// a short final batch does not count as much as a full one.
type Metrics struct {
	lossSum  float64
	correct  int
	examples int
}

// Add records one batch's results.
func (m *Metrics) Add(loss float64, correct, examples int) {
	m.lossSum += loss * float64(examples)
	m.correct += correct
	m.examples += examples
}

// Loss is the mean loss per example.
func (m Metrics) Loss() float64 {
	if m.examples == 0 {
		return 0
	}
	return m.lossSum / float64(m.examples)
}

// Accuracy is the fraction of examples classified correctly.
func (m Metrics) Accuracy() float64 {
	if m.examples == 0 {
		return 0
	}
	return float64(m.correct) / float64(m.examples)
}

// Examples is the number of examples seen.
func (m Metrics) Examples() int { return m.examples }

// Reset clears the accumulator for the next pass.
func (m *Metrics) Reset() { *m = Metrics{} }

// Confusion is a confusion matrix: rows are the true class, columns are what the
// model predicted.
//
// It is worth building. "97 % accurate" is a number; a confusion matrix is the
// first genuinely interesting thing the project can say about what the network
// actually learned — that it confuses 4 with 9, and 3 with 5, and almost never
// confuses 0 with anything. Those are the pairs that look alike in handwriting,
// which is a small piece of evidence that it learned shape rather than noise.
type Confusion struct {
	counts  []int
	classes int
}

// NewConfusion builds an empty matrix for the given number of classes.
func NewConfusion(classes int) *Confusion {
	return &Confusion{counts: make([]int, classes*classes), classes: classes}
}

// Add records one prediction.
func (c *Confusion) Add(actual, predicted int) {
	if actual < 0 || actual >= c.classes || predicted < 0 || predicted >= c.classes {
		return
	}
	c.counts[actual*c.classes+predicted]++
}

// AddBatch records a batch of predictions against their true labels.
func (c *Confusion) AddBatch(actual, predicted []int) {
	for i := range actual {
		c.Add(actual[i], predicted[i])
	}
}

// At returns the count for one (actual, predicted) pair.
func (c *Confusion) At(actual, predicted int) int {
	return c.counts[actual*c.classes+predicted]
}

// RowTotal is how many examples of a class the matrix saw.
func (c *Confusion) RowTotal(actual int) int {
	total := 0
	for predicted := range c.classes {
		total += c.At(actual, predicted)
	}
	return total
}

// Total is how many predictions the matrix saw.
func (c *Confusion) Total() int {
	total := 0
	for _, v := range c.counts {
		total += v
	}
	return total
}

// Accuracy is the fraction on the diagonal.
func (c *Confusion) Accuracy() float64 {
	total := c.Total()
	if total == 0 {
		return 0
	}
	correct := 0
	for i := range c.classes {
		correct += c.At(i, i)
	}
	return float64(correct) / float64(total)
}

// WorstConfusion returns the most frequent mistake: the off-diagonal pair with
// the highest count.
func (c *Confusion) WorstConfusion() (actual, predicted, count int) {
	for a := range c.classes {
		for p := range c.classes {
			if a != p && c.At(a, p) > count {
				actual, predicted, count = a, p, c.At(a, p)
			}
		}
	}
	return actual, predicted, count
}

// String renders the matrix as a labelled grid, with the diagonal — the correct
// answers — marked so the mistakes stand out.
func (c *Confusion) String() string {
	var b strings.Builder

	b.WriteString("        predicted\n")
	b.WriteString("actual ")
	for p := range c.classes {
		fmt.Fprintf(&b, "%6d", p)
	}
	b.WriteString("      total\n")

	for a := range c.classes {
		fmt.Fprintf(&b, "%5d  ", a)
		for p := range c.classes {
			count := c.At(a, p)
			switch {
			case count == 0:
				b.WriteString("     .")
			case a == p:
				fmt.Fprintf(&b, "%5d*", count)
			default:
				fmt.Fprintf(&b, "%6d", count)
			}
		}
		fmt.Fprintf(&b, "%11d\n", c.RowTotal(a))
	}

	fmt.Fprintf(&b, "\n* correct.  overall %.2f%% of %d",
		100*c.Accuracy(), c.Total())
	if a, p, n := c.WorstConfusion(); n > 0 {
		fmt.Fprintf(&b, "\nmost common mistake: %d read as %d, %d times", a, p, n)
	}
	return b.String()
}
