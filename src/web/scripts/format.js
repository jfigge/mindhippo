// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Pure presentation helpers — no DOM.

/**
 * The confidence below which the console refuses to sound certain.
 *
 * Showing a large "8" for a 22%-confident guess is a lie the interface tells on
 * the model's behalf. Below this, the reading says so.
 */
export const CONFIDENCE_FLOOR = 0.5;

/**
 * Format a probability as a percentage.
 * @param {number} p
 */
export function percent(p) {
  if (!Number.isFinite(p)) return "–";
  if (p >= 0.9995) return "100%";
  if (p > 0 && p < 0.0005) return "<0.1%";
  return `${(p * 100).toFixed(1)}%`;
}

/**
 * Format a duration given in microseconds.
 * @param {number} micros
 */
export function duration(micros) {
  if (!Number.isFinite(micros)) return "";
  if (micros < 1000) return `${Math.round(micros)} µs`;
  return `${(micros / 1000).toFixed(1)} ms`;
}

/**
 * Describe a prediction in words, honestly.
 *
 * @param {{label: string, confidence: number}} prediction
 */
export function verdictText(prediction) {
  const { label, confidence } = prediction;
  if (confidence < CONFIDENCE_FLOOR) {
    return `Not sure — closest match is ${label}, at ${percent(confidence)}`;
  }
  return `That's a ${label}, ${percent(confidence)} confident`;
}

/**
 * Index of the largest value.
 * @param {number[]} values
 */
export function argmax(values) {
  let best = 0;
  for (let i = 1; i < values.length; i++) {
    if (values[i] > values[best]) best = i;
  }
  return best;
}

/**
 * Scale values into 0..1 by their maximum, for display only.
 *
 * Hidden-layer activations after a ReLU have no fixed upper bound — they might
 * peak at 0.3 for one drawing and 14 for another. Normalising by the maximum
 * keeps the strip legible; the absolute scale is not what the strip is for.
 *
 * @param {ArrayLike<number>} values
 * @returns {number[]}
 */
export function normalise(values) {
  let peak = 0;
  for (const v of values) peak = Math.max(peak, v);
  if (peak <= 0) return Array.from(values, () => 0);
  return Array.from(values, (v) => Math.max(0, v) / peak);
}
