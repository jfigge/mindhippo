// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

import { argmax, duration, normalise, percent, verdictText, CONFIDENCE_FLOOR } from "./format.js";

/**
 * The probability chart: one row per class, in class order.
 *
 * Sorted by class rather than by probability on purpose. Sorting by probability
 * makes the rows leap about as you draw, and comparing "is the 3 rising?" across
 * frames becomes impossible. A fixed order lets you watch a single bar.
 */
export class Chart {
  /** @param {HTMLElement} host */
  constructor(host) {
    this.host = host;
    this.rows = [];
  }

  /** Build one row per class label. */
  setClasses(labels) {
    this.host.replaceChildren();
    this.rows = labels.map((label) => {
      const row = document.createElement("div");
      row.className = "chart-row";

      const name = document.createElement("span");
      name.className = "chart-label";
      name.textContent = label;

      const track = document.createElement("div");
      track.className = "chart-track";
      const fill = document.createElement("div");
      fill.className = "chart-fill";
      track.append(fill);

      const value = document.createElement("span");
      value.className = "chart-value";
      value.textContent = "–";

      row.append(name, track, value);
      this.host.append(row);
      return { row, fill, value };
    });
  }

  /** @param {number[]} probabilities */
  update(probabilities) {
    const winner = argmax(probabilities);
    this.rows.forEach((row, i) => {
      const p = probabilities[i] ?? 0;
      row.fill.style.width = `${(p * 100).toFixed(2)}%`;
      row.value.textContent = percent(p);
      row.row.classList.toggle("chart-row--winner", i === winner);
    });
  }

  /** Return every bar to its empty state. */
  reset() {
    for (const row of this.rows) {
      row.fill.style.width = "0";
      row.value.textContent = "–";
      row.row.classList.remove("chart-row--winner");
    }
  }
}

/**
 * The large digit, the confidence line, and the screen-reader announcement.
 */
export class Verdict {
  constructor({ digit, confidence, timing, live, container }) {
    this.digit = digit;
    this.confidence = confidence;
    this.timing = timing;
    this.live = live;
    this.container = container;
  }

  /** @param {{label: string, confidence: number, inference_micros: number}} result */
  show(result) {
    const unsure = result.confidence < CONFIDENCE_FLOOR;

    this.digit.textContent = result.label;
    this.confidence.textContent = verdictText(result);
    this.timing.textContent = `forward pass ${duration(result.inference_micros)}`;
    this.container.classList.toggle("verdict--unsure", unsure);

    // The chart is aria-hidden; this is what actually gets announced.
    this.live.textContent = verdictText(result);
  }

  /** @param {string} message */
  message(message) {
    this.digit.textContent = "–";
    this.confidence.textContent = message;
    this.timing.textContent = "";
    this.container.classList.remove("verdict--unsure");
    this.live.textContent = message;
  }
}

/**
 * The 28x28 the model actually received.
 *
 * Worth its space several times over: nearly every "why did it say that?" is
 * answered by looking at this, and it is the only place the preprocessing is
 * visible at all.
 */
export function drawPreprocessed(canvas, pixels, width = 28, height = 28) {
  const ctx = canvas.getContext("2d");
  const image = ctx.createImageData(width, height);

  for (let i = 0; i < width * height; i++) {
    const v = Math.round(Math.min(Math.max(pixels[i] ?? 0, 0), 1) * 255);
    image.data[i * 4 + 0] = v;
    image.data[i * 4 + 1] = v;
    image.data[i * 4 + 2] = v;
    image.data[i * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}

/**
 * The hidden layer, as a strip of cells.
 *
 * One cell per unit, brightness by activation. It is not a rigorous
 * visualisation and does not pretend to be — but watching it shift as a stroke
 * changes is the moment "hidden layer" stops being a phrase and becomes a thing
 * that is visibly responding to what you drew.
 */
export function drawActivations(canvas, activations) {
  const ctx = canvas.getContext("2d");

  if (!activations || activations.length === 0) {
    ctx.fillStyle = "#101216";
    ctx.fillRect(0, 0, canvas.width, canvas.height);
    return;
  }

  const values = normalise(activations);
  const columns = values.length;
  if (canvas.width !== columns) canvas.width = columns;

  const image = ctx.createImageData(canvas.width, canvas.height);
  for (let x = 0; x < columns; x++) {
    const v = Math.round(values[x] * 255);
    for (let y = 0; y < canvas.height; y++) {
      const i = (y * canvas.width + x) * 4;
      // A green ramp, matching the accent rather than a rainbow: the point is
      // relative brightness, and a rainbow scale invents structure that is not
      // in the data.
      image.data[i + 0] = Math.round(v * 0.4);
      image.data[i + 1] = v;
      image.data[i + 2] = Math.round(v * 0.6);
      image.data[i + 3] = 255;
    }
  }
  ctx.putImageData(image, 0, 0);
}
