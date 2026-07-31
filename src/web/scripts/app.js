// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// The console.
//
// Draw a digit; watch the network decide what it is. This file is the wiring —
// the drawing surface is in canvas.js, the API client in api.js, the rendering
// in views.js, and every piece of pure logic they share is in stroke.js and
// format.js, where `node --test` can reach it.
//
// No framework, no bundler, no CDN. Everything is served from the binary.

import { DrawCanvas } from "./canvas.js";
import { PredictClient, listModels } from "./api.js";
import { Chart, Verdict, drawActivations, drawPreprocessed } from "./views.js";

const $ = (id) => document.getElementById(id);

const elements = {
  console: $("console"),
  emptyState: $("empty-state"),
  modelSelect: $("model-select"),
  modelDetail: $("model-detail"),
  canvas: $("draw-canvas"),
  clearButton: $("clear-button"),
  brushSize: $("brush-size"),
  preprocessed: $("preprocessed-canvas"),
  activations: $("activation-canvas"),
  activationNote: $("activation-note"),
};

const verdict = new Verdict({
  digit: $("verdict-digit"),
  confidence: $("verdict-confidence"),
  timing: $("verdict-timing"),
  live: $("verdict-live"),
  container: document.querySelector(".verdict"),
});
const chart = new Chart($("chart"));
const client = new PredictClient();

let models = [];
let current = null;

/** Describe the selected model beside the picker. */
function describe(model) {
  if (!model) return "";
  const accuracy = model.provenance?.test_accuracy;
  const parts = [model.architecture, `${model.parameters.toLocaleString()} params`];
  if (typeof accuracy === "number" && accuracy > 0) {
    parts.push(`${(accuracy * 100).toFixed(2)}% test`);
  }
  return parts.join(" · ");
}

function selectModel(name) {
  current = models.find((m) => m.name === name) ?? null;
  elements.modelDetail.textContent = describe(current);
  chart.setClasses(current?.classes ?? []);
  reset();
}

function reset() {
  client.cancel();
  chart.reset();
  drawActivations(elements.activations, null);
  drawPreprocessed(elements.preprocessed, new Array(784).fill(0));
  verdict.message("waiting for a drawing");
}

function predict() {
  if (!current || drawing.isEmpty()) {
    reset();
    return;
  }

  client.schedule(current.name, drawing.toDataURL(), (state) => {
    if (state.status === "pending") return; // avoid flicker on every stroke

    if (state.status === "error") {
      verdict.message(state.error);
      return;
    }

    const result = state.result;
    verdict.show(result);
    chart.update(result.probabilities);

    if (result.preprocessed) {
      drawPreprocessed(elements.preprocessed, result.preprocessed);
    }
    if (result.activations) {
      drawActivations(elements.activations, result.activations);
      elements.activationNote.textContent =
        `${result.activations.length} units; brighter means more active`;
    }
  });
}

const drawing = new DrawCanvas(elements.canvas, { onChange: predict });

elements.clearButton.addEventListener("click", () => {
  drawing.clear();
  reset();
  elements.canvas.focus();
});

elements.brushSize.addEventListener("input", (event) => {
  drawing.setBrush(Number(event.target.value));
});

elements.modelSelect.addEventListener("change", (event) => {
  selectModel(event.target.value);
});

async function start() {
  try {
    models = (await listModels()).filter((m) => m.status === "ready");
  } catch (err) {
    elements.emptyState.hidden = false;
    elements.emptyState.querySelector("h2").textContent = "Could not reach the server";
    elements.emptyState.querySelector("p").textContent = String(err);
    return;
  }

  if (models.length === 0) {
    // Explain what to do rather than showing a canvas that cannot work.
    elements.emptyState.hidden = false;
    return;
  }

  elements.console.hidden = false;
  elements.modelSelect.replaceChildren(
    ...models.map((m) => {
      const option = document.createElement("option");
      option.value = m.name;
      option.textContent = m.name;
      return option;
    }),
  );
  selectModel(models[0].name);
}

start();
