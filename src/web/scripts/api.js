// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

/**
 * The API client.
 *
 * Two things it does that a naive fetch wrapper would not:
 *
 *  - **Debounces.** A prediction per pointermove would be wasteful and visually
 *    noisy; one shortly after the pointer stops is what a person actually wants.
 *  - **Cancels.** When a new stroke starts, the request in flight is aborted.
 *    Without that, a slow response can arrive after a newer one and overwrite a
 *    fresher answer with a staler one — a race that shows up as the reading
 *    flickering backwards.
 */
export class PredictClient {
  /** @param {{debounceMs?: number}} options */
  constructor({ debounceMs = 150 } = {}) {
    this.debounceMs = debounceMs;
    this.timer = null;
    this.controller = null;
  }

  /** Cancel any pending or in-flight request. */
  cancel() {
    if (this.timer !== null) {
      clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.controller) {
      this.controller.abort();
      this.controller = null;
    }
  }

  /**
   * Schedule a prediction once the caller stops asking for one.
   *
   * @param {string} model
   * @param {string} dataURL
   * @param {(state: {status: string, result?: object, error?: string}) => void} onState
   */
  schedule(model, dataURL, onState) {
    this.cancel();
    onState({ status: "pending" });

    this.timer = setTimeout(async () => {
      this.timer = null;
      this.controller = new AbortController();

      try {
        const res = await fetch(
          `/v1/models/${encodeURIComponent(model)}/predict`,
          {
            method: "POST",
            headers: { "content-type": "application/json" },
            body: JSON.stringify({
              image: dataURL,
              include_preprocessed: true,
              include_activations: true,
            }),
            signal: this.controller.signal,
          },
        );

        const body = await res.json();
        if (!res.ok) {
          onState({ status: "error", error: body?.errors?.[0] ?? res.statusText });
          return;
        }
        onState({ status: "ok", result: body.data });
      } catch (err) {
        // An abort is the expected outcome of drawing again, not a failure.
        if (err.name === "AbortError") return;
        onState({ status: "error", error: String(err) });
      } finally {
        this.controller = null;
      }
    }, this.debounceMs);
  }
}

/** Fetch the models this server has loaded. */
export async function listModels() {
  const res = await fetch("/v1/models");
  if (!res.ok) throw new Error(`listing models: ${res.status} ${res.statusText}`);

  const body = await res.json();
  return body.data.models ?? [];
}
