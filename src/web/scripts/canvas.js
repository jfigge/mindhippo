// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

import { smoothPath, thin, toCanvasPoint } from "./stroke.js";

/**
 * DrawCanvas turns a canvas element into a drawing surface.
 *
 * White ink on black, matching MNIST's convention — what you draw should look
 * like what the model was trained on.
 *
 * Input uses pointer events with setPointerCapture, so mouse, trackpad, touch
 * and stylus all work through one code path, and a stroke dragged off the canvas
 * still ends cleanly instead of leaving the brush stuck down.
 */
export class DrawCanvas {
  /**
   * @param {HTMLCanvasElement} canvas
   * @param {{onChange?: () => void, brush?: number}} options
   */
  constructor(canvas, { onChange = () => {}, brush = 20 } = {}) {
    this.canvas = canvas;
    this.ctx = canvas.getContext("2d", { willReadFrequently: true });
    this.onChange = onChange;
    this.brush = brush;

    this.points = [];
    this.drawing = false;
    this.dirty = false;

    this.clear();
    this.#listen();
  }

  #listen() {
    this.canvas.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      this.canvas.setPointerCapture(event.pointerId);
      this.drawing = true;
      this.points = [this.#pointOf(event)];
      this.#renderStroke();
    });

    this.canvas.addEventListener("pointermove", (event) => {
      if (!this.drawing) return;
      event.preventDefault();
      this.points.push(this.#pointOf(event));
      this.#renderStroke();
    });

    // The release is listened for on the window, in the capture phase: a
    // coalesced move stream can leave the final position stale, and a pointer
    // released outside the canvas must still end the stroke.
    const end = (event) => {
      if (!this.drawing) return;
      this.drawing = false;
      this.points = [];
      if (this.canvas.hasPointerCapture?.(event.pointerId)) {
        this.canvas.releasePointerCapture(event.pointerId);
      }
      this.onChange();
    };
    window.addEventListener("pointerup", end, true);
    window.addEventListener("pointercancel", end, true);
  }

  #pointOf(event) {
    return toCanvasPoint(event, this.canvas.getBoundingClientRect(), this.canvas);
  }

  #renderStroke() {
    const points = thin(this.points);
    const ctx = this.ctx;

    ctx.strokeStyle = "#ffffff";
    ctx.fillStyle = "#ffffff";
    ctx.lineWidth = this.brush;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";

    if (points.length === 1) {
      // A single tap is still a mark.
      ctx.beginPath();
      ctx.arc(points[0].x, points[0].y, this.brush / 2, 0, Math.PI * 2);
      ctx.fill();
    } else {
      for (const { from, control, to } of smoothPath(points)) {
        ctx.beginPath();
        ctx.moveTo(from.x, from.y);
        ctx.quadraticCurveTo(control.x, control.y, to.x, to.y);
        ctx.stroke();
      }
    }

    if (!this.dirty) {
      this.dirty = true;
      this.canvas.parentElement?.classList.add("canvas-frame--drawn");
    }
    this.onChange();
  }

  /** Set the brush diameter in canvas pixels. */
  setBrush(size) {
    this.brush = size;
  }

  /** Wipe the canvas back to black. */
  clear() {
    this.ctx.fillStyle = "#101216";
    this.ctx.fillRect(0, 0, this.canvas.width, this.canvas.height);
    this.dirty = false;
    this.points = [];
    this.canvas.parentElement?.classList.remove("canvas-frame--drawn");
  }

  /** Whether anything has been drawn since the last clear. */
  isEmpty() {
    return !this.dirty;
  }

  /** The drawing as a PNG data URL, for the API. */
  toDataURL() {
    return this.canvas.toDataURL("image/png");
  }
}
