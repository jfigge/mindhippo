// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Pure stroke geometry — no DOM, no canvas.
//
// The sibling projects' discipline: geometry lives in DOM-free modules with
// their own tests, and the view components stay thin. Everything here can be
// exercised by `node --test` with no browser at all.

/**
 * Smooth a raw pointer path into quadratic segments.
 *
 * Raw pointer events arrive as a sparse polyline, and joining them with straight
 * lines at a 20-pixel brush size looks visibly faceted. Drawing a quadratic
 * curve through the midpoint of each pair of samples — the standard trick —
 * costs nothing and produces a stroke that looks handwritten, which matters here
 * because the model was trained on handwriting.
 *
 * @param {{x: number, y: number}[]} points
 * @returns {{from: {x,y}, control: {x,y}, to: {x,y}}[]}
 */
export function smoothPath(points) {
  if (points.length < 2) return [];

  const segments = [];
  let from = points[0];

  for (let i = 1; i < points.length; i++) {
    const control = points[i];
    const next = points[i + 1];
    // The last sample has no successor to average with, so it ends the stroke.
    const to = next
      ? { x: (control.x + next.x) / 2, y: (control.y + next.y) / 2 }
      : control;

    segments.push({ from, control, to });
    from = to;
  }
  return segments;
}

/**
 * Distance between two points.
 * @param {{x: number, y: number}} a
 * @param {{x: number, y: number}} b
 */
export function distance(a, b) {
  return Math.hypot(a.x - b.x, a.y - b.y);
}

/**
 * Drop samples closer together than `minGap`.
 *
 * A trackpad emits far more events than a stroke needs, and the duplicates make
 * the smoothing wobble. Four pixels keeps every real curve and discards jitter.
 *
 * @param {{x: number, y: number}[]} points
 * @param {number} minGap
 */
export function thin(points, minGap = 2) {
  if (points.length === 0) return [];

  const kept = [points[0]];
  for (const p of points.slice(1)) {
    if (distance(kept[kept.length - 1], p) >= minGap) kept.push(p);
  }
  return kept;
}

/**
 * Convert a pointer event's client position into canvas coordinates.
 *
 * The canvas is styled with a percentage width, so its CSS size and its backing
 * pixel size differ; scaling by that ratio is what keeps the brush under the
 * cursor at every window size.
 *
 * @param {{clientX: number, clientY: number}} event
 * @param {{left: number, top: number, width: number, height: number}} rect
 * @param {{width: number, height: number}} canvas
 */
export function toCanvasPoint(event, rect, canvas) {
  return {
    x: ((event.clientX - rect.left) / rect.width) * canvas.width,
    y: ((event.clientY - rect.top) / rect.height) * canvas.height,
  };
}
