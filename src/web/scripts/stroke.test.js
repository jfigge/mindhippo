// Copyright (c) the mindhippo authors
// SPDX-License-Identifier: Apache-2.0

// Tests for the console's pure logic, run by `node --test` with no browser.
//
// This is the sibling projects' pure-logic/DOM split: geometry and formatting
// live in modules that never touch the DOM, so they can be tested directly,
// and the view components stay thin enough not to need it.

import assert from "node:assert/strict";
import { test, describe } from "node:test";

import { distance, smoothPath, thin, toCanvasPoint } from "./stroke.js";
import {
  argmax,
  CONFIDENCE_FLOOR,
  duration,
  normalise,
  percent,
  verdictText,
} from "./format.js";

describe("smoothPath", () => {
  test("returns nothing for fewer than two points", () => {
    assert.deepEqual(smoothPath([]), []);
    assert.deepEqual(smoothPath([{ x: 1, y: 1 }]), []);
  });

  test("ends each segment at the midpoint of the next pair", () => {
    const segments = smoothPath([
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 20, y: 0 },
    ]);

    assert.equal(segments.length, 2);
    assert.deepEqual(segments[0].from, { x: 0, y: 0 });
    assert.deepEqual(segments[0].control, { x: 10, y: 0 });
    assert.deepEqual(segments[0].to, { x: 15, y: 0 });
    // The next segment picks up exactly where the last one stopped, so the
    // stroke has no gaps.
    assert.deepEqual(segments[1].from, { x: 15, y: 0 });
  });

  test("the final sample ends the stroke rather than being averaged away", () => {
    const points = [
      { x: 0, y: 0 },
      { x: 10, y: 10 },
    ];
    const segments = smoothPath(points);

    assert.equal(segments.length, 1);
    assert.deepEqual(segments[0].to, { x: 10, y: 10 });
  });

  test("is continuous across a long path", () => {
    const points = Array.from({ length: 12 }, (_, i) => ({ x: i * 7, y: i * i }));
    const segments = smoothPath(points);

    for (let i = 1; i < segments.length; i++) {
      assert.deepEqual(segments[i].from, segments[i - 1].to,
        `segment ${i} should start where segment ${i - 1} ended`);
    }
  });
});

describe("thin", () => {
  test("keeps the first point and drops near-duplicates", () => {
    const points = [
      { x: 0, y: 0 },
      { x: 0.5, y: 0 }, // jitter
      { x: 10, y: 0 },
      { x: 10.2, y: 0.1 }, // jitter
      { x: 20, y: 0 },
    ];

    assert.deepEqual(thin(points, 4), [
      { x: 0, y: 0 },
      { x: 10, y: 0 },
      { x: 20, y: 0 },
    ]);
  });

  test("handles an empty path", () => {
    assert.deepEqual(thin([]), []);
  });

  test("never drops a genuine curve", () => {
    const circle = Array.from({ length: 20 }, (_, i) => ({
      x: 100 * Math.cos((i / 20) * Math.PI * 2),
      y: 100 * Math.sin((i / 20) * Math.PI * 2),
    }));
    assert.equal(thin(circle, 4).length, circle.length);
  });
});

describe("distance", () => {
  test("is the Euclidean distance", () => {
    assert.equal(distance({ x: 0, y: 0 }, { x: 3, y: 4 }), 5);
    assert.equal(distance({ x: 1, y: 1 }, { x: 1, y: 1 }), 0);
  });
});

describe("toCanvasPoint", () => {
  test("scales CSS pixels to backing-store pixels", () => {
    // A 280x280 canvas displayed at 140x140: every CSS pixel is two canvas
    // pixels, which is what keeps the brush under the cursor when the window
    // is narrow.
    const rect = { left: 10, top: 20, width: 140, height: 140 };
    const canvas = { width: 280, height: 280 };

    assert.deepEqual(toCanvasPoint({ clientX: 10, clientY: 20 }, rect, canvas),
      { x: 0, y: 0 });
    assert.deepEqual(toCanvasPoint({ clientX: 80, clientY: 90 }, rect, canvas),
      { x: 140, y: 140 });
  });
});

describe("percent", () => {
  test("formats ordinary probabilities to one decimal", () => {
    assert.equal(percent(0.993), "99.3%");
    assert.equal(percent(0.5), "50.0%");
    assert.equal(percent(0), "0.0%");
  });

  test("avoids reporting a false certainty or a false zero", () => {
    // 99.97% should not read as an unqualified 100%... except when rounding
    // genuinely reaches it.
    assert.equal(percent(0.99999), "100%");
    assert.equal(percent(0.0001), "<0.1%");
  });

  test("copes with rubbish", () => {
    assert.equal(percent(NaN), "–");
    assert.equal(percent(undefined), "–");
  });
});

describe("duration", () => {
  test("switches unit at a millisecond", () => {
    assert.equal(duration(57), "57 µs");
    assert.equal(duration(1500), "1.5 ms");
  });

  test("copes with rubbish", () => {
    assert.equal(duration(NaN), "");
  });
});

describe("verdictText", () => {
  test("states a confident answer plainly", () => {
    const text = verdictText({ label: "7", confidence: 0.993 });
    assert.match(text, /That's a 7/);
    assert.match(text, /99\.3%/);
  });

  test("refuses to sound certain below the floor", () => {
    // Showing a large "8" for a 22%-confident guess would be a lie the
    // interface tells on the model's behalf.
    const text = verdictText({ label: "8", confidence: 0.22 });
    assert.match(text, /Not sure/);
    assert.match(text, /closest match is 8/);
  });

  test("the floor is where it says it is", () => {
    assert.match(verdictText({ label: "1", confidence: CONFIDENCE_FLOOR }), /That's a 1/);
    assert.match(verdictText({ label: "1", confidence: CONFIDENCE_FLOOR - 0.01 }), /Not sure/);
  });
});

describe("argmax", () => {
  test("finds the largest value's index", () => {
    assert.equal(argmax([0.1, 0.7, 0.2]), 1);
    assert.equal(argmax([5]), 0);
  });

  test("keeps the first of a tie, so the reading does not flicker", () => {
    assert.equal(argmax([0.5, 0.5, 0.1]), 0);
  });
});

describe("normalise", () => {
  test("scales by the peak", () => {
    assert.deepEqual(normalise([0, 2, 4]), [0, 0.5, 1]);
  });

  test("clamps negatives to zero", () => {
    assert.deepEqual(normalise([-3, 0, 6]), [0, 0, 1]);
  });

  test("returns all zeros for a silent layer rather than dividing by zero", () => {
    assert.deepEqual(normalise([0, 0, 0]), [0, 0, 0]);
    assert.deepEqual(normalise([-1, -2]), [0, 0]);
  });

  test("accepts a typed array, as the API's response arrives", () => {
    assert.deepEqual(normalise(Float32Array.from([1, 2])), [0.5, 1]);
  });
});
