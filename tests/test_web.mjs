import assert from "node:assert/strict";
import { test } from "node:test";
import { evidence, lesion, outlined, probability, spread, verdict } from "../web/lib/decide.js";
import { area, calipers, contour, dice, fill, reach, smooth } from "../web/lib/outline.js";

const rule = { weights: { mean: 1 }, shift: 0, at_least: 0.6 };
const model = { scale: 1, shift: 0, low: 0.2, high: 0.7, smallest: 0.003, lesion: rule };
const gate = { threshold: 2, flat: 8, mode: "block" };
const found = { share: 0.1, mean: 0.9, peak: 1, log_share: Math.log(0.1), logit: 0 };
const base = { colour: 0, contrast: 40, distance: 1, gate, e: found, p: 0.5, model };

test("refusals come before any score", () => {
  assert.equal(verdict({ ...base, colour: 0.5 }), "colour");
  assert.equal(verdict({ ...base, distance: 3 }), "foreign");
  assert.equal(verdict({ ...base, distance: 3, gate: { ...gate, mode: "warn" } }), "unsure");
  assert.equal(verdict({ ...base, contrast: spread(new Uint8Array(100).fill(130)) }), "flat");
  assert.equal(verdict({ ...base, e: { ...found, share: 0 } }), "none");
  assert.equal(verdict({ ...base, e: { ...found, mean: 0.55 } }), "none");
  assert.deepEqual(["unsure_low", "unsure", "high"], [0.1, 0.5, 0.9].map((p) => verdict({ ...base, p })));
});

test("only the largest piece of the outline is kept", () => {
  const prob = new Float32Array(16);
  for (const i of [0, 1, 4, 5, 15]) prob[i] = 0.9;
  const { mask, share } = lesion(prob, 4, 0.5);
  assert.equal(share, 0.25);
  assert.equal(mask[15], 0);
  assert.equal(probability(0, model), 0.5);
});

test("an empty or few-pixel outline is never scored", () => {
  const real = { ...model, smallest: 0.001 };
  const side = 256;
  const blank = new Float32Array(side * side);
  const dot = blank.slice();
  for (const i of [1000, 1001, 1256]) dot[i] = 0.9;
  for (const prob of [blank, dot]) {
    const { mask, share } = lesion(prob, side, 0.5);
    assert.equal(verdict({ ...base, model: real, e: evidence(prob, mask, share, 3), p: 0.9 }), "none");
  }
  assert.equal(outlined({ ...found, share: 0 }, { ...model, smallest: 0 }), false);
});

test("evidence is read from the largest piece", () => {
  const prob = new Float32Array(16);
  for (const [i, v] of [[0, 0.6], [1, 0.8], [15, 0.9]]) prob[i] = v;
  const { mask, share } = lesion(prob, 4, 0.5);
  const e = evidence(prob, mask, share, 2);
  assert.ok(Math.abs(e.mean - 0.7) < 1e-6 && Math.abs(e.peak - 0.9) < 1e-6 && e.share === 0.125 && e.logit === 2);
});

test("a mask becomes a line and comes back unchanged", () => {
  const side = 24;
  const disc = Uint8Array.from({ length: side * side }, (_, i) => (Math.hypot((i % side) - 11, Math.floor(i / side) - 9) < 7 ? 1 : 0));
  for (let i = 0; i < 5; i++) disc[9 * side + 17 + i] = 1; // a thin spur, one pixel wide
  assert.deepEqual(fill(contour(disc, side), side), disc);
  assert.ok(dice(fill(smooth(contour(disc, side), 2), side), disc) > 0.9);
  const edge = new Uint8Array(16).fill(1);
  assert.deepEqual(fill(contour(edge, 4), 4), edge);
  assert.deepEqual(contour(new Uint8Array(16), 4), []);
});

test("Dice counts what two outlines share", () => {
  const a = fill([[0, 0], [4, 0], [4, 4], [0, 4]], 8), b = fill([[2, 0], [6, 0], [6, 4], [2, 4]], 8);
  assert.equal(area(a), 16);
  assert.equal(dice(a, a), 1);
  assert.equal(dice(a, b), 0.5);
  assert.equal(dice(a, new Uint8Array(64)), 0);
});

test("the calipers of an ellipse are its two axes, whichever way it lies", () => {
  for (const turn of [0, 0.6, 2]) {
    const ellipse = Array.from({ length: 180 }, (_, i) => {
      const [x, y] = [50 * Math.cos(i * 0.0349), 20 * Math.sin(i * 0.0349)];
      return [128 + x * Math.cos(turn) - y * Math.sin(turn), 128 + x * Math.sin(turn) + y * Math.cos(turn)];
    });
    const { long, short } = calipers(ellipse);
    assert.ok(Math.abs(reach(long) - 100) < 0.2 && Math.abs(reach(short) - 40) < 0.2, `${reach(long)} x ${reach(short)}`);
    const dot = (long[1][0] - long[0][0]) * (short[1][0] - short[0][0]) + (long[1][1] - long[0][1]) * (short[1][1] - short[0][1]);
    assert.ok(Math.abs(dot) < 1e-6 * 4000, "they stand at a right angle");
  }
});
