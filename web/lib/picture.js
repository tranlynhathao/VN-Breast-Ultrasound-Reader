// The browser's copy of src/bus/picture.py: gray, black padding to a square, PIL's antialiased bilinear resize.

export function gray(rgba, width, height) {
  const out = new Uint8Array(width * height);
  for (let i = 0; i < out.length; i++) out[i] = (rgba[4 * i] * 19595 + rgba[4 * i + 1] * 38470 + rgba[4 * i + 2] * 7471 + 32768) >>> 16;
  return out;
}

export function colourShare(rgba) {
  let n = 0;
  for (let i = 0; i < rgba.length; i += 4) if (Math.max(rgba[i], rgba[i + 1], rgba[i + 2]) - Math.min(rgba[i], rgba[i + 1], rgba[i + 2]) > 24) n++;
  return n / (rgba.length / 4);
}

function weights(from, to) {
  const scale = from / to;
  const support = Math.max(scale, 1);
  return Array.from({ length: to }, (_, i) => {
    const centre = (i + 0.5) * scale;
    const first = Math.max(0, Math.floor(centre - support + 0.5));
    const last = Math.min(from, Math.floor(centre + support + 0.5));
    const w = [];
    for (let x = first; x < last; x++) w.push(Math.max(0, 1 - Math.abs((x - centre + 0.5) / support)));
    const sum = w.reduce((a, b) => a + b, 0);
    return { first, w: w.map((v) => v / sum) };
  });
}

export function square(pixels, width, height, side) {
  const n = Math.max(width, height);
  const canvas = new Uint8Array(n * n);
  const left = (n - width) >> 1;
  const top = (n - height) >> 1;
  for (let y = 0; y < height; y++) canvas.set(pixels.subarray(y * width, (y + 1) * width), (y + top) * n + left);
  if (n === side) return canvas;
  const table = weights(n, side);
  const across = new Uint8ClampedArray(side * n);
  const out = new Uint8ClampedArray(side * side);
  const pass = (src, dst, lines, at, to) => {
    for (let line = 0; line < lines; line++) {
      for (let i = 0; i < side; i++) {
        const { first, w } = table[i];
        let v = 0;
        for (let k = 0; k < w.length; k++) v += w[k] * src[at(line, first + k)];
        dst[to(line, i)] = Math.floor(v + 0.5);
      }
    }
  };
  pass(canvas, across, n, (y, x) => y * n + x, (y, i) => y * side + i);
  pass(across, out, side, (x, y) => y * side + x, (x, i) => i * side + x);
  return new Uint8Array(out.buffer);
}

const LIT = 0.04 * 255;
const BUSY = 0.05;
const NARROW = 16;

/** What the gate sees: the square gray image cut to its lit region and stretched back, 0..1. */
export function trim(small, side) {
  const rows = new Array(side).fill(0);
  const cols = new Array(side).fill(0);
  for (let y = 0; y < side; y++) for (let x = 0; x < side; x++) if (small[y * side + x] > LIT) rows[y]++, cols[x]++;
  const span = (count) => {
    const on = count.flatMap((v, i) => (v / side > BUSY ? [i] : []));
    return on.length > NARROW ? [on[0], on.at(-1) - on[0] + 1] : [0, side, false];
  };
  let [top, height, a] = span(rows);
  let [left, width, b] = span(cols);
  if (a === false || b === false) [top, height, left, width] = [0, side, 0, side];
  const taps = (from, n) =>
    Array.from({ length: side }, (_, i) => {
      const at = Math.max((i + 0.5) * (n / side) - 0.5, 0);
      const first = Math.min(Math.floor(at), n - 1);
      return [from + first, from + Math.min(first + 1, n - 1), at - first];
    });
  const down = taps(top, height);
  const across = taps(left, width);
  const out = new Float32Array(side * side);
  for (let y = 0; y < side; y++) {
    const [y0, y1, v] = down[y];
    for (let x = 0; x < side; x++) {
      const [x0, x1, u] = across[x];
      const above = small[y0 * side + x0] * (1 - u) + small[y0 * side + x1] * u;
      const below = small[y1 * side + x0] * (1 - u) + small[y1 * side + x1] * u;
      out[y * side + x] = (above * (1 - v) + below * v) / 255;
    }
  }
  return out;
}
