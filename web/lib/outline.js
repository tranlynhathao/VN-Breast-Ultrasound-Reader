// Outlines as shapes: from a mask to a line that can be drawn, from a hand-drawn line to a mask, and how far two masks agree.

/** The edge of the mask's first piece as a closed walk over pixel corners, the piece always on the right hand. */
export function contour(mask, side) {
  const start = mask.indexOf(1);
  if (start < 0) return [];
  const on = (x, y) => x >= 0 && y >= 0 && x < side && y < side && mask[y * side + x] === 1;
  const x0 = start % side, y0 = Math.floor(start / side), points = [];
  let x = x0, y = y0, dx = 1, dy = 0;
  do {
    points.push([x, y]);
    x += dx, y += dy;
    // the pixels ahead, right and left of the way we walk
    const right = on(x + (dx - dy - 1) / 2, y + (dx + dy - 1) / 2), left = on(x + (dx + dy - 1) / 2, y + (dy - dx - 1) / 2);
    if (!right) [dx, dy] = [-dy, dx];
    else if (left) [dx, dy] = [dy, -dx];
  } while (x !== x0 || y !== y0 || dx !== 1);
  return points;
}

/** A closed line without its pixel steps: each point becomes the mean of its neighbours. */
export function smooth(points, reach = 4) {
  const n = points.length;
  if (n <= 2 * reach) return points;
  return points.map((_, i) => {
    let x = 0, y = 0;
    for (let k = -reach; k <= reach; k++) (x += points[(i + k + n) % n][0]), (y += points[(i + k + n) % n][1]);
    return [x / (2 * reach + 1), y / (2 * reach + 1)];
  });
}

/** The pixels whose centre lies inside a closed line. */
export function fill(points, side) {
  const mask = new Uint8Array(side * side);
  for (let y = 0; y < side; y++) {
    const cuts = [];
    points.forEach(([x1, y1], i) => {
      const [x2, y2] = points[(i + 1) % points.length];
      if (y1 <= y + 0.5 !== y2 <= y + 0.5) cuts.push(x1 + ((y + 0.5 - y1) / (y2 - y1)) * (x2 - x1));
    });
    cuts.sort((a, b) => a - b);
    for (let c = 0; c + 1 < cuts.length; c += 2) for (let x = Math.max(0, Math.ceil(cuts[c] - 0.5)); x < Math.min(side, cuts[c + 1] - 0.5); x++) mask[y * side + x] = 1;
  }
  return mask;
}

export const area = (mask) => mask.reduce((a, b) => a + b, 0);

/** Dice: twice the shared area over the sum of both; 1 when they are the same, 0 when they do not touch. */
export function dice(a, b) {
  const sum = area(a) + area(b);
  return sum ? (2 * a.reduce((n, v, i) => n + (v & b[i]), 0)) / sum : 1;
}

/**
 * The two axes a lump is measured by: the longest distance between two points of a closed line, and the
 * widest chord at a right angle to it. Each axis is a pair of points.
 */
export function calipers(points) {
  let long = [points[0], points[0]], most = -1;
  for (let i = 0; i < points.length; i++)
    for (let j = i + 1; j < points.length; j++) {
      const d = (points[i][0] - points[j][0]) ** 2 + (points[i][1] - points[j][1]) ** 2;
      if (d > most) (most = d), (long = [points[i], points[j]]);
    }
  const [[x0, y0], [x1, y1]] = long, length = Math.sqrt(most) || 1, ux = (x1 - x0) / length, uy = (y1 - y0) / length;
  const along = points.map(([x, y]) => (x - x0) * ux + (y - y0) * uy), across = points.map(([x, y]) => (y - y0) * ux - (x - x0) * uy);
  let short = [long[0], long[0]], wide = 0;
  for (let step = 1; step < 100; step++) {
    const s = (length * step) / 100;
    let low = Infinity, high = -Infinity;
    for (let i = 0; i < points.length; i++) {
      const n = (i + 1) % points.length;
      if (along[i] <= s === along[n] <= s) continue;
      const v = across[i] + ((s - along[i]) / (along[n] - along[i])) * (across[n] - across[i]);
      (low = Math.min(low, v)), (high = Math.max(high, v));
    }
    if (high - low > wide) (wide = high - low), (short = [low, high].map((v) => [x0 + s * ux - v * uy, y0 + s * uy + v * ux]));
  }
  return { long, short };
}

export const reach = ([[x0, y0], [x1, y1]]) => Math.hypot(x1 - x0, y1 - y0);
