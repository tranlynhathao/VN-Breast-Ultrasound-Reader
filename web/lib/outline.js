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
