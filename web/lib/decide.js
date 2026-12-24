// From raw network outputs to what the page says. Numbers come from models/*.json, which the training side writes.

export function probability(logit, { scale, shift }) {
  return 1 / (1 + Math.exp(-(scale * logit + shift)));
}

/** The largest connected piece of the outline: mask, share of the frame, and bounding box. */
export function lesion(prob, side, threshold) {
  const seen = new Uint8Array(prob.length);
  let best = [];
  for (let start = 0; start < prob.length; start++) {
    if (seen[start] || prob[start] <= threshold) continue;
    seen[start] = 1;
    const piece = [start];
    for (let i = 0; i < piece.length; i++) {
      const p = piece[i];
      const x = p % side;
      for (const q of [x > 0 ? p - 1 : -1, x < side - 1 ? p + 1 : -1, p - side, p + side]) {
        if (q >= 0 && q < prob.length && !seen[q] && prob[q] > threshold) {
          seen[q] = 1;
          piece.push(q);
        }
      }
    }
    if (piece.length > best.length) best = piece;
  }
  const mask = new Uint8Array(prob.length);
  for (const p of best) mask[p] = 1;
  return { mask, share: best.length / prob.length };
}

export const COLOUR_LIMIT = 0.08;

/** Standard deviation of gray levels. */
export function spread(pixels) {
  let sum = 0;
  let squares = 0;
  for (const v of pixels) {
    sum += v;
    squares += v * v;
  }
  return Math.sqrt(Math.max(0, squares / pixels.length - (sum / pixels.length) ** 2));
}

/** What the network itself says about there being a lesion at all. */
export function evidence(prob, mask, share, logit) {
  let sum = 0;
  let count = 0;
  let peak = 0;
  for (let i = 0; i < prob.length; i++) {
    if (prob[i] > peak) peak = prob[i];
    if (mask[i]) (sum += prob[i]), count++;
  }
  return { share, mean: count ? sum / count : 0, peak, log_share: Math.log(Math.max(share, 1e-6)), logit };
}

/** Is an outline shown (and a probability given)? The rule is chosen on the training side. */
export function outlined(e, { smallest, lesion: rule }) {
  if (!(e.share > 0) || e.share < smallest) return false;
  return Object.entries(rule.weights).reduce((score, [k, w]) => score + w * e[k], rule.shift) >= rule.at_least;
}

export function verdict({ colour, contrast, distance, gate, e, p, model }) {
  if (contrast < gate.flat) return "flat";
  if (colour > COLOUR_LIMIT) return "colour";
  if (gate.mode === "block" && distance > gate.threshold) return "foreign";
  if (!outlined(e, model)) return "none"; // never a score without an outline
  // Below the low cut point is not called benign: on the held-out data too many malignant lumps may fall there.
  if (p < model.low) return "unsure_low";
  if (p > model.high) return "high";
  return "unsure";
}
