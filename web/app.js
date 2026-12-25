import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { colourShare, gray, square, trim } from "./lib/picture.js";
import { evidence, lesion, probability, spread, verdict } from "./lib/decide.js";
import { area, contour, dice, fill, smooth } from "./lib/outline.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.logLevel = "error";

const SIDE = 256;
const $ = (id) => document.getElementById(id);
const json = async (url) => (await fetch(url)).json();
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const SAY = {
  flat: ["The image is almost one flat tone", "There is nothing to read in it, so the model gives no score."],
  colour: ["The image is in colour", "The model reads grey ultrasound (B-mode) only. Colour images, Doppler and ordinary photos get no score."],
  foreign: ["This does not look like a breast ultrasound", "It is far from the breast ultrasound images on file, so the model gives no score."],
  none: ["No lump that is clear enough", "The signal is too weak, so the model draws nothing and gives no score. This does not mean that there is no lump: the same rule also passes over some images that have one."],
  unsure_low: ["Not sure enough to say", "A low probability does not mean benign: in the BrEaST set, 5.1% of the malignant images also fell below this level (95% interval: 1.0 to 9.2%)."],
  high: ["Leaning malignant", "The probability is in the high range. This is not a diagnosis: only a biopsy can settle it."],
  unsure: ["Not sure enough to say", "This falls in the range where the model is often wrong. Do not rely on the number below."],
};

// What a reader can do next when the page gives no score.
const NEXT = {
  none: ["Why this may be", ["The scan shows an area without a lump.", "The lump is very small, or its edge fades into the tissue around it.", "Part of the lump is cut off, or text and measuring marks cover it."], "If the person doing the scan saw a lump, believe them, not this page."],
  foreign: ["Try again with", ["A grey B-mode image of the breast.", "An image exported from the scanner, not a phone photo of its screen.", "An image without the scanner's interface around it."], "This refusal can be wrong too, above all for scanners the model has never met."],
  flat: ["Try again with", ["A B-mode ultrasound image in which tissue can be seen."], ""],
  colour: ["Try again with", ["A grey B-mode image, with Doppler and elastography off.", "An image exported from the scanner."], ""],
};

let sessions, model, gate, run = 0;
let film = null; // the picture on the screen: { bitmap, sample, book, yours, hand, reading, shown }

async function load() {
  [model, gate] = await Promise.all([json("models/model.json"), json("models/gate.json")]);
  $("fake").hidden = !model.fake;
  const open = (file) => ort.InferenceSession.create(`models/${file}`, { executionProviders: navigator.gpu ? ["webgpu", "wasm"] : ["wasm"], logSeverityLevel: 3 });
  sessions = { gate: await open(gate.file), reader: await open(model.file) };
}
const ready = load();
ready.catch((e) => ($("status").textContent = `The model did not load (${e.message}). Check the connection and reload the page.`));

/* ---------- the film and the lines on it ---------- */

const view = $("view"), pen = view.getContext("2d");
const YOURS = "#ffb21f", MODEL = "#ff6a95", BOOK = "#d8ecff";
let k = 1; // canvas pixels for one of the 256 the model sees

function fit() {
  view.width = view.height = Math.round(view.clientWidth * Math.min(devicePixelRatio || 1, 3));
  k = view.width / SIDE;
  draw();
}

/** A wax pencil: crumbs of colour along the line, the same ones every time it is drawn. */
function wax(points, closed) {
  const wide = 2.1 * k, crumb = Math.max(1, view.width / 760);
  let seed = 7, carry = 0;
  const chance = () => ((seed = (seed * 16807) % 2147483647) / 2147483647);
  pen.fillStyle = YOURS;
  for (let i = 1; i < points.length + (closed ? 1 : 0); i++) {
    const [x1, y1] = points[i - 1], [x2, y2] = points[i % points.length], long = Math.hypot(x2 - x1, y2 - y1) * k;
    for (; carry < long; carry += crumb * 1.5) {
      const t = carry / long, x = (x1 + (x2 - x1) * t) * k, y = (y1 + (y2 - y1) * t) * k;
      for (let n = 0; n < 7; n++) {
        const away = Math.sqrt(chance()) * (wide / 2), turn = chance() * 6.283, size = crumb * (0.8 + chance() * 1.3);
        pen.globalAlpha = 0.45 + chance() * 0.5;
        pen.fillRect(x + away * Math.cos(turn), y + away * Math.sin(turn), size, size);
      }
    }
    carry -= long;
  }
  pen.globalAlpha = 1;
}

/** The first `share` of a closed line, thin; `dash` in canvas pixels. */
function line(points, colour, share, dash, wide = 1) {
  const upTo = Math.ceil(points.length * share);
  if (upTo < 2) return;
  const path = new Path2D();
  points.slice(0, upTo).forEach(([x, y], i) => path[i ? "lineTo" : "moveTo"](x * k, y * k));
  if (share >= 1) path.closePath();
  pen.setLineDash(dash);
  pen.lineJoin = pen.lineCap = "round";
  for (const [style, extra] of [["#1b0722b0", 1.1], [colour, 0]]) (pen.strokeStyle = style), (pen.lineWidth = (wide + extra) * k), pen.stroke(path);
  pen.setLineDash([]);
}

function draw(share = 1) {
  if (!film) return;
  const { bitmap, hand, reading, shown, book } = film, n = Math.max(bitmap.width, bitmap.height), z = view.width / n;
  pen.fillStyle = "#000";
  pen.fillRect(0, 0, view.width, view.height);
  pen.imageSmoothingQuality = "high";
  pen.drawImage(bitmap, ((n - bitmap.width) / 2) * z, ((n - bitmap.height) / 2) * z, bitmap.width * z, bitmap.height * z);
  if (!$("show").checked) return;
  if (hand.length > 1) wax(hand, film.closed);
  if (!shown) return;
  if (book?.path) line(book.path, BOOK, share >= 1 ? 1 : 0, [0.2 * k, 2.4 * k]);
  // Dashed while the outline is often drawn where there is no lesion.
  if (reading.path) line(reading.path, MODEL, share, model.unseen_normals_outlined > 0.2 ? [4 * k, 2.6 * k] : []);
}

/** The model's line runs round once, from the point nearest to where the hand began. */
function trace() {
  const { path } = film.reading;
  if (!path || calm.matches) return draw();
  if (film.hand.length) {
    const [x, y] = film.hand[0], far = path.map((p) => Math.hypot(p[0] - x, p[1] - y)), at = far.indexOf(Math.min(...far));
    film.reading.path = [...path.slice(at), ...path.slice(0, at)];
  }
  const mine = film, began = performance.now();
  const step = (now) => {
    if (film !== mine || !film.shown) return;
    const t = Math.min(1, Math.max(0, now - began) / 1500);
    draw(t < 1 ? 1 - (1 - t) ** 2.2 : 1);
    if (t < 1) requestAnimationFrame(step);
  };
  requestAnimationFrame(step);
}

/* ---------- your outline ---------- */

const spotOf = (e) => {
  const r = view.getBoundingClientRect();
  return [((e.clientX - r.left) / r.width) * SIDE, ((e.clientY - r.top) / r.height) * SIDE].map((v) => Math.min(SIDE, Math.max(0, v)));
};
view.addEventListener("pointerdown", (e) => {
  if (!film || e.button) return;
  view.setPointerCapture(e.pointerId);
  cover();
  film.hand = [spotOf(e)];
  film.drawing = true;
});
view.addEventListener("pointermove", (e) => {
  if (!film?.drawing) return;
  for (const one of e.getCoalescedEvents?.() ?? [e]) {
    const p = spotOf(one), last = film.hand.at(-1);
    if (Math.hypot(p[0] - last[0], p[1] - last[1]) > 0.8) film.hand.push(p);
  }
  draw();
});
const lift = () => {
  if (!film?.drawing) return;
  film.drawing = false;
  settle();
};
view.addEventListener("pointerup", lift);
view.addEventListener("pointercancel", lift);

/** Close the hand-drawn line and compare; a click or a scratch is no outline. */
function settle() {
  const mask = fill(film.hand, SIDE);
  if (area(mask) < 40) {
    film.hand = [];
    draw();
    $("ask").textContent = "That ring is too small. Drag a line around the whole lump.";
    return;
  }
  film.closed = true;
  answer(mask);
}

let ring = null;
view.addEventListener("keydown", (e) => {
  const by = { ArrowLeft: [-4, 0], ArrowRight: [4, 0], ArrowUp: [0, -4], ArrowDown: [0, 4] }[e.key];
  if (!film || (!by && e.key !== "Enter") || (e.key === "Enter" && !ring)) return;
  e.preventDefault();
  if (e.key === "Enter") return (ring = null), settle();
  if (!ring) cover(), (ring = [SIDE / 2, SIDE / 2, 30, 24]);
  const at = e.shiftKey ? 2 : 0;
  ring[at] += by[0], ring[at + 1] += at ? -by[1] : by[1];
  ring = ring.map((v, i) => Math.min(i > 1 ? 120 : SIDE, Math.max(i > 1 ? 5 : 0, v)));
  film.hand = Array.from({ length: 48 }, (_, i) => [ring[0] + ring[2] * Math.cos(i * 0.1309), ring[1] + ring[3] * Math.sin(i * 0.1309)]);
  film.closed = true;
  draw();
});

/** Take all lines off and ask again. */
function cover() {
  Object.assign(film, { hand: [], closed: false, yours: undefined, shown: false });
  ring = null;
  $("before").hidden = false;
  $("after").hidden = true;
  $("ask").textContent = "Drag a line around the lump you see. The model shows its own line afterwards, so that you can compare.";
  draw();
}

/** `yours`: a mask, "nothing" when the visitor sees no lump, null when they only want to look. */
function answer(yours) {
  film.yours = yours;
  draw();
  if (film.reading) reveal();
  else $("ask").textContent = "Your answer is in. The model is still reading; its line appears as soon as it is done.";
}

/* ---------- what the page says ---------- */

function compare() {
  const { yours, reading, book, sample } = film, model_ = reading.mask, drew = yours instanceof Uint8Array;
  $("match").textContent = drew
    ? model_ ? `You and the model overlap ${dice(yours, model_).toFixed(2)}` : "You drew a line, the model did not."
    : yours === "nothing"
      ? model_ ? "You saw no lump, the model drew one." : "Neither you nor the model drew anything."
      : model_ ? "The model drew this line." : "The model drew nothing.";
  const rows = [], mark = (who) => `<i class="mark ${who}"></i>`;
  const row = (a, b, value) => rows.push(`<tr><th scope="row">${a}</th><td>${b}</td><td class="num">${value}</td></tr>`);
  const marker = `${mark("book")}the data set's annotator`;
  if (drew && model_) row(`${mark("you")}you`, `${mark("model")}model`, dice(yours, model_).toFixed(2));
  if (book?.mask) {
    if (drew) row(`${mark("you")}you`, marker, dice(yours, book.mask).toFixed(2));
    if (model_) row(`${mark("model")}model`, marker, dice(model_, book.mask).toFixed(2));
    if (!drew && !model_) row(marker, "", "outlined a lump");
  } else if (book) row(marker, "", "marked no lump");
  $("pairs").tBodies[0].innerHTML = rows.join("");
  $("pairs").hidden = !rows.length;
  $("pairs").caption.hidden = !rows.some((r) => /\d\.\d/.test(r));
  $("credit").textContent = sample ? `${sample.name}. ${sample.credit}` : "";
}

function say({ state, p }) {
  const [headline, detail] = SAY[state];
  $("headline").textContent = headline;
  $("detail").textContent = detail;
  const scored = ["unsure_low", "unsure", "high"].includes(state);
  $("ruler").hidden = !scored;
  const unsure = model.unseen_normals_outlined;
  $("maybe").hidden = !(scored && unsure > 0.2);
  // The probability was fitted on images with a lump, so it says nothing about an outline drawn around normal tissue.
  $("maybe-title").textContent = state === "high" ? "This number only means something if the outlined spot really is a lump." : "There may be no lump.";
  $("maybe-share").textContent = `${Math.round(unsure * 100)}%`;
  $("next").hidden = !NEXT[state];
  if (NEXT[state]) {
    const [title, items, note] = NEXT[state];
    $("next-title").textContent = title;
    $("next-list").replaceChildren(...items.map((t) => Object.assign(document.createElement("li"), { textContent: t })));
    $("next-note").textContent = note;
  }
  if (!scored) return;
  $("low").style.width = $("cut-low").style.left = `${model.low * 100}%`;
  $("mid").style.width = `${(model.high - model.low) * 100}%`;
  $("cut-high").style.left = `${model.high * 100}%`;
  $("cut-low").textContent = Math.round(model.low * 100);
  $("cut-high").textContent = Math.round(model.high * 100);
  $("needle").style.left = `${p * 100}%`;
  $("needle").dataset.side = p > 0.8 ? "left" : "";
  $("percent").textContent = `${Math.round(p * 100)}%`;
}

function reveal() {
  film.shown = true;
  $("odd").hidden = !film.reading.odd;
  compare();
  say(film.reading);
  $("before").hidden = true;
  $("after").hidden = false;
  trace();
}

/* ---------- reading ---------- */

/** The data set's own outline of a sample: a mask, "" when it marks no lump, nothing for other pictures. */
async function bookOf(sample) {
  if (sample?.outline === undefined) return null;
  if (!sample.outline) return {};
  const c = new OffscreenCanvas(SIDE, SIDE).getContext("2d");
  c.drawImage(await createImageBitmap(await (await fetch(`samples/${sample.outline}`)).blob()), 0, 0);
  const mask = Uint8Array.from({ length: SIDE * SIDE }, ((d) => (_, i) => (d[4 * i] > 127 ? 1 : 0))(c.getImageData(0, 0, SIDE, SIDE).data));
  return { mask, path: smooth(contour(mask, SIDE)) };
}

async function read(blob, sample) {
  const mine = ++run;
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    $("status").textContent = "This file could not be opened. Choose a PNG, JPEG, BMP or WebP image.";
    return;
  }
  const shot = (film = { bitmap, sample, book: await bookOf(sample), hand: [], reading: null });
  $("credit").textContent = sample?.credit ?? "";
  cover();
  if (!sessions) $("status").textContent = "Loading the model (34 MB). You can already draw.";
  await ready;
  if (mine !== run) return;
  const off = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d", { willReadFrequently: true });
  off.drawImage(bitmap, 0, 0);
  const rgba = off.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const small = square(gray(rgba, bitmap.width, bitmap.height), bitmap.width, bitmap.height, SIDE);
  const picture = new ort.Tensor("float32", Float32Array.from(small, (v) => v / 255), [1, 1, SIDE, SIDE]);
  $("status").textContent = "The model is reading the image…";
  const began = performance.now();
  const colour = colourShare(rgba);
  const lit = new ort.Tensor("float32", trim(small, SIDE), [1, 1, SIDE, SIDE]);
  const { distance } = await sessions.gate.run({ picture: lit });
  const { outline, logit } = await sessions.reader.run({ picture });
  if (mine !== run) return;
  const { mask, share } = lesion(outline.data, SIDE, model.outline);
  const p = probability(logit.data[0], model);
  const e = evidence(outline.data, mask, share, logit.data[0]);
  const state = verdict({ colour, distance: distance.data[0], gate, contrast: spread(small), e, p, model });
  const kept = ["unsure_low", "unsure", "high"].includes(state) ? mask : null;
  shot.reading = {
    state, p, mask: kept, path: kept && smooth(contour(kept, SIDE)),
    odd: gate.mode === "warn" && distance.data[0] > gate.threshold && state !== "flat" && state !== "colour",
  };
  Object.assign($("after").dataset, { state, p, distance: distance.data[0] }); // for scripts/parity.py
  $("status").textContent = `Read in ${Math.round(performance.now() - began)} ms, on your own computer.`;
  if (shot.yours !== undefined) reveal();
}

// One inference at a time: sessions cannot run twice at once.
let queue = Promise.resolve();
const enqueue = (blob, sample) => (queue = queue.then(() => read(blob, sample)).catch((e) => ($("status").textContent = `The image could not be read: ${e.message}`)));
const unpick = () => document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));

$("nothing").addEventListener("click", () => film && answer("nothing"));
$("skip").addEventListener("click", () => film && answer(null));
$("again").addEventListener("click", () => (cover(), view.focus({ preventScroll: true })));
$("show").addEventListener("change", () => draw());
$("file").addEventListener("change", (e) => e.target.files[0] && (unpick(), enqueue(e.target.files[0])));
const drop = $("drop");
addEventListener("dragover", (e) => (e.preventDefault(), drop.classList.add("over")));
addEventListener("dragleave", () => drop.classList.remove("over"));
addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  if (e.dataTransfer.files[0]) unpick(), enqueue(e.dataTransfer.files[0]);
});
new ResizeObserver(fit).observe(view);

json("samples/samples.json").then((list) => {
  $("samples").append(
    ...list.map((s, i) => {
      const li = document.createElement("li"), b = document.createElement("button");
      b.type = "button";
      b.setAttribute("aria-label", `Sample image ${i + 1}`); // its name would give the answer away
      b.setAttribute("aria-pressed", "false");
      b.innerHTML = `<img src="samples/${s.file}" alt="">`;
      b.addEventListener("click", async () => {
        unpick();
        b.setAttribute("aria-pressed", "true");
        enqueue(await (await fetch(`samples/${s.file}`)).blob(), s);
      });
      li.append(b);
      return li;
    }),
  );
  $("samples").querySelectorAll("button")[1].click(); // a lump that can be seen without training
});

/* ---------- what was measured ---------- */

/** "0.820 (0.767 to 0.869)" with its interval drawn on a line from 0 to 1. */
function cell(text) {
  const found = /^([\d.]+)(%?) \(([\d.]+)%? to ([\d.]+)%?\)$/.exec(text);
  if (!found) return text;
  const [v, from, to] = [found[1], found[3], found[4]].map((x) => Number(x) * (found[2] ? 1 : 100));
  return `<b>${found[1]}${found[2]}</b> <span>${found[3]} to ${found[4]}${found[2]}</span><i class="span" style="--v:${v}%;--from:${from}%;--to:${to}%"></i>`;
}
json("measured.json").then(({ tables }) => {
  $("measured").replaceChildren(...tables.map(({ title, head, rows, notes = [] }) => {
    const wrap = document.createElement("article");
    const line_ = (r, tag) => `<tr>${r.map((v, i) => (i && tag === "td" ? `<td>${cell(v)}</td>` : `<th scope="${tag === "td" ? "row" : "col"}">${v}</th>`)).join("")}</tr>`;
    wrap.innerHTML = `<h3>${title}</h3><div class="scroll"><table><thead>${line_(head, "th")}</thead><tbody>${rows.map((r) => line_(r, "td")).join("")}</tbody></table></div>${notes.length ? `<ul>${notes.map((n) => `<li>${n}</li>`).join("")}</ul>` : ""}`;
    return wrap;
  }));
});
