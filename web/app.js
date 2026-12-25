import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { colourShare, gray, square, trim } from "./lib/picture.js";
import { evidence, lesion, probability, spread, verdict } from "./lib/decide.js";
import { area, calipers, contour, dice, fill, reach, smooth } from "./lib/outline.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.logLevel = "error";

const SIDE = 256;
const $ = (id) => document.getElementById(id);
const json = async (url) => (await fetch(url)).json();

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

const SCORED = ["unsure_low", "unsure", "high"];
const RANGE = { unsure_low: "low range", unsure: "unsure range", high: "high range" };
const UNSCORED = { flat: "Nothing to read", colour: "In colour, not read", foreign: "Not a breast ultrasound", none: "No clear lump" };

let sessions, model, gate;
const cases = []; // { name, sample, blob, bitmap, side, book, hand, closed, yours, reading, item, says }
let film = null; // the case on the screen

/* ---------- the image and the lines on it ---------- */

const view = $("view"), pen = view.getContext("2d");
const COLOUR = { you: "#ffb21f", model: "#ff6a95", book: "#a9d8ff" };
let k = 1, px = 1; // canvas pixels for one of the 256 the model sees, and for one CSS pixel
const blind = () => $("blind").checked;
/** Whether the model's and the data set's lines may be seen. */
const open = (c) => Boolean(c?.reading) && (!blind() || c.yours !== undefined);
const drawn = (c) => c.yours instanceof Uint8Array;

function fit() {
  if (!film || !$("stage").clientWidth) return;
  const { width, height } = film.bitmap, room = $("stage");
  room.style.setProperty("--shape", `${width} / ${height}`);
  const z = Math.min(room.clientWidth / width, room.clientHeight / height);
  Object.assign($("film").style, { width: `${width * z}px`, height: `${height * z}px` });
  $("film").dataset.size = `${width}x${height}`;
  px = Math.min(devicePixelRatio || 1, 3);
  for (const canvas of [view, $("picture")]) (canvas.width = Math.round(width * z * px)), (canvas.height = Math.round(height * z * px));
  k = (view.width / width) * (film.side / SIDE);
  const paper = $("picture").getContext("2d");
  paper.imageSmoothingQuality = "high";
  paper.drawImage(film.bitmap, 0, 0, view.width, view.height);
  draw();
}

/** The model sees the image in the middle of a square: a point in its 256 units, on the canvas. */
const place = ([x, y]) => [x * k - ((film.side - film.bitmap.width) / 2) * (view.width / film.bitmap.width), y * k - ((film.side - film.bitmap.height) / 2) * (view.height / film.bitmap.height)];

function line(points, colour, { dash = [], closed = true, wide = 2 } = {}) {
  if (points.length < 2) return;
  const path = new Path2D();
  points.map(place).forEach(([x, y], i) => path[i ? "lineTo" : "moveTo"](x, y));
  if (closed) path.closePath();
  pen.setLineDash(dash.map((v) => v * px));
  pen.lineJoin = pen.lineCap = "round";
  for (const [style, extra] of [["#000000a0", 1.75], [colour, 0]]) (pen.strokeStyle = style), (pen.lineWidth = (wide + extra) * px), pen.stroke(path);
  pen.setLineDash([]);
}

/** Both axes of an outline, with a cross at each end. */
function rule(points, colour) {
  const { long, short } = calipers(points);
  for (const axis of [long, short]) {
    line(axis, colour, { dash: [2, 5], closed: false, wide: 1.5 });
    const [[x0, y0], [x1, y1]] = axis, half = (6 * px) / k, turn = Math.atan2(y1 - y0, x1 - x0);
    for (const [x, y] of axis)
      for (const a of [turn, turn + Math.PI / 2]) line([[x - half * Math.cos(a), y - half * Math.sin(a)], [x + half * Math.cos(a), y + half * Math.sin(a)]], colour, { closed: false, wide: 1.5 });
  }
}

function draw() {
  if (!film) return;
  pen.clearRect(0, 0, view.width, view.height);
  const on = Object.fromEntries([...$("layers").querySelectorAll("input")].map((i) => [i.value, i.checked]));
  const { hand, closed, reading, book } = film, seen = open(film);
  if (seen && on.book && book?.path) line(book.path, COLOUR.book, { dash: [1, 5] });
  // Dashed while the outline is often drawn where there is no lesion.
  if (seen && on.model && reading.path) line(reading.path, COLOUR.model, { dash: model.unseen_normals_outlined > 0.2 ? [8, 6] : [] });
  if (on.you) line(hand, COLOUR.you, { closed });
  if (!on.calipers) return;
  if (on.you && drawn(film)) rule(hand, COLOUR.you);
  else if (seen && on.model && reading.path) rule(reading.path, COLOUR.model);
}

/* ---------- your outline ---------- */

const spotOf = (e) => {
  const r = view.getBoundingClientRect(), { width, height } = film.bitmap;
  const [x, y] = [((e.clientX - r.left) / r.width) * width, ((e.clientY - r.top) / r.height) * height];
  return [[x, width], [y, height]].map(([v, most]) => ((Math.min(most, Math.max(0, v)) + (film.side - most) / 2) * SIDE) / film.side);
};
view.addEventListener("pointerdown", (e) => {
  if (!film || e.button) return;
  view.setPointerCapture(e.pointerId);
  clear();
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
    clear();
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
  if (!ring) clear(), (ring = [SIDE / 2, SIDE / 2, 30, 24]);
  const at = e.shiftKey ? 2 : 0;
  ring[at] += by[0], ring[at + 1] += at ? -by[1] : by[1];
  ring = ring.map((v, i) => Math.min(i > 1 ? 120 : SIDE, Math.max(i > 1 ? 5 : 0, v)));
  film.hand = Array.from({ length: 48 }, (_, i) => [ring[0] + ring[2] * Math.cos(i * 0.1309), ring[1] + ring[3] * Math.sin(i * 0.1309)]);
  film.closed = true;
  draw();
});

/** Take your answer back. */
function clear() {
  Object.assign(film, { hand: [], closed: false, yours: undefined });
  ring = null;
  show();
}

/** `yours`: a mask, "nothing" when the visitor sees no lump, null when they only want to look. */
function answer(yours) {
  film.yours = yours;
  if (!drawn(film)) film.hand = [];
  show();
}

/* ---------- what the page says ---------- */

/** Long axis, short axis (pixels of the image) and share of the image that an outline covers. */
function size(points, mask, c) {
  const { long, short } = calipers(points), one = c.side / SIDE;
  return [reach(long) * one, reach(short) * one, (100 * area(mask) * one * one) / (c.bitmap.width * c.bitmap.height)];
}
function measured(c) {
  const seen = open(c), yours = drawn(c), theirs = seen && c.reading.mask, book = seen && c.book?.mask;
  return {
    you: yours && size(c.hand, c.yours, c),
    model: theirs && size(c.reading.path, theirs, c),
    book: book && size(c.book.path, book, c),
    pairs: [
      ["you", "model", yours && theirs && dice(c.yours, theirs)],
      ["you", "book", yours && book && dice(c.yours, book)],
      ["model", "book", theirs && book && dice(theirs, book)],
    ],
  };
}

const WHO = { you: "You", model: "Model", book: "Data set" };
const el = (tag, className, text) => Object.assign(document.createElement(tag), { className, textContent: text ?? "" });

/** Why there is no number for one of the three. */
function absent(who) {
  if (who === "you") return film.yours === "nothing" ? "no lump" : "not drawn";
  if (!film.reading) return "reading";
  if (!open(film)) return "hidden";
  if (who === "model") return "not drawn";
  return film.book ? "no lump" : "none";
}

function tables() {
  const m = measured(film), who = Object.keys(WHO);
  const rows = ["Long axis", "Short axis", "Area of the image"].map((name, i) => {
    const tr = el("tr"), th = el("th", "", name);
    th.scope = "row";
    tr.append(th, ...who.map((w) => (m[w] ? el("td", "", i < 2 ? m[w][i].toFixed(0) : `${m[w][i].toFixed(1)}%`) : el("td", "off", i ? "" : absent(w)))));
    return tr;
  });
  $("sizes").tBodies[0].replaceChildren(...rows);
  $("pairs").tBodies[0].replaceChildren(
    ...m.pairs.filter(([, b]) => b !== "book" || film.book).map(([a, b, value]) => {
      const tr = el("tr"), th = el("th"), bar = el("td", "meter"), known = typeof value === "number";
      th.scope = "row";
      th.append(el("span", a, WHO[a]), " and ", el("span", b, b === "book" ? "data set" : WHO[b].toLowerCase()));
      if (known) bar.append(Object.assign(el("i"), { style: `width:${value * 100}%` }));
      tr.append(th, bar, el("td", known ? "" : "off", known ? value.toFixed(2) : "none"));
      return tr;
    }),
  );
}

function say({ state, p }) {
  const [headline, detail] = SAY[state];
  $("headline").textContent = headline;
  $("detail").textContent = detail;
  const scored = SCORED.includes(state);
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
    $("next-list").replaceChildren(...items.map((t) => el("li", "", t)));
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

/** One line for the list of images. */
function brief(c) {
  if (c.failed) return "Could not be read";
  if (!c.reading) return "Waiting for the model";
  if (!open(c)) return "Read, hidden";
  return c.reading.odd ? "Unlike the images on file" : result(c.reading);
}
const result = ({ state, p }) => (SCORED.includes(state) ? `${Math.round(p * 100)}%, ${RANGE[state]}` : UNSCORED[state]);

function list() {
  for (const c of cases) {
    c.says.textContent = brief(c);
    c.note.textContent = [drawn(c) ? "You outlined a lump" : c.yours === "nothing" ? "You saw no lump" : "", open(c) && c.reading.odd ? `${result(c.reading)}, trust it less` : ""].filter(Boolean).join(". ");
    c.item.setAttribute("aria-pressed", String(c === film));
  }
  $("save").disabled = !cases.some(open);
}

/** Bring everything on the page in line with the case on the screen. */
function show() {
  const { reading, yours, sample } = film, seen = open(film);
  $("before").hidden = seen;
  $("after").hidden = !seen;
  $("skip").hidden = !reading;
  $("wait").textContent = film.failed ? "The image could not be read." : reading ? "Hidden until you outline the lump or answer that you see none." : sessions ? "The model is reading the image." : "The model is loading (34 MB). You can already draw.";
  if (seen) {
    $("odd").hidden = !reading.odd;
    say(reading);
    Object.assign($("reading").dataset, { state: reading.state, p: reading.p, distance: reading.distance }); // for scripts/parity.py
  }
  $("ask").textContent = drawn(film) ? "Your outline is compared with the other lines. Drag again to replace it." : yours === "nothing" ? "You answered that there is no lump." : "Drag on the image to outline the lump yourself.";
  $("again").disabled = yours === undefined;
  $("nothing").disabled = yours === "nothing";
  $("book-layer").hidden = !film.book;
  $("named").textContent = seen || !sample ? (sample?.name ?? film.name) : film.name; // the name would give the answer away
  $("credit").textContent = sample?.credit ?? "";
  $("status").textContent = reading ? `Read in ${reading.ms} ms on this computer.` : "";
  tables();
  list();
  draw();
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

async function read(c) {
  const { bitmap } = c;
  const off = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d", { willReadFrequently: true });
  off.drawImage(bitmap, 0, 0);
  const rgba = off.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const small = square(gray(rgba, bitmap.width, bitmap.height), bitmap.width, bitmap.height, SIDE);
  const picture = new ort.Tensor("float32", Float32Array.from(small, (v) => v / 255), [1, 1, SIDE, SIDE]);
  const began = performance.now();
  const colour = colourShare(rgba);
  const lit = new ort.Tensor("float32", trim(small, SIDE), [1, 1, SIDE, SIDE]);
  const { distance } = await sessions.gate.run({ picture: lit });
  const { outline, logit } = await sessions.reader.run({ picture });
  const { mask, share } = lesion(outline.data, SIDE, model.outline);
  const p = probability(logit.data[0], model);
  const e = evidence(outline.data, mask, share, logit.data[0]);
  const state = verdict({ colour, distance: distance.data[0], gate, contrast: spread(small), e, p, model });
  const kept = SCORED.includes(state) ? mask : null;
  c.reading = {
    state, p, mask: kept, path: kept && smooth(contour(kept, SIDE)), distance: distance.data[0], ms: Math.round(performance.now() - began),
    odd: gate.mode === "warn" && distance.data[0] > gate.threshold && state !== "flat" && state !== "colour",
  };
}

// One inference at a time, since sessions cannot run twice at once: the image on the screen first.
let busy = false;
async function work() {
  if (busy || !sessions) return;
  busy = true;
  for (let c; (c = [film, ...cases].find((one) => one && !one.reading && !one.failed)); ) {
    await read(c).catch((e) => ((c.failed = true), ($("notice").textContent = `${c.name} could not be read: ${e.message}`)));
    if (c === film) show();
    else list();
  }
  busy = false;
}

async function load() {
  [model, gate] = await Promise.all([json("models/model.json"), json("models/gate.json")]);
  $("fake").hidden = !model.fake;
  const session = (file) => ort.InferenceSession.create(`models/${file}`, { executionProviders: navigator.gpu ? ["webgpu", "wasm"] : ["wasm"], logSeverityLevel: 3 });
  sessions = { gate: await session(gate.file), reader: await session(model.file) };
  if (film) show();
  work();
}

/* ---------- the list of images ---------- */

async function add(blob, name, sample) {
  const bitmap = await createImageBitmap(blob);
  const c = { name, sample, blob, bitmap, side: Math.max(bitmap.width, bitmap.height), book: await bookOf(sample), hand: [], closed: false, reading: null };
  c.item = el("button");
  c.item.type = "button";
  const words = el("span", "words"), thumb = el("img");
  thumb.src = URL.createObjectURL(blob);
  thumb.alt = "";
  words.append(el("b", "", name), " ", (c.says = el("span", "says")), " ", (c.note = el("span", "note")));
  c.item.append(thumb, words);
  c.item.addEventListener("click", () => pick(c));
  cases.push(c);
  return c;
}

function pick(c) {
  film = c;
  ring = null;
  $("notice").textContent = "";
  fit();
  show();
  work();
}

async function take(files) {
  let first = null;
  const bad = [];
  for (const file of files) {
    const c = await add(file, file.name).catch(() => bad.push(file.name) && null);
    if (!c) continue;
    const li = el("li");
    li.append(c.item);
    $("samples").append(li);
    first ??= c;
  }
  if (first) pick(first), first.item.scrollIntoView({ block: "nearest" });
  if (bad.length) $("notice").textContent = `This file could not be opened: ${bad.join(", ")}. Choose a PNG, JPEG, BMP or WebP image.`;
}

function table() {
  const rows = [["image", "result", "probability", "your_long_axis_px", "your_short_axis_px", "model_long_axis_px", "model_short_axis_px", "model_area_percent", "dice_you_model", "dice_you_data_set", "dice_model_data_set"]];
  for (const c of cases.filter(open)) {
    const { state, p } = c.reading, m = measured(c), n = (v, digits) => (typeof v === "number" ? v.toFixed(digits) : "");
    rows.push([c.name, SAY[state][0], SCORED.includes(state) ? p.toFixed(3) : "", n(m.you?.[0], 1), n(m.you?.[1], 1), n(m.model?.[0], 1), n(m.model?.[1], 1), n(m.model?.[2], 2), ...m.pairs.map(([, , v]) => n(v, 3))]);
  }
  // The name of a file is not ours: a spreadsheet would run one that begins like a formula.
  const plain = (v) => (/^[=+\-@\t\r]/.test(v) ? `'${v}` : v), cell = (v) => (/[",\r\n]/.test(v) ? `"${v.replaceAll('"', '""')}"` : v);
  const text = rows.map((r) => r.map((v) => cell(plain(v))).join(",")).join("\n");
  const a = Object.assign(document.createElement("a"), { href: URL.createObjectURL(new Blob([`${text}\n`], { type: "text/csv" })), download: "ultrasound-results.csv" });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}

$("nothing").addEventListener("click", () => film && ((film.hand = []), answer("nothing")));
$("skip").addEventListener("click", () => film && answer(null));
$("again").addEventListener("click", () => (clear(), view.focus({ preventScroll: true })));
$("blind").addEventListener("change", () => {
  for (const c of cases) if (c.yours === null) c.yours = undefined;
  if (film) show();
});
$("layers").addEventListener("change", draw);
function light() {
  const [b, c] = [$("brightness").value, $("contrast").value];
  $("picture").style.filter = b === "100" && c === "100" ? "" : `brightness(${b}%) contrast(${c}%)`;
  $("plain").disabled = !$("picture").style.filter;
}
$("brightness").addEventListener("input", light);
$("contrast").addEventListener("input", light);
$("plain").addEventListener("click", () => (($("brightness").value = $("contrast").value = 100), light()));
$("save").addEventListener("click", table);
$("file").addEventListener("change", async ({ target }) => {
  await take([...target.files]);
  target.value = "";
});
addEventListener("dragover", (e) => (e.preventDefault(), $("drop").classList.add("over")));
addEventListener("dragleave", () => $("drop").classList.remove("over"));
addEventListener("drop", (e) => {
  e.preventDefault();
  $("drop").classList.remove("over");
  if (e.dataTransfer.files.length) take([...e.dataTransfer.files]);
});
new ResizeObserver(fit).observe($("stage"));

/* ---------- views ---------- */

const tabs = [...document.querySelectorAll("[role=tab]")];
function turn(id) {
  if (!tabs.some((t) => t.hash === `#${id}`)) id = "reader";
  for (const t of tabs) {
    const on = t.hash === `#${id}`;
    t.setAttribute("aria-selected", String(on));
    t.tabIndex = on ? 0 : -1;
    $(t.hash.slice(1)).hidden = !on;
  }
}
for (const t of tabs) t.addEventListener("click", (e) => (e.preventDefault(), history.replaceState(null, "", t.hash), turn(t.hash.slice(1))));
document.querySelector(".tabs").addEventListener("keydown", (e) => {
  const by = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
  if (!by) return;
  e.preventDefault();
  const next = tabs[(tabs.indexOf(document.activeElement) + by + tabs.length) % tabs.length];
  next.focus();
  next.click();
});
addEventListener("hashchange", () => turn(location.hash.slice(1)));
turn(location.hash.slice(1));

/* ---------- what was measured ---------- */

/** "0.820 (0.767 to 0.869)" with its interval drawn on a line from 0 to 1. */
function cell(text) {
  const found = /^([\d.]+)(%?) \(([\d.]+)%? to ([\d.]+)%?\)$/.exec(text);
  if (!found) return text;
  const [v, from, to] = [found[1], found[3], found[4]].map((x) => Number(x) * (found[2] ? 1 : 100));
  return `<b>${found[1]}${found[2]}</b> <span>${found[3]} to ${found[4]}${found[2]}</span><i class="span" style="--v:${v}%;--from:${from}%;--to:${to}%"></i>`;
}
const tablesReady = json("measured.json").then(({ tables }) => {
  $("measured").replaceChildren(...tables.map(({ title, head, rows, notes = [] }) => {
    const wrap = document.createElement("article");
    const line_ = (r, tag) => `<tr>${r.map((v, i) => (i && tag === "td" ? `<td>${cell(v)}</td>` : `<th scope="${tag === "td" ? "row" : "col"}">${v}</th>`)).join("")}</tr>`;
    wrap.innerHTML = `<h3>${title}</h3><div class="scroll"><table><thead>${line_(head, "th")}</thead><tbody>${rows.map((r) => line_(r, "td")).join("")}</tbody></table></div>${notes.length ? `<ul>${notes.map((n) => `<li>${n}</li>`).join("")}</ul>` : ""}`;
    return wrap;
  }));
});

/* ---------- start ---------- */

const samples = json("samples/samples.json").then(async (all) => {
  const made = await Promise.all(all.map(async (s) => [await (await fetch(`samples/${s.file}`)).blob(), s]));
  for (const [i, [blob, s]] of made.entries()) {
    const li = el("li"), c = await add(blob, `Sample ${i + 1}`, s);
    li.append(c.item);
    $("samples").append(li);
  }
  pick(cases[1]); // a lump that can be seen without training
});
load().catch((e) => ($("notice").textContent = `The model did not load (${e.message}). Check the connection and reload the page.`));
Promise.all([samples, tablesReady, document.fonts.ready]).then(() => (document.documentElement.dataset.ready = "true"));
