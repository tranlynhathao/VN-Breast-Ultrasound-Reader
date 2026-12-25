import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { colourShare, gray, square, trim } from "./lib/picture.js";
import { evidence, lesion, probability, spread, verdict } from "./lib/decide.js";
import { area, contour, dice, fill, smooth } from "./lib/outline.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.logLevel = "error";

const SIDE = 256;
const $ = (id) => document.getElementById(id);
const json = async (url) => (await fetch(url)).json();
const comma = (x, d) => x.toFixed(d).replace(".", ",");
const calm = matchMedia("(prefers-reduced-motion: reduce)");

const SAY = {
  flat: ["Ảnh gần như một màu", "Không có gì để đọc trên ảnh này, nên model không chấm."],
  colour: ["Ảnh có màu", "Model chỉ đọc ảnh siêu âm xám (B-mode). Ảnh màu, Doppler hay ảnh chụp thường không được chấm."],
  foreign: ["Đây không giống ảnh siêu âm vú", "Ảnh khác xa những ảnh siêu âm vú đã biết, nên model không chấm."],
  none: ["Không thấy khối u đủ rõ", "Tín hiệu quá yếu nên model không khoanh và không chấm. Điều này không có nghĩa là không có khối u: luật này bỏ qua cả một phần ảnh có u."],
  unsure_low: ["Không đủ chắc để nói", "Xác suất thấp không có nghĩa là lành tính: trên bộ BrEaST, 5,1% ảnh ác tính cũng có xác suất dưới mức này (khoảng 95%: 1,0 đến 9,2%)."],
  high: ["Nghiêng về ác tính", "Xác suất nằm trong vùng cao. Đây không phải chẩn đoán: chỉ sinh thiết mới kết luận được."],
  unsure: ["Không đủ chắc để nói", "Vùng này nằm ở khoảng model hay nhầm. Đừng dựa vào con số bên dưới."],
};

// What a reader can do next when the page gives no score.
const NEXT = {
  none: ["Có thể vì sao", ["Ảnh quét vùng không có khối.", "Khối quá nhỏ, hoặc bờ mờ lẫn vào mô xung quanh.", "Ảnh bị cắt mất một phần khối, hoặc bị chữ và dấu đo che."], "Nếu người siêu âm thấy có khối, hãy tin người siêu âm, không phải trang này."],
  foreign: ["Thử lại với", ["Một ảnh B-mode xám của vú.", "Ảnh xuất thẳng từ máy, không phải ảnh chụp màn hình bằng điện thoại.", "Ảnh đã bỏ khung giao diện quanh vùng siêu âm."], "Việc từ chối này cũng có thể sai, nhất là với ảnh từ loại máy model chưa gặp."],
  flat: ["Thử lại với", ["Một ảnh siêu âm B-mode còn thấy được mô."], ""],
  colour: ["Thử lại với", ["Ảnh B-mode xám, không bật Doppler hay đàn hồi.", "Ảnh xuất thẳng từ máy."], ""],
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
ready.catch((e) => ($("status").textContent = `Không tải được model (${e.message}). Kiểm tra mạng rồi tải lại trang.`));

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
    $("ask").textContent = "Vòng nhỏ quá. Hãy kéo một vòng quanh cả khối.";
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
  $("ask").textContent = "Kéo một vòng quanh khối u bạn thấy trên ảnh. Model đưa đường của nó ra sau, để bạn so.";
  draw();
}

/** `yours`: a mask, "nothing" when the visitor sees no lump, null when they only want to look. */
function answer(yours) {
  film.yours = yours;
  draw();
  if (film.reading) reveal();
  else $("ask").textContent = "Đã ghi đường của bạn. Model đang đọc, xong là hiện ngay.";
}

/* ---------- what the page says ---------- */

function compare() {
  const { yours, reading, book, sample } = film, model_ = reading.mask, drew = yours instanceof Uint8Array;
  $("match").textContent = drew
    ? model_ ? `Bạn và model trùng ${comma(dice(yours, model_), 2)}` : "Bạn khoanh, model thì không."
    : yours === "nothing"
      ? model_ ? "Bạn không thấy khối, model thì khoanh." : "Bạn và model đều không khoanh gì."
      : model_ ? "Model khoanh chỗ này." : "Model không khoanh gì.";
  const rows = [], mark = (who) => `<i class="mark ${who}"></i>`;
  const row = (a, b, value) => rows.push(`<tr><th scope="row">${a}</th><td>${b}</td><td class="num">${value}</td></tr>`);
  const marker = `${mark("book")}người đánh dấu của bộ dữ liệu`;
  if (drew && model_) row(`${mark("you")}bạn`, `${mark("model")}model`, comma(dice(yours, model_), 2));
  if (book?.mask) {
    if (drew) row(`${mark("you")}bạn`, marker, comma(dice(yours, book.mask), 2));
    if (model_) row(`${mark("model")}model`, marker, comma(dice(model_, book.mask), 2));
    if (!drew && !model_) row(marker, "", "có khoanh");
  } else if (book) row(marker, "", "ghi là không có u");
  $("pairs").tBodies[0].innerHTML = rows.join("");
  $("pairs").hidden = !rows.length;
  $("pairs").caption.hidden = !rows.some((r) => /\d,\d/.test(r));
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
  $("maybe-title").textContent = state === "high" ? "Con số này chỉ có nghĩa khi chỗ khoanh đúng là khối u." : "Có thể không có u.";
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
    $("status").textContent = "Không mở được tệp này. Hãy chọn ảnh PNG, JPEG, BMP hoặc WebP.";
    return;
  }
  const shot = (film = { bitmap, sample, book: await bookOf(sample), hand: [], reading: null });
  $("credit").textContent = sample?.credit ?? "";
  cover();
  if (!sessions) $("status").textContent = "Đang tải model (34 MB). Bạn khoanh trước được rồi.";
  await ready;
  if (mine !== run) return;
  const off = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d", { willReadFrequently: true });
  off.drawImage(bitmap, 0, 0);
  const rgba = off.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const small = square(gray(rgba, bitmap.width, bitmap.height), bitmap.width, bitmap.height, SIDE);
  const picture = new ort.Tensor("float32", Float32Array.from(small, (v) => v / 255), [1, 1, SIDE, SIDE]);
  $("status").textContent = "Model đang đọc ảnh…";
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
  $("status").textContent = `Đọc xong trong ${Math.round(performance.now() - began)} ms, ngay trên máy của bạn.`;
  if (shot.yours !== undefined) reveal();
}

// One inference at a time: sessions cannot run twice at once.
let queue = Promise.resolve();
const enqueue = (blob, sample) => (queue = queue.then(() => read(blob, sample)).catch((e) => ($("status").textContent = `Lỗi khi đọc ảnh: ${e.message}`)));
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
      b.setAttribute("aria-label", `Ảnh mẫu ${i + 1}`); // its name would give the answer away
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

/** "0,820 (0,767 đến 0,869)" with its interval drawn on a line from 0 to 1. */
function cell(text) {
  const found = /^([\d,]+)(%?) \(([\d,]+)%? đến ([\d,]+)%?\)$/.exec(text);
  if (!found) return text;
  const [v, from, to] = [found[1], found[3], found[4]].map((x) => Number(x.replace(",", ".")) * (found[2] ? 1 : 100));
  return `<b>${found[1]}${found[2]}</b> <span>${found[3]} đến ${found[4]}${found[2]}</span><i class="span" style="--v:${v}%;--from:${from}%;--to:${to}%"></i>`;
}
json("measured.json").then(({ tables }) => {
  $("measured").replaceChildren(...tables.map(({ title, head, rows, notes = [] }) => {
    const wrap = document.createElement("article");
    const line_ = (r, tag) => `<tr>${r.map((v, i) => (i && tag === "td" ? `<td>${cell(v)}</td>` : `<th scope="${tag === "td" ? "row" : "col"}">${v}</th>`)).join("")}</tr>`;
    wrap.innerHTML = `<h3>${title}</h3><div class="scroll"><table><thead>${line_(head, "th")}</thead><tbody>${rows.map((r) => line_(r, "td")).join("")}</tbody></table></div>${notes.length ? `<ul>${notes.map((n) => `<li>${n}</li>`).join("")}</ul>` : ""}`;
    return wrap;
  }));
});
