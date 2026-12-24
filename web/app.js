import * as ort from "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/ort.webgpu.min.mjs";
import { colourShare, gray, square, trim } from "./lib/picture.js";
import { evidence, lesion, probability, spread, verdict } from "./lib/decide.js";

ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";
ort.env.logLevel = "error";

const SIDE = 256;
const $ = (id) => document.getElementById(id);
const json = async (url) => (await fetch(url)).json();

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

let sessions, model, gate, last, run = 0;

async function load() {
  [model, gate] = await Promise.all([json("models/model.json"), json("models/gate.json")]);
  $("fake").hidden = !model.fake;
  const open = (file) => ort.InferenceSession.create(`models/${file}`, { executionProviders: navigator.gpu ? ["webgpu", "wasm"] : ["wasm"], logSeverityLevel: 3 });
  sessions = { gate: await open(gate.file), reader: await open(model.file) };
  $("status").textContent = "Model đã sẵn sàng, chạy trong trình duyệt của bạn.";
}
const ready = load().catch((e) => {
  $("status").textContent = `Không tải được model (${e.message}). Kiểm tra mạng rồi tải lại trang.`;
  throw e;
});

function draw() {
  if (!last) return;
  const view = $("view");
  const c = view.getContext("2d");
  const { bitmap, mask } = last;
  const n = Math.max(bitmap.width, bitmap.height);
  const k = view.width / n;
  c.fillStyle = "#000";
  c.fillRect(0, 0, view.width, view.height);
  c.drawImage(bitmap, ((n - bitmap.width) / 2) * k, ((n - bitmap.height) / 2) * k, bitmap.width * k, bitmap.height * k);
  if (!mask || !$("show").checked) return;
  const step = view.width / SIDE;
  c.fillStyle = "#6fe3c1";
  // Dashed while the outline is often drawn where there is no lesion.
  const dashed = model.unseen_normals_outlined > 0.2;
  for (let p = 0; p < mask.length; p++) {
    const x = p % SIDE;
    const y = (p / SIDE) | 0;
    if (mask[p] && (!dashed || (x + y) % 10 < 6) && (!x || x === SIDE - 1 || !y || y === SIDE - 1 || !mask[p - 1] || !mask[p + 1] || !mask[p - SIDE] || !mask[p + SIDE])) c.fillRect(x * step, y * step, step * 1.5, step * 1.5);
  }
}

function show(state, p, share, ms) {
  const [headline, detail] = SAY[state];
  document.querySelector(".reading").dataset.state = state;
  $("headline").textContent = headline;
  $("detail").textContent = detail;
  const scored = ["unsure_low", "unsure", "high"].includes(state);
  $("ruler").hidden = !scored;
  const unsure = model.unseen_normals_outlined;
  $("maybe").hidden = !(scored && unsure > 0.2);
  // The probability was fitted on images with a lump, so it says nothing about an outline drawn around normal tissue.
  $("maybe-title").textContent = state === "high" ? "Con số này chỉ có nghĩa khi chỗ khoanh đúng là khối u." : "Có thể không có u.";
  $("maybe-share").textContent = `${Math.round(unsure * 100)}%`;
  $("facts").hidden = !scored;
  $("next").hidden = !NEXT[state];
  if (NEXT[state]) {
    const [title, items, note] = NEXT[state];
    $("next-title").textContent = title;
    $("next-list").replaceChildren(...items.map((t) => Object.assign(document.createElement("li"), { textContent: t })));
    $("next-note").textContent = note;
  }
  if (!scored) return;
  $("low").style.width = `${model.low * 100}%`;
  $("mid").style.width = `${(model.high - model.low) * 100}%`;
  $("high").style.width = `${(1 - model.high) * 100}%`;
  $("needle").style.left = `${p * 100}%`;
  $("percent").textContent = `${Math.round(p * 100)}%`;
  $("share").textContent = `${(share * 100).toFixed(1).replace(".", ",")}% khung ảnh`;
  $("time").textContent = `${Math.round(ms)} ms`;
}

async function read(blob) {
  const mine = ++run;
  await ready;
  let bitmap;
  try {
    bitmap = await createImageBitmap(blob);
  } catch {
    $("status").textContent = "Không mở được tệp này. Hãy chọn ảnh PNG, JPEG, BMP hoặc WebP.";
    return;
  }
  const off = new OffscreenCanvas(bitmap.width, bitmap.height).getContext("2d", { willReadFrequently: true });
  off.drawImage(bitmap, 0, 0);
  const rgba = off.getImageData(0, 0, bitmap.width, bitmap.height).data;
  const small = square(gray(rgba, bitmap.width, bitmap.height), bitmap.width, bitmap.height, SIDE);
  const picture = new ort.Tensor("float32", Float32Array.from(small, (v) => v / 255), [1, 1, SIDE, SIDE]);
  last = { bitmap, mask: null };
  $("empty").hidden = true;
  draw();
  $("status").textContent = "Đang đọc ảnh…";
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
  $("odd").hidden = !(gate.mode === "warn" && distance.data[0] > gate.threshold && state !== "flat" && state !== "colour");
  Object.assign(document.querySelector(".reading").dataset, { p, distance: distance.data[0] }); // for scripts/parity.py
  last.mask = ["unsure_low", "unsure", "high"].includes(state) ? mask : null;
  draw();
  show(state, p, share, performance.now() - began);
  $("status").textContent = "Đọc xong, ngay trên máy của bạn.";
}

// One inference at a time: sessions cannot run twice at once.
let queue = Promise.resolve();
const enqueue = (blob) => (queue = queue.then(() => read(blob)).catch((e) => ($("status").textContent = `Lỗi khi đọc ảnh: ${e.message}`)));
const unpick = () => document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", "false"));

$("file").addEventListener("change", (e) => e.target.files[0] && (unpick(), enqueue(e.target.files[0])));
$("show").addEventListener("change", draw);
const drop = $("drop");
addEventListener("dragover", (e) => (e.preventDefault(), drop.classList.add("over")));
addEventListener("dragleave", () => drop.classList.remove("over"));
addEventListener("drop", (e) => {
  e.preventDefault();
  drop.classList.remove("over");
  if (e.dataTransfer.files[0]) unpick(), enqueue(e.dataTransfer.files[0]);
});

json("samples/samples.json").then((list) => {
  for (const s of list) {
    const li = document.createElement("li");
    const b = document.createElement("button");
    b.type = "button";
    b.setAttribute("aria-label", s.name);
    b.setAttribute("aria-pressed", "false");
    b.innerHTML = `<img src="samples/${s.file}" alt="" width="84" height="84">`;
    b.addEventListener("click", async () => {
      unpick();
      b.setAttribute("aria-pressed", "true");
      $("credit").textContent = `${s.name}. ${s.credit}`;
      enqueue(await (await fetch(`samples/${s.file}`)).blob());
    });
    li.append(b);
    $("samples").append(li);
  }
});

json("measured.json").then(({ tables }) => {
  $("measured").replaceChildren(...tables.map(({ title, head, rows, notes = [] }) => {
    const wrap = document.createElement("div");
    const cells = (tag, r) => `<tr>${r.map((v) => `<${tag}>${v}</${tag}>`).join("")}</tr>`;
    wrap.innerHTML = `<p>${title}</p><div class="scroll"><table><thead>${cells("th", head)}</thead><tbody>${rows.map((r) => cells("td", r)).join("")}</tbody></table></div>${notes.length ? `<ul>${notes.map((n) => `<li>${n}</li>`).join("")}</ul>` : ""}`;
    return wrap;
  }));
});
