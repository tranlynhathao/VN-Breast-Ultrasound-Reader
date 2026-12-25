// The page in a browser with a scripted network in place of the models: node tests/page.mjs
// (needs Playwright; PLAYWRIGHT may name its folder)
import assert from "node:assert/strict";
import { execSync } from "node:child_process";
import { readFile } from "node:fs/promises";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { extname, join } from "node:path";

const root = new URL("../web/", import.meta.url).pathname;
const { chromium } = createRequire(import.meta.url)(process.env.PLAYWRIGHT ?? join(execSync("npm root -g").toString().trim(), "playwright"));
const types = { ".html": "text/html", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png" };
// the reader finds a disc of `fake.r` pixels in the middle; the model loads once `fake.go` is set
const runtime = `export const env = { wasm: {} };
export class Tensor { constructor(type, data, dims) { Object.assign(this, { type, data, dims }); } }
export const InferenceSession = { create: async (path) => {
  while (!globalThis.fake.go) await new Promise((ok) => setTimeout(ok, 20));
  if (path.includes("gate")) return { run: async () => ({ distance: { data: [globalThis.fake.distance] } }) };
  return { run: async () => ({ logit: { data: [globalThis.fake.logit] }, outline: { data: Float32Array.from({ length: 65536 }, (_, i) => Math.hypot((i % 256) - 127.5, Math.floor(i / 256) - 127.5) < globalThis.fake.r ? 0.999 : 0) } }) };
} };`;
const server = createServer(async (req, res) => {
  const path = new URL(req.url, "http://x").pathname.replace(/\/$/, "/index.html");
  const body = await readFile(join(root, path)).catch(() => null);
  res.writeHead(body ? 200 : 404, { "content-type": types[extname(path)] ?? "application/octet-stream" }).end(body);
}).listen(0);
await new Promise((ok) => server.once("listening", ok));
const home = `http://localhost:${server.address().port}/`;
const browser = await chromium.launch();

async function open(fake = {}, options = {}) {
  const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, ...options });
  const page = await context.newPage(), errors = [];
  page.on("pageerror", (e) => errors.push(e.message));
  await context.route("https://cdn.jsdelivr.net/**", (route) => route.fulfill({ contentType: "text/javascript", headers: { "access-control-allow-origin": "*" }, body: runtime }));
  await page.addInitScript((f) => (globalThis.fake = f), { go: true, distance: 0, logit: 6, r: 40, ...fake });
  await page.goto(home);
  await page.locator("html[data-ready] #samples [aria-pressed=true]").waitFor();
  return { page, errors, close: () => context.close() };
}
const done = (page) => page.getByText(/^Read in \d+ ms/).waitFor();
/** Draw a circle, in the 256 units the model sees: the image lies in the middle of that square. */
async function ring(page, x, y, r) {
  const box = await page.locator("#view").boundingBox();
  const [w, h] = (await page.locator("#film").getAttribute("data-size")).split("x").map(Number), n = Math.max(w, h);
  const at = (t) => [box.x + ((((x + r * Math.cos(t)) / 256) * n - (n - w) / 2) / w) * box.width, box.y + ((((y + r * Math.sin(t)) / 256) * n - (n - h) / 2) / h) * box.height];
  await page.mouse.move(...at(0));
  await page.mouse.down();
  for (let t = 0; t < 6.2; t += 0.1) await page.mouse.move(...at(t));
  await page.mouse.up();
}
const pink = (page) =>
  page.locator("#view").evaluate((c) => {
    const { data } = c.getContext("2d").getImageData(0, 0, c.width, c.height);
    let n = 0;
    for (let i = 0; i < data.length; i += 4) n += data[i] > 230 && data[i + 1] < 150 && data[i + 2] > 140;
    return n;
  });
const rows = (page) => page.locator("#pairs tr").allInnerTexts().then((all) => all.map((t) => t.replace(/\s+/g, " ").trim()));

const overlap = async (page) => Number((await rows(page))[0].split(" ").at(-1));

const tests = {
  async "every sample is read at once and the first screen says what the model found"() {
    const { page, errors, close } = await open();
    await done(page);
    await page.waitForFunction(() => ![...document.querySelectorAll(".says")].some((e) => /Waiting/.test(e.textContent)));
    assert.equal(await page.locator("#samples button").count(), 5);
    assert.ok((await page.locator(".says").allInnerTexts()).every((t) => /^\d+%, high range$/.test(t)), "the scripted network says the same of all");
    assert.equal(await page.locator("#headline").textContent(), "Leaning malignant");
    assert.ok((await pink(page)) > 200);
    const [you, model, book] = await page.locator("#sizes tbody tr").first().locator("td").allInnerTexts();
    assert.equal(you, "not drawn");
    assert.ok(Math.abs(Number(model) - (80 * 537) / 256) < 6, `a disc of 80 of the 256 units, in pixels of the image: ${model}`);
    assert.ok(Number(book) > 50);
    assert.deepEqual(errors, []);
    await close();
  },
  async "on request the model keeps quiet until the visitor has drawn, then both are compared"() {
    const { page, errors, close } = await open();
    await done(page);
    await page.locator("#blind").check();
    assert.equal(await page.locator("#after").isVisible(), false);
    assert.equal(await pink(page), 0);
    const said = await page.locator("body").innerText();
    assert.doesNotMatch(said, /label in the data set/, "the sample's name would give the answer away");
    assert.doesNotMatch(said, /\d%, (high|low|unsure) range/);
    await ring(page, 128, 128, 40);
    assert.ok((await overlap(page)) > 0.96, (await rows(page))[0]);
    assert.ok((await rows(page)).every((r) => /0\.\d\d|1\.00/.test(r)));
    assert.equal(await page.locator("#headline").textContent(), "Leaning malignant");
    await page.locator("#layers [value=you]").uncheck(); // it lies on top of the model's line here
    assert.ok((await pink(page)) > 200);
    await page.locator("#layers [value=model]").uncheck();
    assert.equal(await pink(page), 0);
    await page.locator("#again").click();
    assert.equal(await page.locator("#after").isVisible(), false);
    await page.locator("#skip").click();
    assert.ok(await page.locator("#after").isVisible());
    assert.deepEqual(errors, []);
    await close();
  },
  async "an outline drawn while the model still loads is kept and answered later"() {
    const { page, errors, close } = await open({ go: false });
    await page.getByText("The model is loading").waitFor();
    await ring(page, 150, 128, 40);
    assert.match(await page.locator("#ask").textContent(), /Your outline is compared with/);
    assert.equal(await page.locator("#sizes td:nth-child(3)").first().innerText(), "reading");
    await page.evaluate(() => (globalThis.fake.go = true));
    await page.locator("#after").waitFor();
    const got = await overlap(page);
    assert.ok(got >= 0.5 && got < 0.7, String(got));
    assert.deepEqual(errors, []);
    await close();
  },
  async "seeing no lump is an answer too"() {
    const { page, errors, close } = await open({ r: 0 }, { reducedMotion: "reduce" });
    await page.locator("#samples button").nth(3).click(); // the data set marks no lump here
    await page.getByText("BUS-UCLM, Vallez").waitFor();
    await done(page);
    await page.locator("#nothing").click();
    assert.deepEqual(await page.locator("#sizes tbody tr").first().locator("td").allInnerTexts(), ["no lump", "not drawn", "no lump"]);
    assert.ok((await rows(page)).every((r) => r.endsWith("none")));
    assert.equal(await page.locator("#headline").textContent(), "No lump that is clear enough");
    assert.equal(await page.locator("#ruler").isVisible(), false);
    assert.match(await page.locator("#samples [aria-pressed=true]").innerText(), /No clear lump\s+You saw no lump/);
    assert.deepEqual(errors, []);
    await close();
  },
  async "an outline can be made with the keyboard; a click is no outline"() {
    const { page, errors, close } = await open({ logit: -20, distance: 9 }, { reducedMotion: "reduce" });
    await done(page);
    await page.locator("#view").click();
    assert.match(await page.locator("#ask").textContent(), /too small/);
    await page.locator("#view").focus();
    for (const key of ["ArrowRight", "ArrowLeft", "Shift+ArrowUp", "Enter"]) await page.keyboard.press(key);
    const got = await overlap(page);
    assert.ok(got >= 0.6 && got < 0.8, String(got));
    assert.equal(await page.locator("#headline").textContent(), "Not sure enough to say");
    assert.ok(await page.locator("#odd").isVisible(), "a picture unlike the others is flagged");
    assert.ok(await page.locator("#maybe").isVisible());
    assert.deepEqual(errors, []);
    await close();
  },
  async "each image keeps its own outline, and the results can be saved"() {
    const { page, errors, close } = await open();
    await done(page);
    await ring(page, 128, 128, 40);
    await page.locator("#samples button").nth(0).click();
    assert.equal(await page.locator("#sizes td").nth(0).innerText(), "");
    assert.equal(await page.locator("#sizes tbody td").nth(0).innerText(), "not drawn");
    await page.locator("#samples button").nth(1).click();
    assert.ok((await overlap(page)) > 0.96);
    await page.locator("#file").setInputFiles({ name: "=1+1,.png", mimeType: "image/png", buffer: await readFile(join(root, "samples/bra-low.png")) });
    await page.locator("#samples li").nth(5).waitFor();
    await page.waitForFunction(() => ![...document.querySelectorAll(".says")].some((e) => /Waiting/.test(e.textContent)));
    const [file] = await Promise.all([page.waitForEvent("download"), page.locator("#save").click()]);
    const lines = (await readFile(await file.path(), "utf8")).trim().split("\n");
    assert.equal(lines.length, 7);
    assert.ok(lines[6].startsWith("\"'=1+1,.png\","), `a name is never a formula: ${lines[6]}`);
    assert.match(lines[2], /^Sample 2,Leaning malignant,0\.\d{3},\d+\.\d,\d+\.\d,\d+\.\d,\d+\.\d,\d+\.\d\d,(0\.9\d\d|1\.000),0\.\d{3},0\.\d{3}$/);
    assert.deepEqual(errors, []);
    await close();
  },
  async "own pictures are read, other files are refused, and a phone shows it all"() {
    const { page, errors, close } = await open({}, { viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
    await done(page);
    await page.locator("#file").setInputFiles({ name: "a.txt", mimeType: "text/plain", buffer: Buffer.from("no picture") });
    await page.getByText("This file could not be opened: a.txt").waitFor();
    await page.locator("#file").setInputFiles([join(root, "samples/bra-low.png"), join(root, "samples/bra-middle.png")]);
    await page.locator("#samples [aria-pressed=true]", { hasText: "bra-low.png" }).waitFor();
    await done(page);
    assert.equal(await page.locator("#samples button").count(), 7);
    assert.equal(await page.locator("#credit").textContent(), "");
    await page.locator("#view").scrollIntoViewIfNeeded();
    await ring(page, 128, 128, 30);
    assert.ok((await overlap(page)) > 0.6);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    await page.locator("#tab-accuracy").click();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    await page.setViewportSize({ width: 320, height: 700 });
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
    await page.locator("#tab-reader").click();
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 320);
    assert.deepEqual(errors, []);
    await close();
  },
  async "the work fits one screen, in few sizes of type"() {
    for (const [width, height] of [[1440, 900], [2560, 1355]]) {
      const { page, errors, close } = await open({}, { viewport: { width, height } });
      await done(page);
      await ring(page, 128, 128, 40);
      const seen = await page.evaluate(() => {
        const parts = ["#samples", "#save", "#layers", "#film", "#nothing", "#headline", "#ruler", "#sizes", "#pairs", "#named"], sizes = new Set();
        for (const el of document.querySelectorAll("body *")) if (el.checkVisibility() && [...el.childNodes].some((n) => n.nodeType === 3 && n.data.trim())) sizes.add(parseFloat(getComputedStyle(el).fontSize));
        return {
          scroll: document.documentElement.scrollHeight - innerHeight,
          out: parts.filter((p) => { const r = document.querySelector(p).getBoundingClientRect(); return !r.width || r.bottom > innerHeight + 1 || r.right > innerWidth + 1; }),
          sizes: [...sizes],
        };
      });
      assert.equal(seen.scroll, 0);
      assert.deepEqual(seen.out, []);
      assert.ok(Math.max(...seen.sizes) <= 20 && seen.sizes.length <= 5, String(seen.sizes));
      assert.deepEqual(errors, []);
      await close();
    }
  },
  async "the measurements have their own view"() {
    const { page, errors, close } = await open();
    await page.locator("#tab-accuracy").click();
    assert.ok(await page.locator("#reader").isHidden());
    assert.equal(await page.locator("#measured article").count(), 8);
    assert.match(await page.locator("#measured article").first().innerText(), /0\.820\s+0\.767 to 0\.869/);
    assert.deepEqual(errors, []);
    await close();
  },
};

const results = await Promise.allSettled(Object.values(tests).map((run) => run()));
results.forEach((r, i) => console.log(r.status === "fulfilled" ? "ok  " : "FAIL", Object.keys(tests)[i], r.reason?.message ?? ""));
await browser.close();
server.close();
process.exit(results.some((r) => r.status === "rejected") ? 1 : 0);
