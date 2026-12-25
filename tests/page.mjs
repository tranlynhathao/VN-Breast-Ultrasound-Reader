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
  await page.locator("#samples [aria-pressed=true]").waitFor();
  return { page, errors, close: () => context.close() };
}
const done = (page) => page.getByText(/^Read in \d+ ms/).waitFor();
/** Draw a circle, in the 256 units the model sees. */
async function ring(page, x, y, r) {
  const box = await page.locator("#view").boundingBox();
  const at = (t) => [box.x + ((x + r * Math.cos(t)) / 256) * box.width, box.y + ((y + r * Math.sin(t)) / 256) * box.height];
  await page.mouse.move(...at(0));
  await page.mouse.down();
  for (let t = 0; t < 6.2; t += 0.1) await page.mouse.move(...at(t));
  await page.mouse.up();
}
const pink = (page) =>
  page.locator("#view").evaluate((c) => {
    const { data } = c.getContext("2d").getImageData(0, 0, c.width, c.height);
    let n = 0;
    for (let i = 0; i < data.length; i += 4) n += data[i] > 230 && data[i + 1] < 130 && data[i + 2] > 120;
    return n;
  });
const rows = (page) => page.locator("#pairs tr").allInnerTexts().then((all) => all.map((t) => t.replace(/\s+/g, " ").trim()));

const tests = {
  async "the model keeps quiet until the visitor has drawn, then both are compared"() {
    const { page, errors, close } = await open();
    await done(page);
    assert.equal(await page.locator("#after").isVisible(), false);
    assert.equal(await pink(page), 0);
    assert.doesNotMatch(await page.locator("body").innerText(), /label in the data set/, "the sample's name would give the answer away");
    await ring(page, 128, 128, 40);
    const match = await page.locator("#match").textContent();
    assert.ok(Number(/0\.\d\d|1\.00/.exec(match)[0]) > 0.96, match);
    assert.equal((await rows(page)).length, 3);
    assert.equal(await page.locator("#headline").textContent(), "Leaning malignant");
    await page.waitForTimeout(1900);
    assert.ok((await pink(page)) > 200);
    await page.locator("#show").uncheck();
    assert.equal(await pink(page), 0);
    assert.deepEqual(errors, []);
    await close();
  },
  async "an outline drawn while the model still loads is kept and answered later"() {
    const { page, errors, close } = await open({ go: false });
    await page.getByText("Loading the model").waitFor();
    await ring(page, 150, 128, 40);
    assert.match(await page.locator("#ask").textContent(), /Your answer is in/);
    await page.evaluate(() => (globalThis.fake.go = true));
    await page.locator("#after").waitFor();
    assert.match(await page.locator("#match").textContent(), /overlap 0\.[56]\d/);
    assert.deepEqual(errors, []);
    await close();
  },
  async "seeing no lump and only looking are answers too"() {
    const { page, errors, close } = await open({ r: 0 }, { reducedMotion: "reduce" });
    await page.locator("#samples button").nth(3).click(); // the data set marks no lump here
    await page.getByText("BUS-UCLM, Vallez").waitFor();
    await done(page);
    await page.locator("#nothing").click();
    assert.equal(await page.locator("#match").textContent(), "Neither you nor the model drew anything.");
    assert.deepEqual(await rows(page), ["the data set's annotator marked no lump"]);
    assert.equal(await page.locator("#headline").textContent(), "No lump that is clear enough");
    assert.equal(await page.locator("#ruler").isVisible(), false);
    await page.locator("#again").click();
    assert.equal(await page.locator("#after").isVisible(), false);
    await page.locator("#skip").click();
    assert.equal(await page.locator("#match").textContent(), "The model drew nothing.");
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
    assert.match(await page.locator("#match").textContent(), /overlap 0\.[67]\d/);
    assert.equal(await page.locator("#headline").textContent(), "Not sure enough to say");
    assert.ok(await page.locator("#odd").isVisible(), "a picture unlike the others is flagged");
    assert.ok(await page.locator("#maybe").isVisible());
    assert.deepEqual(errors, []);
    await close();
  },
  async "own pictures are read, other files are refused, and a phone shows it all"() {
    const { page, errors, close } = await open({}, { viewport: { width: 390, height: 844 }, reducedMotion: "reduce" });
    await done(page);
    await page.locator("#file").setInputFiles({ name: "a.txt", mimeType: "text/plain", buffer: Buffer.from("no picture") });
    await page.getByText("This file could not be opened").waitFor();
    await page.locator("#file").setInputFiles(join(root, "samples/bra-low.png"));
    await done(page);
    assert.equal(await page.locator("#credit").textContent(), "");
    await ring(page, 128, 128, 30);
    assert.equal((await rows(page)).length, 1);
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), 390);
    assert.deepEqual(errors, []);
    await close();
  },
};

const results = await Promise.allSettled(Object.values(tests).map((run) => run()));
results.forEach((r, i) => console.log(r.status === "fulfilled" ? "ok  " : "FAIL", Object.keys(tests)[i], r.reason?.message ?? ""));
await browser.close();
server.close();
process.exit(results.some((r) => r.status === "rejected") ? 1 : 0);
