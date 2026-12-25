// node scripts/parity.mjs LIST.json OUT.json [url]: give each image file of LIST to the page and keep what it says.
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";

const { chromium } = createRequire(import.meta.url)("playwright");
const [list, out, url = "http://127.0.0.1:8811/"] = process.argv.slice(2);
const browser = await chromium.launch();
const page = await browser.newPage();
await page.goto(url);
await page.getByText(/^Read in \d+ ms/).waitFor({ timeout: 300000 }); // the page opens with a sample
const backend = await page.evaluate(async () => ((await navigator.gpu?.requestAdapter()) ? "webgpu" : "wasm"));
const rows = [];
for (const file of JSON.parse(readFileSync(list))) {
  const before = await page.locator("#samples button").count();
  await page.locator("#file").setInputFiles(file);
  await page.locator("#samples li").nth(before).locator("[aria-pressed=true]").waitFor();
  await page.getByText(/^Read in \d+ ms/).waitFor({ timeout: 300000 });
  rows.push(await page.locator(".reading").evaluate((e) => ({ state: e.dataset.state, p: Number(e.dataset.p), distance: Number(e.dataset.distance) })));
}
writeFileSync(out, JSON.stringify({ backend, rows }));
await browser.close();
