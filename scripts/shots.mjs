// node scripts/shots.mjs OUT_DIR [url]: open the page at 1440 and 390 px, click every sample, check that the page says what
// the sample was chosen to show, save pictures, fail on errors. Needs Playwright with Chromium (NODE_PATH may point at a
// global install) and `make serve` running.
import { createRequire } from "node:module";
import { mkdirSync } from "node:fs";

const { chromium } = createRequire(import.meta.url)("playwright");
const out = process.argv[2] ?? "shots";
const url = process.argv[3] ?? "http://127.0.0.1:8811/";
const STATES = ["unsure_low", "high", "unsure", "none", "foreign"]; // in the order of web/samples/samples.json
mkdirSync(out, { recursive: true });
const browser = await chromium.launch();
const problems = [];

for (const width of [1440, 390]) {
  const page = await browser.newPage({ viewport: { width, height: width > 800 ? 900 : 844 } });
  page.on("pageerror", (e) => problems.push(`${width}: ${e.message}`));
  page.on("console", (m) => m.type() === "error" && problems.push(`${width}: ${m.text()}`));
  await page.goto(url);
  await page.getByText(/^Read in \d+ ms/).waitFor({ timeout: 300000 }); // the page opens with a sample
  const { mode } = await page.evaluate(async () => (await fetch("models/gate.json")).json());
  await page.screenshot({ path: `${out}/empty-${width}.png` });
  for (const [i, state] of STATES.entries()) {
    await page.evaluate(() => (document.getElementById("status").textContent = ""));
    await page.locator("#samples button").nth(i).click();
    await page.getByText(/^Read in \d+ ms/).waitFor({ timeout: 300000 });
    if (await page.locator("#after").isVisible()) problems.push(`${width} sample ${i}: the model speaks before the visitor`);
    await page.locator("#skip").click();
    await page.waitForTimeout(1700);
    const got = await page.locator(".reading").getAttribute("data-state");
    if (state === "foreign" && mode === "warn") {
      // the gate only warns: the picture is read anyway, under the banner
      if (!(await page.locator("#odd").isVisible())) problems.push(`${width} sample ${i}: no warning on a picture unlike the others`);
      if (!["unsure_low", "unsure", "none"].includes(got)) problems.push(`${width} sample ${i}: a picture unlike the others read as ${got}`);
    } else if (got !== state) problems.push(`${width} sample ${i}: read as ${got}, expected ${state}`);
    const wide = await page.evaluate(() => document.documentElement.scrollWidth - innerWidth);
    if (wide > 0) problems.push(`${width} ${state}: ${wide} px wider than the window`);
    console.log(width, state, "->", await page.locator("#headline").textContent(), await page.locator("#percent").textContent());
    await page.screenshot({ path: `${out}/${state}-${width}.png` });
  }
  await page.screenshot({ path: `${out}/full-${width}.png`, fullPage: true });
  const said = await page.locator("body").innerText();
  const calls = said.match(/lean(s|ing) benign|benign result/gi);
  if (calls) problems.push(`${width}: the page still calls something benign: ${calls.join(", ")}`);
  await page.close();
}
await browser.close();
if (problems.length) {
  console.error(problems.join("\n"));
  process.exit(1);
}
console.log("no errors");
