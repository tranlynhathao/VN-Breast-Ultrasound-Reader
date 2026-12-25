// node scripts/portfolio.mjs OUT_DIR [url]: two pictures of the running page with a hand-drawn outline on the second sample next to
// the model's: 3840 x 2160 from a desktop window, and a phone-width column.
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const [out, url = "http://127.0.0.1:8811/"] = process.argv.slice(2);
const browser = await chromium.launch();
for (const [name, viewport, scale] of [["portfolio-16x9", { width: 1440, height: 810 }, 8 / 3], ["portfolio-390", { width: 390, height: 844 }, 3]]) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: scale });
  await page.goto(url);
  await page.getByText(/^Read in \d+ ms/).waitFor({ timeout: 300000 }); // the page opens with the second sample
  const box = await page.locator("#view").boundingBox();
  const at = (t) => [box.x + box.width * (0.55 + 0.3 * Math.cos(t) + 0.02 * Math.sin(3 * t)), box.y + box.height * (0.375 + 0.165 * Math.sin(t) + 0.012 * Math.cos(2 * t))];
  await page.mouse.move(...at(-1));
  await page.mouse.down();
  for (let t = -1; t < 5.2; t += 0.06) await page.mouse.move(...at(t));
  await page.mouse.up();
  await page.waitForFunction(() => ![...document.querySelectorAll(".says")].some((e) => /Waiting/.test(e.textContent)));
  await page.screenshot({ path: `${out}/${name}.png`, fullPage: name === "portfolio-390" });
  await page.close();
}
await browser.close();
