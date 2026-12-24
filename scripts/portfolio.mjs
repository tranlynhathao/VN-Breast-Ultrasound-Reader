// node scripts/portfolio.mjs OUT_DIR [url]: two pictures of the running page reading the second sample (outline and
// probability): 3840 x 2160 from a desktop window, and a phone-width column. The tables below are left out of the frame.
import { createRequire } from "node:module";

const { chromium } = createRequire(import.meta.url)("playwright");
const [out, url = "http://127.0.0.1:8811/"] = process.argv.slice(2);
const browser = await chromium.launch();
for (const [name, viewport, scale] of [["portfolio-16x9", { width: 1920, height: 1080 }, 2], ["portfolio-390", { width: 390, height: 844 }, 3]]) {
  const page = await browser.newPage({ viewport, deviceScaleFactor: scale });
  await page.goto(url);
  await page.getByText("Model đã sẵn sàng").waitFor({ timeout: 300000 });
  await page.locator("#samples button").nth(1).click();
  await page.getByText("Đọc xong").waitFor({ timeout: 300000 });
  await page.addStyleTag({ content: ".measured, footer { display: none } body { padding-bottom: 24px }" });
  await page.screenshot({ path: `${out}/${name}.png`, fullPage: name === "portfolio-390" });
  await page.close();
}
await browser.close();
