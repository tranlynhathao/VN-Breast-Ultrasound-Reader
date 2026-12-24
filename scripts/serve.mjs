// node scripts/serve.mjs [port] [folder]: the page (web/, or a copy of it) on 127.0.0.1.
import { createServer } from "node:http";
import { readFile } from "node:fs/promises";
import { extname, join, normalize, resolve, sep } from "node:path";
import { fileURLToPath } from "node:url";

const root = process.argv[3] ? resolve(process.argv[3]) : fileURLToPath(new URL("../web", import.meta.url));
const TYPES = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".png": "image/png", ".woff2": "font/woff2", ".onnx": "application/octet-stream", ".txt": "text/plain; charset=utf-8" };

createServer(async (req, res) => {
  const path = normalize(join(root, decodeURIComponent(new URL(req.url, "http://x").pathname)));
  if (path !== root && !path.startsWith(root + sep)) return res.writeHead(403).end();
  const file = path === root || path === root + sep ? join(root, "index.html") : path;
  try {
    const body = await readFile(file);
    res.writeHead(200, { "content-type": TYPES[extname(file)] ?? "application/octet-stream" }).end(body);
  } catch {
    res.writeHead(404).end("not found");
  }
}).listen(Number(process.argv[2] ?? 8811), "127.0.0.1", function () {
  console.log(`http://127.0.0.1:${this.address().port}/`);
});
