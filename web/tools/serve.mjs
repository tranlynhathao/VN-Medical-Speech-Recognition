// Look at the page on this computer:  node web/tools/serve.mjs [PORT] [FOLDER_OF_MODELS]
// With a folder of models, http://localhost:PORT/?models=/models/NAME takes the model from there.
import { createReadStream, existsSync, statSync } from "node:fs";
import { createServer } from "node:http";
import { extname, join, normalize, resolve } from "node:path";

const [port = "8123", models] = process.argv.slice(2), root = resolve(import.meta.dirname, "..");
const kinds = { ".html": "text/html; charset=utf-8", ".js": "text/javascript", ".mjs": "text/javascript", ".css": "text/css", ".json": "application/json", ".svg": "image/svg+xml", ".woff2": "font/woff2", ".m4a": "audio/mp4" };
createServer((request, response) => {
  const path = normalize(decodeURIComponent(new URL(request.url, "http://x").pathname)), inModels = models && path.startsWith("/models/");
  let file = inModels ? join(resolve(models), path.slice(7)) : join(root, path);
  if (existsSync(file) && statSync(file).isDirectory()) file = join(file, "index.html");
  if (!existsSync(file)) return response.writeHead(404).end();
  const { size } = statSync(file), head = { "content-type": kinds[extname(file)] ?? "application/octet-stream", "accept-ranges": "bytes" };
  const range = /^bytes=(\d+)-(\d*)$/.exec(request.headers.range ?? "");
  if (!range) return response.writeHead(200, { ...head, "content-length": size }), createReadStream(file).pipe(response);
  const start = +range[1], end = range[2] ? Math.min(+range[2], size - 1) : size - 1;
  response.writeHead(206, { ...head, "content-length": end - start + 1, "content-range": `bytes ${start}-${end}/${size}` });
  createReadStream(file, { start, end }).pipe(response);
}).listen(+port, "127.0.0.1", () => console.log(`http://localhost:${port}/`));
