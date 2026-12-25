// The page in a real browser. The model is replaced by a worker that answers at once, so nothing is downloaded.
//   npm i --no-save playwright && npx playwright install chromium && node --test web/test/*.test.mjs
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { readFileSync, realpathSync } from "node:fs";
import { createRequire } from "node:module";
import { dirname, join } from "node:path";
import { after, before, test } from "node:test";

const web = join(import.meta.dirname, ".."), need = createRequire(import.meta.url);
let chromium;
try {
  ({ chromium } = need(process.env.PLAYWRIGHT ? realpathSync(process.env.PLAYWRIGHT) : "playwright"));
} catch {
  // no browser here: the tests below are skipped
}
const skip = !chromium && "playwright is not installed", port = 8199, home = `http://localhost:${port}/`;
const samples = JSON.parse(readFileSync(join(web, "samples/samples.json"), "utf8"));
const worker = `onmessage = ({ data }) => {
  if (data.type === "choose") return postMessage({ type: "chosen", choice: { device: "wasm", dtype: "q4" } });
  postMessage({ type: "loading", bytes: 200e6 });
  postMessage({ type: "ready" });
  const words = [{ text: "Dùng", start: 0, end: 0.4, sure: 0.99 }, { text: "insulin,", start: 0.4, end: 1, sure: 0.98 }, { text: "metfomin.", start: 1, end: 1.6, sure: 0.2 }];
  postMessage({ type: "heard", id: data.id, words: words.slice(0, 2), seconds: 1 });
  postMessage({ type: "done", id: data.id, words });
};`;
let server, browser;

/** Two seconds of a tone as a WAV file. */
function wav(seconds = 2, rate = 8000) {
  const n = seconds * rate, b = Buffer.alloc(44 + n * 2);
  b.write("RIFF", 0); b.writeUInt32LE(36 + n * 2, 4); b.write("WAVEfmt ", 8); b.writeUInt32LE(16, 16); b.writeUInt16LE(1, 20); b.writeUInt16LE(1, 22);
  b.writeUInt32LE(rate, 24); b.writeUInt32LE(rate * 2, 28); b.writeUInt16LE(2, 32); b.writeUInt16LE(16, 34); b.write("data", 36); b.writeUInt32LE(n * 2, 40);
  for (let i = 0; i < n; i += 1) b.writeInt16LE(Math.round(9000 * Math.sin(i / 5)), 44 + i * 2);
  return b;
}
async function visit(width = 1440, height = 900) {
  const page = await browser.newPage({ viewport: { width, height }, acceptDownloads: true, serviceWorkers: "block" }), faults = [];
  page.on("pageerror", (e) => faults.push(e.message));
  page.on("console", (m) => m.type() === "error" && faults.push(m.text()));
  await page.route("**/lib/worker.js", (r) => r.fulfill({ contentType: "text/javascript", body: worker }));
  await page.goto(home);
  await page.waitForSelector("#text .w");
  return { page, faults };
}

before(async () => {
  if (skip) return;
  server = spawn(process.execPath, [join(web, "tools/serve.mjs"), String(port)]);
  await new Promise((r) => server.stdout.once("data", r));
  browser = await chromium.launch();
});
after(async () => {
  await browser?.close();
  server?.kill();
});

test("samples open with three versions, and the human one carries no marks", { skip }, async () => {
  const { page, faults } = await visit();
  for (const s of samples) {
    await page.click(`#samples button[data-id="${s.id}"]`);
    await page.waitForFunction((t) => document.querySelector("#sheet-title").textContent === t, s.title);
    assert.equal((await page.textContent("#text")).trim(), s.ours.map((w) => w[0]).join(" "));
    assert.match(await page.locator("#care").innerText(), /nghe lại/);
    await page.click("#versions button:nth-child(3)");
    assert.equal((await page.textContent("#text")).trim(), s.human);
    assert.equal(await page.locator("#text .off, #text .doubt").count(), 0);
    assert.ok(await page.locator("#care").isHidden());
  }
  assert.deepEqual(faults, []);
  await page.close();
});

test("the labels of the terms do not lie on each other or outside the strip", { skip }, async () => {
  for (const width of [1440, 900, 390]) {
    const { page } = await visit(width);
    for (const s of samples) {
      await page.click(`#samples button[data-id="${s.id}"]`);
      await page.waitForFunction((t) => document.querySelector("#sheet-title").textContent === t, s.title);
      const { boxes, strip } = await page.evaluate(() => ({ boxes: [...document.querySelectorAll("#pins b")].map((b) => b.getBoundingClientRect().toJSON()), strip: document.querySelector("#strip").getBoundingClientRect().toJSON() }));
      assert.ok(boxes.length > 0);
      boxes.forEach((a, i) => {
        assert.ok(a.left >= strip.left - 1 && a.right <= strip.right + 1, `${s.id} at ${width}`);
        for (const b of boxes.slice(i + 1)) assert.ok(a.right <= b.left + 0.5 || b.right <= a.left + 0.5 || a.bottom <= b.top + 0.5 || b.bottom <= a.top + 0.5, `${s.id} at ${width}`);
      });
    }
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    await page.close();
  }
});

test("a word moves the sound to where it is said", { skip }, async () => {
  const { page } = await visit();
  await page.locator("#text .w").nth(4).click();
  await page.waitForFunction(() => document.querySelector("#audio").currentTime > 0);
  assert.ok((await page.evaluate(() => document.querySelector("#audio").currentTime)) >= samples[0].ours[4][1]);
  await page.close();
});

test("an own file waits for a yes before the download, then gives text and subtitles", { skip }, async () => {
  const { page, faults } = await visit(390, 844);
  await page.setInputFiles("#file", { name: "kham benh.wav", mimeType: "audio/wav", buffer: wav() });
  await page.waitForSelector("#need:not([hidden])");
  assert.match(await page.textContent("#need-says"), /543 MB/);
  assert.equal(await page.locator("#text .w").count(), 0);
  await page.click("#fetch");
  await page.waitForFunction(() => document.querySelectorAll("#text .w").length === 3 && document.querySelector("#busy").hidden);
  assert.deepEqual(await page.locator("#text .term").allTextContents(), ["insulin,"]);
  assert.deepEqual(await page.locator("#text .doubt").allTextContents(), ["metfomin."]);
  const [file] = await Promise.all([page.waitForEvent("download"), page.click("#srt")]);
  assert.equal(file.suggestedFilename(), "kham benh.srt");
  assert.match(readFileSync(await file.path(), "utf8"), /^1\n00:00:00,000 --> 00:00:01,600\nDùng insulin, metfomin\.\n$/);
  assert.deepEqual(faults, []);
  await page.close();
});

test("a file that is no sound, or too short, is refused in words", { skip }, async () => {
  const { page } = await visit();
  await page.setInputFiles("#file", { name: "a.mp3", mimeType: "audio/mpeg", buffer: Buffer.from("not sound") });
  await page.waitForSelector("#notice:not([hidden])");
  assert.match(await page.textContent("#notice"), /không đọc được/);
  await page.setInputFiles("#file", { name: "b.wav", mimeType: "audio/wav", buffer: wav(0.2) });
  await page.waitForFunction(() => /quá ngắn/.test(document.querySelector("#notice").textContent));
  await page.close();
});

test("after one reload by itself the page may use all cores, and it opens again without a network", { skip }, async () => {
  const context = await browser.newContext(), page = await context.newPage();
  await page.goto(home);
  await page.waitForFunction(() => window.crossOriginIsolated && document.querySelectorAll("#text .w").length > 0, null, { timeout: 20000 });
  await page.waitForTimeout(500);
  await context.setOffline(true);
  await page.reload();
  await page.waitForSelector("#text .w");
  assert.ok(await page.evaluate(() => window.crossOriginIsolated));
  await context.close();
});
