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
const skip = !chromium && "playwright is not installed", port = +(process.env.PORT ?? 8199), home = `http://localhost:${port}/`;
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
async function visit(width = 1440, height = 900, model = worker) {
  const page = await browser.newPage({ viewport: { width, height }, acceptDownloads: true, serviceWorkers: "block" }), faults = [];
  page.on("pageerror", (e) => faults.push(e.message));
  page.on("console", (m) => m.type() === "error" && faults.push(m.text()));
  await page.route("**/lib/worker.js", (r) => r.fulfill({ contentType: "text/javascript", body: model }));
  await page.goto(home);
  await page.waitForSelector("html[data-ready]", { state: "attached" });
  return { page, faults };
}
const said = async (page) => (await page.locator("#text .w").allTextContents()).join(" ");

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
    await page.click(`#samples button[data-id="${s.id}"] b`);
    await page.waitForFunction((t) => document.querySelector("#sheet-title").textContent === t, s.title);
    assert.equal(await said(page), s.ours.map((w) => w[0]).join(" "));
    assert.match(await page.locator("#care").innerText(), /nghe lại/);
    await page.click("#versions button:nth-child(3)");
    assert.equal(await said(page), s.human);
    assert.equal(await page.locator("#text .off, #text .doubt").count(), 0);
    assert.equal(await page.locator("#list button").count(), 0);
  }
  assert.deepEqual(faults, []);
  await page.close();
});

test("on the time line no word lies on another, terms stand on the upper track, and the page never scrolls sideways", { skip }, async () => {
  for (const width of [2560, 1440, 900, 390, 320]) {
    const { page } = await visit(width);
    for (const s of samples) {
      await page.click(`#samples button[data-id="${s.id}"] b`);
      await page.waitForFunction((t) => document.querySelector("#sheet-title").textContent === t, s.title);
      for (const version of [1, 2, 3]) {
        await page.click(`#versions button:nth-child(${version})`);
        const { words, cut, terms, labels, wide } = await page.evaluate(() => {
          const box = (el) => { const r = el.getBoundingClientRect(); return { text: el.textContent, up: el.classList.contains("up"), left: r.left, right: r.right }; };
          const all = [...document.querySelectorAll("#lines .word")], roll = document.querySelector("#roll");
          return { words: all.map(box), cut: all.filter((w) => w.scrollWidth > w.clientWidth + 1).map((w) => w.textContent), terms: document.querySelectorAll("#text .term").length, labels: [...document.querySelectorAll("#list .why")].filter((w) => /^Nhãn ghi/.test(w.textContent)).length, wide: roll.scrollWidth - roll.clientWidth };
        });
        assert.equal(words.map((w) => w.text).join(" "), version === 3 ? s.human : (version === 1 ? s.ours : s.base).map((w) => w[0]).join(" "));
        assert.equal(words.filter((w) => w.up).length, terms);
        assert.deepEqual(cut, [], "every word fits its box");
        for (const line of [words.filter((w) => w.up), words.filter((w) => !w.up)])
          for (let i = 1; i < line.length; i += 1) assert.ok(line[i].left >= line[i - 1].right - 1, `${line[i - 1].text} | ${line[i].text}, ${s.id} at ${width}`);
        assert.equal(labels > 0, version < 3);
        if (width >= 1440) assert.equal(wide, 0, `${s.id} fits the screen at ${width}`);
      }
    }
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    await page.click("#tab-measured");
    assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
    await page.close();
  }
});

test("the work fits one screen, in few sizes of type", { skip }, async () => {
  for (const [width, height] of [[1440, 900], [2560, 1355]]) {
    const { page } = await visit(width, height);
    for (const s of samples) {
      await page.click(`#samples button[data-id="${s.id}"] b`);
      await page.waitForFunction((t) => document.querySelector("#sheet-title").textContent === t, s.title);
      const seen = await page.evaluate(() => {
        const parts = ["#record", "#samples li:last-child", "#model", "#versions", "#srt", "#text li:last-child", "#key", "#list li:last-child", "#care", "#play", "#strip"], sizes = new Set();
        for (const el of document.querySelectorAll("body *")) if (el.checkVisibility() && [...el.childNodes].some((n) => n.nodeType === 3 && n.data.trim())) sizes.add(parseFloat(getComputedStyle(el).fontSize));
        return {
          scroll: document.documentElement.scrollHeight - innerHeight,
          out: parts.filter((p) => { const r = document.querySelector(p).getBoundingClientRect(); return !r.width || r.bottom > innerHeight + 1 || r.right > innerWidth + 1; }),
          panes: ["#text", "#list", "#samples"].filter((p) => { const e = document.querySelector(p); return e.scrollHeight > e.clientHeight; }),
          sizes: [...sizes],
        };
      });
      assert.equal(seen.scroll, 0);
      assert.deepEqual([...seen.out, ...seen.panes], [], `${s.id} at ${width}`);
      assert.ok(Math.max(...seen.sizes) <= 20 && seen.sizes.length <= 5, String(seen.sizes));
    }
    await page.close();
  }
});

test("a line is corrected by typing: the marks, the count and the files follow, and it can be taken back", { skip }, async () => {
  const { page, faults } = await visit(), s = samples[0], whole = s.ours.map((w) => w[0]).join(" ");
  assert.equal(await page.textContent("#checked"), "Đã nghe lại 0 trên 6");
  const first = page.locator("#list li").first();
  assert.match(await first.innerText(), /Klebsiola[^]*Nhãn ghi: Klebsiella/);
  await first.locator(".fix").click();
  const box = page.locator("#text textarea");
  assert.equal(await box.evaluate((b) => b.value.slice(b.selectionStart, b.selectionEnd)), "Klebsiola");
  await page.keyboard.type("Klebsiella");
  await page.keyboard.press("Enter");
  assert.equal(await said(page), whole.replace("Klebsiola", "Klebsiella"));
  assert.match(await page.textContent("#differ"), /model này khác 3 chữ/);
  const [file] = await Promise.all([page.waitForEvent("download"), page.click("#txt")]);
  assert.match(readFileSync(await file.path(), "utf8"), /Klebsiella pneumoniae/);

  await page.locator("#list li", { hasText: "ram" }).first().locator(".ok").click();
  assert.match(await page.textContent("#checked"), /Đã nghe lại 1 trên/);
  await page.click("#undo");
  assert.equal(await said(page), whole);
  assert.ok(await page.locator("#undo").isDisabled());
  assert.equal(await page.textContent("#checked"), "Đã nghe lại 1 trên 6");

  await page.locator("#text .pen").first().click();
  await page.keyboard.type("không giữ lại");
  await page.keyboard.press("Escape");
  assert.equal(await said(page), whole);
  await page.locator("#text .pen").first().click();
  await box.fill("");
  await page.getByRole("button", { name: "Lưu dòng" }).click();
  assert.equal(await said(page), s.ours.slice(2).map((w) => w[0]).join(" "), "an empty line is taken out");
  assert.deepEqual(faults, []);
  await page.close();
});

test("a place on the list plays only its own piece", { skip }, async () => {
  const { page } = await visit();
  await page.locator("#list li", { hasText: "pneumoniae" }).locator(".hear").click();
  await page.waitForFunction(() => document.querySelector("#audio").currentTime > 3 && document.querySelector("#audio").paused, null, { timeout: 5000 });
  const [, start, end] = samples[0].ours.find((w) => w[0] === "pneumoniae"), now = await page.evaluate(() => document.querySelector("#audio").currentTime);
  assert.ok(now >= end && now < end + 0.8, `${start} to ${end}, stopped at ${now}`);
  await page.close();
});

test("while it plays, the time line follows the sound and only what was said stands in dark letters", { skip }, async () => {
  const { page, faults } = await visit();
  await page.click("#play");
  await page.waitForFunction(() => document.querySelector("#audio").currentTime > 3.2);
  await page.click("#play");
  const seen = await page.evaluate(() => {
    const strip = document.querySelector("#strip").getBoundingClientRect(), head = document.querySelector("#head").getBoundingClientRect().left;
    return { time: document.querySelector("#audio").currentTime, head: head - strip.left, wide: strip.width, lit: document.querySelector("#text .now")?.textContent, later: [...document.querySelectorAll("#lines .word")].map((w) => w.classList.contains("later")) };
  });
  assert.deepEqual(seen.later, samples[0].ours.map((w) => w[1] > seen.time));
  assert.ok(seen.head > 0 && seen.head < seen.wide * 0.5);
  await page.locator("#lines .word").nth(5).click();
  await page.waitForFunction((t) => Math.abs(document.querySelector("#audio").currentTime - t) < 0.6, samples[0].ours[5][1]);
  assert.deepEqual(faults, []);
  await page.close();
});

test("a recording is drawn while it is made and then waits to be transcribed", { skip }, async () => {
  const { page, faults } = await visit();
  // Two tones that swell and fade stand in for a microphone.
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const c = new AudioContext(), out = c.createMediaStreamDestination(), tone = c.createOscillator(), loud = c.createGain(), swell = c.createOscillator(), depth = c.createGain();
      swell.frequency.value = 1.7;
      depth.gain.value = loud.gain.value = 0.25;
      swell.connect(depth).connect(loud.gain);
      tone.connect(loud).connect(out);
      tone.start();
      swell.start();
      return out.stream;
    };
  });
  await page.click("#record");
  await page.waitForFunction(() => /0:0[2-9]/.test(document.querySelector("#record-time").textContent));
  assert.equal(await page.textContent("#sheet-title"), "Đang ghi âm");
  assert.equal(await page.locator("#lines .word").count(), 0);
  if (process.env.SHOT) await page.screenshot({ path: `${process.env.SHOT}-1.png` });
  await page.click("#record");
  await page.waitForSelector("#need:not([hidden])");
  assert.match(await page.textContent("#sheet-title"), /^Ghi âm lúc \d/);
  if (process.env.SHOT) await page.screenshot({ path: `${process.env.SHOT}-2.png` });
  await page.click("#fetch");
  await page.waitForFunction(() => document.querySelectorAll("#lines .word").length === 3);
  assert.deepEqual(await page.locator("#lines .word.up").allTextContents(), ["insulin,"]);
  assert.equal(await page.locator("#samples li.own button[aria-pressed=true]").count(), 1);
  if (process.env.SHOT) await page.waitForTimeout(900), await page.screenshot({ path: `${process.env.SHOT}-3.png` });
  assert.deepEqual(faults, []);
  await page.close();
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

test("several files are transcribed one after the other, each keeps its text, and a failure can be tried again", { skip }, async () => {
  const { page, faults } = await visit();
  await page.setInputFiles("#file", ["một", "hai", "ba"].map((n) => ({ name: `${n}.wav`, mimeType: "audio/wav", buffer: wav() })));
  await page.waitForFunction(() => document.querySelectorAll("#samples li.own").length === 3 && !document.querySelector("#need").hidden);
  await page.click("#fetch");
  await page.waitForFunction(() => [...document.querySelectorAll("#samples li.own .says")].every((e) => /2 chỗ cần nghe lại/.test(e.textContent)));
  assert.equal(await said(page), "Dùng insulin, metfomin.");
  await page.locator("#text .pen").click();
  await page.locator("#text textarea").fill("Dùng insulin, metformin.");
  await page.keyboard.press("Enter");
  assert.deepEqual(await page.locator("#samples li.own b").allTextContents(), ["một.wav", "hai.wav", "ba.wav"], "in the order given");
  assert.equal(await page.textContent("#sheet-title"), "một.wav");
  await page.locator("#samples li.own button").nth(1).click();
  assert.equal(await said(page), "Dùng insulin, metfomin.");
  await page.locator("#samples li.own button").nth(0).click();
  assert.equal(await said(page), "Dùng insulin, metformin.");
  assert.deepEqual(faults, []);
  await page.close();

  const mixed = await visit(1440, 900, `onmessage = ({ data }) => postMessage(data.type === "choose" ? { type: "chosen", choice: { device: "wasm", dtype: "q4" } } : { type: "done", id: data.id, words: [["tiêm", 0], ["10", 0.4], ["đơn", 0.7], ["vị", 1], ["inulin", 1.4]].map(([text, start]) => ({ text, start, end: start + 0.3, sure: 0.99 })) });`);
  await mixed.page.setInputFiles("#file", { name: "lieu.wav", mimeType: "audio/wav", buffer: wav() });
  await mixed.page.click("#fetch");
  await mixed.page.getByText("Hay bị viết nhầm từ “insulin”").waitFor();
  assert.deepEqual(await mixed.page.locator("#list b").allTextContents(), ["10", "inulin"], "a dose is to be checked too");
  await mixed.page.close();

  const broken = await visit(1440, 900, `let tries = 0; onmessage = ({ data }) => {
    if (data.type === "choose") return postMessage({ type: "chosen", choice: { device: "wasm", dtype: "q4" } });
    if ((tries += 1) === 1) return postMessage({ type: "failed", id: data.id, message: "Failed to fetch" });
    postMessage({ type: "done", id: data.id, words: [] });
  };`);
  await broken.page.setInputFiles("#file", { name: "a.wav", mimeType: "audio/wav", buffer: wav() });
  await broken.page.click("#fetch");
  await broken.page.getByText("Không tải được model").waitFor();
  await broken.page.click("#fetch");
  await broken.page.getByText("Không nghe thấy lời nói nào").waitFor();
  assert.equal(await broken.page.textContent("#samples li.own .says"), "Không có lời nói");
  assert.ok(await broken.page.locator("#srt").isDisabled());
  await broken.page.close();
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
