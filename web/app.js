import { local, MODEL } from "./lib/source.js";
import { borrow, differences, pairs, steady } from "./lib/score.js";
import { createStrip, small } from "./lib/strip.js";
import { findTerms, toSrt, toText } from "./lib/words.js";

const $ = (id) => document.getElementById(id);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const vn = (n, digits = 1) => n.toLocaleString("vi-VN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const LONGEST = 30 * 60;

const [terms, samples, measured] = await Promise.all(["data/terms.json", "samples/samples.json", "data/measured.json"].map((f) => fetch(f).then((r) => r.json())));
const audio = $("audio");
/** What is shown: { title, from, seconds, samples, versions: [{ name, words, against }], pick, own, track } */
let open = null;
let turn = 0;
let recorder;

// ---- the strip and the sheet

const strip = createStrip({ strip: $("strip"), roll: $("roll"), lines: $("lines"), canvas: $("canvas"), head: $("head") }, (second) => {
  audio.currentTime = second;
  audio.play();
});
const termsOf = (words) => new Set(findTerms(words, terms).flatMap(([a, b]) => Array.from({ length: b - a + 1 }, (_, i) => a + i)));

/** What the data set wrote where the machine wrote something else. */
function notesOf(words, against) {
  const texts = against.map((w) => w.text);
  return differences(words.map((w) => w.text), texts).filter((d) => d.end > d.start).map((d) => ({ at: Math.min(d.from, words.length - 1), text: `nhãn: ${texts.slice(d.start, d.end).join(" ")}` }));
}

/** fresh: the number of words that were already there, the rest land one after the other. */
function write({ fresh = Infinity, first = false } = {}) {
  const { words = [], against, human } = open.versions[open.pick] ?? {}, into = $("text"), term = termsOf(words);
  const shared = against ? new Set(pairs(words.map((w) => w.text), against.map((w) => w.text)).map(([i]) => i)) : null;
  const doubt = new Set(human ? [] : words.flatMap((w, i) => (w.sure !== undefined && w.sure < measured.doubt.below ? [i] : [])));
  into.replaceChildren(...words.flatMap((w, i) => {
    const span = document.createElement("span");
    span.className = "w";
    span.dataset.i = i;
    if (term.has(i)) span.classList.add("term");
    if (doubt.has(i)) {
      span.classList.add("doubt");
      span.title = "Máy không chắc chữ này, hãy nghe lại";
    }
    if (shared && !shared.has(i)) span.classList.add("off");
    span.textContent = w.text;
    return [span, " "];
  }));
  $("key-off").hidden = !shared;
  $("key-doubt").hidden = !!human;
  $("foot").hidden = !words.length;
  $("care").hidden = !!human || !words.length;
  strip.write(steady(words, open.seconds), { term, doubt, notes: against ? notesOf(words, against) : [], fresh, first });
  if (open.track) small(open.track, words, term, open.seconds);
  follow();
}

function show(first) {
  $("sheet-title").textContent = open.title;
  $("sheet-from").textContent = open.from ?? "";
  const box = $("versions");
  box.hidden = open.versions.length < 2;
  box.replaceChildren(...open.versions.map((v, i) => {
    const b = document.createElement("button");
    b.type = "button";
    b.textContent = v.name;
    b.setAttribute("aria-pressed", String(i === open.pick));
    b.onclick = () => {
      open.pick = i;
      for (const [k, other] of [...box.children].entries()) other.setAttribute("aria-pressed", String(k === i));
      write();
    };
    return b;
  }));
  seek.max = open.seconds;
  seek.value = 0;
  $("clock").textContent = "0:00";
  strip.hear(open.samples);
  write({ fresh: 0, first });
}

/** Light the word that is being said. */
function follow() {
  const now = audio.currentTime, words = open?.versions[open.pick]?.words ?? [], i = words.findIndex((w) => w.start !== undefined && now >= w.start && now < w.end);
  const lit = $("text").querySelector(".now"), want = i >= 0 && (now > 0 || !audio.paused) ? $("text").querySelector(`[data-i="${i}"]`) : null;
  if (lit === want) return;
  lit?.classList.remove("now");
  want?.classList.add("now");
}

function tick() {
  if (!open || recorder) return;
  seek.value = audio.currentTime;
  seek.setAttribute("aria-valuetext", clock(audio.currentTime));
  $("clock").textContent = clock(audio.currentTime);
  strip.move(audio.ended ? 0 : audio.currentTime, !audio.paused);
  follow();
  if (!audio.paused) requestAnimationFrame(tick);
}
audio.onplay = () => ($("play").classList.add("on"), $("play").setAttribute("aria-label", "Dừng"), tick());
audio.onpause = audio.onended = () => ($("play").classList.remove("on"), $("play").setAttribute("aria-label", "Phát"), tick());
audio.onseeked = tick;
$("play").onclick = () => (audio.paused ? audio.play() : audio.pause());
$("text").onclick = (e) => {
  const w = open?.versions[open.pick]?.words[e.target.dataset?.i];
  if (w?.start === undefined) return;
  audio.currentTime = w.start + 0.01;
  audio.play();
};
addEventListener("keydown", (e) => {
  if (e.key !== " " || e.target.closest("button, a, input, label")) return;
  e.preventDefault();
  $("play").click();
});

// ---- the row of sounds: every one in small, as long as it lasts

const seek = document.createElement("input");
Object.assign(seek, { id: "seek", type: "range", min: 0, max: 1, step: 0.01, value: 0 });
seek.setAttribute("aria-label", "Vị trí nghe");
seek.oninput = () => (audio.currentTime = +seek.value);

function track(id, title, seconds, onclick) {
  const li = document.createElement("li"), b = document.createElement("button"), line = document.createElement("span"), name = document.createElement("b"), time = document.createElement("span"), canvas = document.createElement("canvas");
  li.style.setProperty("--long", Math.max(5, Math.min(24, seconds)));
  b.type = "button";
  b.dataset.id = id;
  name.textContent = title;
  time.textContent = clock(Math.round(seconds));
  line.append(name, time);
  b.append(line, canvas);
  b.onclick = onclick;
  li.append(b);
  return li;
}
function press(id) {
  for (const li of $("samples").children) {
    const on = li.firstChild.dataset.id === id;
    li.firstChild.setAttribute("aria-pressed", String(on));
    if (on) li.append(seek);
  }
}
const timed = (list) => list.map(([text, start, end, sure]) => ({ text, start: start ?? undefined, end: end ?? undefined, sure: sure ?? undefined }));
const smalls = () => samples.forEach((s, i) => {
  const words = timed(s.ours);
  small($("samples").querySelector(`[data-id="${s.id}"] canvas`), words, termsOf(words), s.seconds);
});
let wide = 0;
new ResizeObserver(([{ contentRect }]) => {
  if (contentRect.width === wide) return;
  wide = contentRect.width;
  smalls();
  if (open?.own) small(open.track, open.versions[0].words, termsOf(open.versions[0].words), open.seconds);
}).observe($("samples"));

// ---- sound

async function decode(buffer) {
  const heard = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(buffer), out = new Float32Array(heard.length);
  for (let c = 0; c < heard.numberOfChannels; c += 1) heard.getChannelData(c).forEach((v, i) => (out[i] += v / heard.numberOfChannels));
  return out;
}

let url;
function play(blob) {
  URL.revokeObjectURL(url);
  audio.src = url = URL.createObjectURL(blob);
}

const say = (text) => (($("notice").hidden = !text), ($("notice").textContent = text ?? ""));
const quiet = () => (($("busy").hidden = $("need").hidden = true), say());

async function openSample(s) {
  const mine = ++turn;
  audio.pause();
  press(s.id);
  const file = await fetch(`samples/${s.file}`).then((r) => r.arrayBuffer()), sound = await decode(file.slice(0));
  if (mine !== turn) return;
  quiet();
  play(new Blob([file], { type: "audio/mp4" }));
  const ours = timed(s.ours), human = borrow(s.human.split(" "), ours);
  open = { title: s.title, from: `${s.about}. ${s.from}`, samples: sound, seconds: sound.length / 16000, pick: 0, versions: [
    { name: "Model này", words: ours, against: human },
    { name: "Model gốc", words: timed(s.base), against: human },
    { name: "Nhãn bộ dữ liệu", words: human, human: true },
  ] };
  show(!arrived);
  toStage();
}

/** On a narrow screen the row of sounds lies below the strip: go back up to it. */
let arrived = false;
function toStage() {
  if (arrived && $("strip").getBoundingClientRect().top < 0) $("strip").scrollIntoView({ block: "start" });
  arrived = true;
}

async function openOwn(blob, title) {
  const mine = ++turn;
  audio.pause();
  let sound;
  try {
    sound = await decode(await blob.arrayBuffer());
  } catch {
    return say("Trình duyệt không đọc được tệp này. Hãy thử mp3, m4a, wav hoặc ogg.");
  }
  if (mine !== turn) return;
  const seconds = sound.length / 16000;
  if (seconds < 0.3) return say("Đoạn này quá ngắn, chưa nghe được gì.");
  if (seconds > LONGEST) return say(`Đoạn này dài ${clock(seconds)}. Trang nhận tối đa ${LONGEST / 60} phút, hãy cắt nhỏ rồi mở lại.`);
  quiet();
  play(blob);
  $("samples").querySelector(".own")?.remove();
  const li = track("own", title, seconds, () => (audio.currentTime = 0));
  li.className = "own";
  $("samples").prepend(li);
  press("own");
  open = { title, from: "", samples: sound, seconds, pick: 0, own: true, track: li.querySelector("canvas"), versions: [{ name: "Model này", words: [] }] };
  show();
  if (ready || (await stored())) run();
  else ask();
  toStage();
}

// ---- the model

const worker = new Worker("lib/worker.js", { type: "module" }), from = local(location);
let choice, ready = false, running = null;
const size = () => measured.megabytes[choice.dtype];
const stored = async () => {
  try {
    const keys = await (await caches.open("transformers-cache")).keys();
    return keys.some((k) => k.url.includes(from ?? MODEL.repo) && k.url.includes(choice.dtype));
  } catch {
    return false;
  }
};

async function tell() {
  const where = choice.device === "webgpu" ? "card đồ hoạ" : "CPU, sẽ chậm hơn";
  $("model").textContent = ready ? `Model đã sẵn sàng, chạy trên ${where}.` : (await stored()) ? `Model đã có trong máy, chạy trên ${where}.` : `Lần đầu cần tải model ${size()} MB, chạy trên ${where}.`;
}
function ask() {
  $("need").hidden = false;
  $("need-says").textContent = `Cần tải model ${size()} MB, một lần duy nhất. Sau đó trang chép được cả khi mất mạng.`;
}
$("fetch").onclick = () => run();

function run() {
  quiet();
  $("busy").hidden = false;
  $("busy-says").textContent = ready ? "Đang nghe…" : "Đang mở model…";
  $("bar").removeAttribute("value");
  running = { id: turn, sheet: open, began: 0 };
  worker.postMessage({ type: "run", id: turn, choice, from, samples: open.samples });
}

worker.onmessage = async ({ data }) => {
  if (data.type === "chosen") {
    choice = data.choice;
    tell();
    return cores();
  }
  if (data.type === "loading") {
    const megabytes = data.bytes / 1e6, share = Math.min(1, megabytes / size());
    $("bar").value = share;
    $("busy-says").textContent = share < 1 ? `Đang tải model: ${Math.round(megabytes)} / ${size()} MB` : "Đang mở model…";
    return;
  }
  if (data.type === "ready") {
    ready = true;
    running.began = performance.now();
    $("bar").removeAttribute("value");
    $("busy-says").textContent = "Đang nghe…";
    return tell();
  }
  if (data.id !== turn || running?.sheet !== open) return;
  if (data.type === "failed") {
    $("busy").hidden = true;
    console.error(data.message);
    return say(/fetch|network|load/i.test(data.message) ? "Không tải được model. Hãy kiểm tra mạng rồi mở lại tệp." : "Máy này không chạy được model: có thể thiếu bộ nhớ. Hãy đóng bớt thẻ rồi thử lại.");
  }
  const known = open.versions[0].words.length;
  open.versions[0].words = data.words;
  write({ fresh: known });
  strip.toEnd();
  if (data.type === "heard") {
    running.began ||= performance.now();
    const left = ((performance.now() - running.began) / data.seconds) * (open.seconds - data.seconds) / 1000;
    $("bar").value = data.seconds / open.seconds;
    $("busy-says").textContent = `Đã chép ${clock(data.seconds)} / ${clock(open.seconds)}${left > 5 ? `, còn khoảng ${left < 90 ? `${Math.ceil(left / 5) * 5} giây` : `${Math.ceil(left / 60)} phút`}` : ""}`;
  } else {
    $("busy").hidden = true;
    if (!data.words.length) say("Không nghe thấy lời nói nào trong đoạn này.");
  }
};
worker.postMessage({ type: "choose" });

/** The service worker keeps the page for use without a network. A computer without a usable graphics card also needs it
 *  for more than one CPU core, and that takes one reload: done only while nothing has been opened or played yet. */
async function cores() {
  if (!("serviceWorker" in navigator)) return;
  await navigator.serviceWorker.register("sw.js");
  await navigator.serviceWorker.ready;
  if (choice.device === "webgpu" || crossOriginIsolated || sessionStorage.getItem("medical-speech-cores")) return;
  sessionStorage.setItem("medical-speech-cores", "asked");
  if (!open?.own && !recorder && audio.paused && !audio.currentTime) location.reload();
}

// ---- giving sound

$("file").onchange = (e) => {
  const [file] = e.target.files;
  if (file) openOwn(file, file.name);
  e.target.value = "";
};
for (const type of ["dragover", "drop"]) addEventListener(type, (e) => {
  e.preventDefault();
  if (type === "drop" && e.dataTransfer.files[0]) openOwn(e.dataTransfer.files[0], e.dataTransfer.files[0].name);
});

$("record").onclick = async () => {
  if (recorder) return recorder.stop();
  let stream;
  try {
    stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1 } });
  } catch {
    return say("Trang chưa được phép dùng micro. Hãy cho phép trong thanh địa chỉ rồi bấm lại.");
  }
  audio.pause();
  turn += 1;
  quiet();
  const parts = [], began = performance.now(), button = $("record");
  const ears = new AudioContext(), ear = ears.createAnalyser(), wave = new Float32Array(1024), put = strip.tape();
  ear.fftSize = 1024;
  ears.createMediaStreamSource(stream).connect(ear);
  let loud = 0.05;
  (function listen() {
    if (!recorder && parts.length) return;
    ear.getFloatTimeDomainData(wave);
    const v = Math.sqrt(wave.reduce((a, x) => a + x * x, 0) / wave.length);
    loud = Math.max(loud, v);
    put((v / loud) ** 0.8, (performance.now() - began) / 1000);
    if (ears.state !== "closed") requestAnimationFrame(listen);
  })();
  recorder = new MediaRecorder(stream);
  recorder.ondataavailable = (e) => parts.push(e.data);
  const count = setInterval(() => {
    const s = (performance.now() - began) / 1000;
    $("record-time").textContent = clock(s);
    if (s > LONGEST - 1) recorder?.stop();
  }, 250);
  recorder.onstop = () => {
    clearInterval(count);
    stream.getTracks().forEach((t) => t.stop());
    ears.close();
    const { mimeType } = recorder;
    recorder = null;
    button.classList.remove("on");
    $("record-says").textContent = "Ghi âm";
    $("record-time").textContent = "";
    openOwn(new Blob(parts, { type: mimeType }), "Bản ghi của bạn");
  };
  recorder.start();
  button.classList.add("on");
  $("record-says").textContent = "Dừng và chép";
  $("record-time").textContent = "0:00";
};

// ---- taking the text

const words = () => open.versions[open.pick].words, name = () => open.title.replace(/\.[^.]+$/, "").replace(/[\\/:*?"<>|]+/g, " ").trim() || "ban-chep";
function save(text, ending) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" }));
  a.download = `${name()}.${ending}`;
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("copy").onclick = async (e) => {
  const button = e.currentTarget, before = "Chép vào bộ nhớ";
  try {
    await navigator.clipboard.writeText(toText(words()));
    button.textContent = "Đã chép";
  } catch {
    button.textContent = "Trình duyệt không cho chép";
  }
  setTimeout(() => (button.textContent = before), 1800);
};
$("txt").onclick = () => save(toText(words()), "txt");
$("srt").onclick = () => save(toSrt(words()), "srt");

// ---- samples and measurements

$("samples").replaceChildren(...samples.map((s) => track(s.id, s.title, s.seconds, () => openSample(s))));

$("scores-intro").textContent = measured.intro;
$("scores-note").textContent = measured.note;
$("scores-failed").textContent = measured.failed;
$("how-small").textContent = measured.small;
$("care").textContent = measured.care;
$("how-unsure").textContent = measured.unsure;
$("scores").replaceChildren(...measured.charts.map(({ title, about, top, rows }) => {
  const box = document.createElement("div"), h = document.createElement("h3"), p = document.createElement("p");
  h.textContent = title;
  p.textContent = about;
  box.append(h, p, ...rows.map(({ name, value, ours }) => {
    const row = document.createElement("div"), label = document.createElement("span"), hundred = document.createElement("canvas"), number = document.createElement("b");
    row.className = ours ? "score ours" : "score";
    label.textContent = name;
    number.textContent = `${vn(value)}%`;
    hundred.dataset.wrong = top === 100 ? 100 - value : value;
    row.append(label, number, hundred);
    return row;
  }));
  return box;
}));
/** A hundred words in a row. The wrong ones have fallen off the line, the last of them only as far as its share. */
function hundreds() {
  for (const canvas of $("scores").querySelectorAll("canvas")) {
    const { width, height } = canvas.getBoundingClientRect(), scale = devicePixelRatio || 1, g = canvas.getContext("2d"), wrong = +canvas.dataset.wrong, step = width / 100;
    canvas.width = Math.round(width * scale);
    canvas.height = Math.round(height * scale);
    g.scale(scale, scale);
    const many = Math.ceil(wrong), falls = new Map(Array.from({ length: many }, (_, k) => [Math.floor(((k + 0.5) * 100) / many), Math.min(1, wrong - k)]));
    for (let i = 0; i < 100; i += 1) {
      const fall = falls.get(i) ?? 0;
      g.fillStyle = fall ? "#e0412d" : "#3a0716";
      g.fillRect(i * step, fall * (height - 20), Math.max(1.5, step - 2), 20);
    }
  }
}
new ResizeObserver(hundreds).observe($("scores"));

await document.fonts.load("800 80px Anybody", "aạ");
await openSample(samples[0]);
