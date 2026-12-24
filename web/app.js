import { local, MODEL } from "./lib/source.js";
import { bare, findTerms, peaks, same, toSrt, toText } from "./lib/words.js";

const $ = (id) => document.getElementById(id);
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const vn = (n, digits = 1) => n.toLocaleString("vi-VN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const LONGEST = 30 * 60;

const [terms, samples, measured] = await Promise.all(["data/terms.json", "samples/samples.json", "data/measured.json"].map((f) => fetch(f).then((r) => r.json())));
const audio = $("audio");
/** What the sheet shows: { title, from, seconds, bars, versions: [{ name, words, against }], pick, own } */
let open = null;
let turn = 0;
let recorder;

// ---- the sheet

function draw() {
  const canvas = $("canvas"), { width, height } = canvas.getBoundingClientRect(), scale = devicePixelRatio || 1;
  if (!open || !width) return;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  const g = canvas.getContext("2d"), n = Math.floor(width / 4), bars = peaks(open.samples, n), at = audio.currentTime / open.seconds;
  g.scale(scale, scale);
  bars.forEach((v, i) => {
    const h = Math.max(2, v * (height - 4));
    g.fillStyle = (i + 0.5) / n <= at ? "#10263f" : "#9fb4c7";
    g.beginPath();
    g.roundRect(i * 4, (height - h) / 2, 2.6, h, 1.3);
    g.fill();
  });
}

/** Labels of the terms above the waveform, in two rows. One that has no room is left out: it is still marked in the text. */
function pin() {
  const box = $("pins"), width = box.parentElement.clientWidth, version = open?.versions[open.pick];
  box.replaceChildren();
  if (!version) return;
  const free = [0, 0];
  for (const [a, b] of findTerms(version.words, terms)) {
    const start = version.words[a].start;
    if (start === undefined) continue;
    const x = Math.min(width - 1, (start / open.seconds) * width), line = document.createElement("span"), label = document.createElement("b");
    label.textContent = version.words.slice(a, b + 1).map((w) => bare(w.text)).join(" ");
    line.append(label);
    line.style.left = `${x}px`;
    box.append(line);
    const w = label.offsetWidth + 6, left = x + w > width, from = left ? x - w : x, row = free.findIndex((end) => from >= end);
    if (row < 0) line.remove();
    else {
      free[row] = from + w;
      line.classList.toggle("left", left);
      line.classList.toggle("low", row === 1);
    }
  }
}

function write() {
  const { words = [], against, human } = open.versions[open.pick] ?? {}, into = $("text"), term = new Set(findTerms(words, terms).flatMap(([a, b]) => Array.from({ length: b - a + 1 }, (_, i) => a + i)));
  const match = against ? same(words.map((w) => w.text), against.map((w) => w.text)) : null;
  into.replaceChildren(...words.flatMap((w, i) => {
    const span = document.createElement("span");
    span.className = "w";
    span.dataset.i = i;
    if (term.has(i)) span.classList.add("term");
    if (!human && w.sure !== undefined && w.sure < measured.doubt.below) {
      span.classList.add("doubt");
      span.title = "Máy không chắc chữ này, hãy nghe lại";
    }
    if (match && !match[i]) span.classList.add("off");
    span.textContent = w.text;
    return [span, " "];
  }));
  $("key-off").hidden = !match;
  $("key-doubt").hidden = !!human;
  $("foot").hidden = !words.length;
  $("care").hidden = !!human || !words.length;
  pin();
  follow();
}

function show() {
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
  $("seek").max = open.seconds;
  $("clock").textContent = `0:00 / ${clock(open.seconds)}`;
  write();
  draw();
}

/** Light the word that is being said. */
function follow() {
  const now = audio.currentTime, words = open?.versions[open.pick]?.words ?? [], i = words.findIndex((w) => w.start !== undefined && now >= w.start && now < w.end);
  $("text").querySelector(".now")?.classList.remove("now");
  if (i >= 0 && (now > 0 || !audio.paused)) $("text").children[i]?.classList.add("now");
}

function tick() {
  $("seek").value = audio.currentTime;
  $("seek").setAttribute("aria-valuetext", clock(audio.currentTime));
  $("clock").textContent = `${clock(audio.currentTime)} / ${clock(open?.seconds ?? 0)}`;
  draw();
  follow();
  if (!audio.paused) requestAnimationFrame(tick);
}
audio.onplay = () => ($("play").classList.add("on"), $("play").setAttribute("aria-label", "Dừng"), tick());
audio.onpause = audio.onended = () => ($("play").classList.remove("on"), $("play").setAttribute("aria-label", "Phát"), tick());
audio.onseeked = tick;
$("play").onclick = () => (audio.paused ? audio.play() : audio.pause());
$("seek").oninput = (e) => (audio.currentTime = +e.target.value);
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
new ResizeObserver(() => open && (draw(), pin())).observe($("strip"));
document.fonts.ready.then(() => open && pin());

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

const press = (id) => document.querySelectorAll("#samples button").forEach((b) => b.setAttribute("aria-pressed", String(b.dataset.id === id)));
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
  const human = s.human.split(" ").map((text) => ({ text })), words = (list) => list.map(([text, start, end, sure]) => ({ text, start: start ?? undefined, end: end ?? undefined, sure: sure ?? undefined }));
  open = { title: s.title, from: s.from, samples: sound, seconds: sound.length / 16000, pick: 0, versions: [
    { name: "Model này", words: words(s.ours), against: human },
    { name: "Model gốc", words: words(s.base), against: human },
    { name: "Nhãn bộ dữ liệu", words: human, human: true },
  ] };
  show();
  toSheet();
}

/** On a narrow screen the sheet lies below the buttons. */
let arrived = false;
function toSheet() {
  if (arrived && matchMedia("(max-width: 860px)").matches) $("sheet").scrollIntoView({ block: "start" });
  arrived = true;
}

async function openOwn(blob, title) {
  const mine = ++turn;
  audio.pause();
  press();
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
  open = { title, from: clock(seconds), samples: sound, seconds, pick: 0, own: true, versions: [{ name: "Model này", words: [] }] };
  show();
  if (ready || (await stored())) run();
  else ask();
  toSheet();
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
  open.versions[0].words = data.words;
  write();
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
  const parts = [], began = performance.now(), button = $("record");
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

$("samples").replaceChildren(...samples.map((s) => {
  const li = document.createElement("li"), b = document.createElement("button"), t = document.createElement("span"), time = document.createElement("span"), small = document.createElement("small");
  b.type = "button";
  b.dataset.id = s.id;
  t.textContent = s.title;
  time.textContent = clock(s.seconds);
  time.className = "time";
  small.textContent = s.about;
  b.append(t, time, small);
  b.onclick = () => openSample(s);
  li.append(b);
  return li;
}));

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
    const row = document.createElement("div"), label = document.createElement("span"), track = document.createElement("span"), bar = document.createElement("i"), number = document.createElement("b");
    row.className = ours ? "score ours" : "score";
    label.textContent = name;
    bar.style.width = `${(value / top) * 100}%`;
    track.append(bar);
    number.textContent = `${vn(value)}%`;
    row.append(label, track, number);
    return row;
  }));
  return box;
}));
await openSample(samples[0]);
