import { mend, places } from "./lib/check.js";
import { local, MODEL } from "./lib/source.js";
import { borrow, distance, pairs, steady } from "./lib/score.js";
import { createStrip, loudness, small } from "./lib/strip.js";
import { cues, findTerms, toSrt, toText } from "./lib/words.js";

const $ = (id) => document.getElementById(id);
const make = (name, more = {}, ...inside) => {
  const el = Object.assign(document.createElement(name), more);
  el.append(...inside);
  return el;
};
const clock = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;
const vn = (n, digits = 1) => n.toLocaleString("vi-VN", { minimumFractionDigits: digits, maximumFractionDigits: digits });
const LONGEST = 30 * 60;
const SHAPES = { play: "M6 3.5v13l10.5-6.5z", pen: "M4 16l1-3.8 8.3-8.300a1.5 1.5 0 0 1 2.2 0l.6.6a1.5 1.5 0 0 1 0 2.200L7.8 15z" };
function shape(name) {
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg"), path = document.createElementNS(svg.namespaceURI, "path");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("aria-hidden", "true");
  path.setAttribute("d", SHAPES[name]);
  svg.append(path);
  return svg;
}

const [terms, samples, measured] = await Promise.all(["data/terms.json", "samples/samples.json", "data/measured.json"].map((f) => fetch(f).then((r) => r.json())));
const audio = $("audio");
/** Every sound in the list: { id, title, from, seconds, loud, blob, versions: [{ name, words, against, past, seen }], pick, own, state } */
const sounds = [];
/** The one that is shown. */
let open = null;
let turn = 0;
let recorder;
let until = null; // a short piece is played up to here

// ---- the two parts of the page

const tabs = [...document.querySelectorAll("[role=tab]")];
function part(hash) {
  const at = hash.length > 1 ? document.getElementById(hash.slice(1)) : null, view = at?.closest("[role=tabpanel]") ?? $("ban-chep");
  for (const t of tabs) {
    const on = t.hash === `#${view.id}`;
    t.setAttribute("aria-selected", String(on));
    t.tabIndex = on ? 0 : -1;
    document.querySelector(t.hash).hidden = !on;
  }
  if (at && at !== view) at.scrollIntoView();
}
for (const [i, t] of tabs.entries()) {
  t.onclick = (e) => {
    e.preventDefault();
    history.replaceState(null, "", t.hash);
    part(t.hash);
  };
  t.onkeydown = (e) => {
    const step = { ArrowRight: 1, ArrowLeft: -1 }[e.key];
    if (!step) return;
    const next = tabs[(i + step + tabs.length) % tabs.length];
    next.focus();
    next.click();
  };
}
addEventListener("hashchange", () => part(location.hash));

// ---- the transcript, the places to check, and the time line

const strip = createStrip({ strip: $("strip"), roll: $("roll"), lines: $("lines"), wave: $("wave"), canvas: $("canvas"), head: $("head") }, (second) => listen(second));
const ranges = (words) => findTerms(words, terms);
const inside = (list) => new Set(list.flatMap(([a, b]) => Array.from({ length: b - a + 1 }, (_, i) => a + i)));
const version = () => open.versions[open.pick];
const apart = (v) => distance(v.words.map((w) => w.text), v.against.map((w) => w.text));
const unsure = (w) => !w.mended && w.sure !== undefined && w.sure < measured.doubt.below;

const spots = (v) => (v.human ? [] : places(v.words, ranges(v.words), measured.doubt.below, v.against));
/** A place stays checked for as long as its first word stands; one where something was left out has only its number. */
const mark = (v, p) => (p.to > p.from ? v.words[p.from] : `${p.from} ${p.label}`);
const left = (v) => spots(v).filter((p) => !v.seen.has(mark(v, p))).length;

function listen(from, to = null) {
  audio.currentTime = Math.max(0, from);
  until = to;
  audio.play();
}

function write() {
  const v = version(), { words, against, human } = v, list = spots(v), term = inside(ranges(words)), into = $("text"), top = into.scrollTop;
  const shared = against ? new Set(pairs(words.map((w) => w.text), against.map((w) => w.text)).map(([i]) => i)) : null;
  const seen = new Set(list.filter((p) => v.seen.has(mark(v, p))).flatMap((p) => Array.from({ length: p.to - p.from }, (_, i) => p.from + i)));
  const doubt = new Set(human ? [] : words.flatMap((w, i) => (unsure(w) && !seen.has(i) ? [i] : [])));
  const timed = steady(words, open.seconds ?? 0), may = open.pick === 0 && open.state !== "running" && open.state !== "waiting";
  into.replaceChildren(...cues(words).map((c) => {
    const say = make("p", { className: "say", lang: "vi" }), at = clock(timed[c.from].start);
    for (let i = c.from; i < c.to; i += 1) {
      const span = make("span", { className: "w", textContent: words[i].text });
      span.dataset.i = i;
      span.classList.toggle("term", term.has(i));
      span.classList.toggle("doubt", doubt.has(i));
      span.classList.toggle("off", !!shared && !shared.has(i));
      if (doubt.has(i)) span.title = "Máy không chắc chữ này, hãy nghe lại";
      say.append(span, " ");
    }
    const li = make("li", {}, make("button", { type: "button", className: "at", onclick: () => listen(timed[c.from].start) }, make("span", { className: "unseen", textContent: "Nghe từ " }), at), say);
    if (may) li.append(make("button", { type: "button", className: "pen", title: "Sửa dòng này", onclick: () => edit(c.from, c.to) }, shape("pen"), make("span", { className: "unseen", textContent: `Sửa dòng ${at}` })));
    li.dataset.from = c.from;
    return li;
  }));
  into.scrollTop = top;
  $("key-off").hidden = !shared;
  $("key-doubt").hidden = !!human;
  $("key").hidden = $("care").hidden = !words.length;
  for (const id of ["copy", "txt", "srt"]) $(id).disabled = !words.length;
  $("undo").disabled = !v.past?.length;
  if (open.versions.length > 1) $("differ").textContent = `So với nhãn: model này khác ${apart(open.versions[0])} chữ, model gốc khác ${apart(open.versions[1])} chữ`;
  strip.write(timed, { term, doubt });
  review(v, list, timed, may);
  row(open);
  follow();
}

/** The list on the right: every place a person should listen to, with what is known about it. */
function review(v, list, timed, may) {
  const box = $("list"), top = box.scrollTop;
  $("checked").textContent = list.length ? `Đã nghe lại ${list.length - left(v)} trên ${list.length}` : "";
  if (!list.length) {
    const why = v.human ? "Đây là lời chép của bộ dữ liệu, không phải của máy." : v.words.length ? "Không có thuật ngữ, con số hay chữ nào máy thấy không chắc. Lỗi vẫn có thể còn." : "Chưa có bản chép.";
    return box.replaceChildren(make("li", { className: "none", textContent: why }));
  }
  box.replaceChildren(...list.map((p) => {
    const gap = p.to === p.from, a = gap ? timed[p.from - 1]?.end ?? 0 : timed[p.from].start, b = gap ? timed[p.from]?.start ?? open.seconds : timed[p.to - 1].end;
    const text = v.words.slice(p.from, p.to).map((w) => w.text).join(" "), key = mark(v, p), done = v.seen.has(key);
    const why = [p.term && "thuật ngữ", p.number && "con số", p.doubt && "máy không chắc"].filter(Boolean).join(", ");
    const what = make("div", {}, make("b", { className: gap ? "left-out" : p.doubt ? "doubt" : p.term ? "term" : "", textContent: gap ? "máy bỏ sót" : text }));
    if (why) what.append(make("span", { className: "why", textContent: why }));
    // The labels that the model learned from often wrote inulin, a fibre, where the speaker said insulin.
    if (p.term && /\binulin\b/i.test(text)) what.append(make("span", { className: "why" }, make("i", { textContent: "Hay bị viết nhầm từ “insulin”" })));
    if (p.label !== undefined) what.append(make("span", { className: "why" }, "Nhãn ghi: ", make("i", { textContent: p.label || "không có chữ này" })));
    const ok = make("button", { type: "button", className: "ok", textContent: "Đã nghe", onclick: () => {
      v.seen[v.seen.has(key) ? "delete" : "add"](key);
      write();
      $("list").querySelector(`[data-key="${p.from}-${p.to}"] .ok`)?.focus();
    } });
    ok.setAttribute("aria-pressed", String(done));
    const li = make("li", { className: done ? "done" : "" }, make("button", { type: "button", className: "hear", onclick: () => listen(a - 0.35, b + 0.35) }, shape("play"), make("span", { className: "unseen", textContent: `Nghe “${gap ? p.label : text}” ở ` }), clock(a)), what);
    li.append(may ? make("button", { type: "button", className: "fix", textContent: "Sửa", onclick: () => edit(p.from, p.to, true) }) : "", ok);
    li.dataset.key = `${p.from}-${p.to}`;
    return li;
  }));
  box.scrollTop = top;
}

/** Correct a line by typing. `choose`: from..to is a place inside a line, to be selected in it. */
function edit(from, to, choose) {
  const v = version(), line = cues(v.words).find((c) => from >= c.from && from < c.to) ?? cues(v.words).at(-1);
  if ($("text").querySelector("textarea")) write();
  const li = $("text").querySelector(`[data-from="${line.from}"]`), text = v.words.slice(line.from, line.to).map((w) => w.text), box = make("textarea", { value: text.join(" "), rows: 2, lang: "vi" });
  box.setAttribute("aria-label", `Sửa dòng ${clock(line.start)}`);
  const close = () => {
    write();
    $("text").querySelector(`[data-from="${line.from}"] .pen`)?.focus({ preventScroll: true });
  };
  const keep = () => {
    if (box.value.trim().split(/\s+/).join(" ") !== text.join(" ")) {
      (v.past ??= []).push(v.words);
      v.words = mend(v.words, line.from, line.to, box.value);
    }
    close();
  };
  box.onkeydown = (e) => {
    if (e.key === "Enter" && !e.isComposing) e.preventDefault(), keep();
    if (e.key === "Escape") close();
  };
  li.querySelector(".say").replaceWith(make("div", {}, box, make("div", { className: "edit" }, make("button", { type: "button", textContent: "Lưu dòng", onclick: keep }), make("button", { type: "button", textContent: "Bỏ", onclick: close }))));
  li.querySelector(".pen")?.remove();
  li.scrollIntoView({ block: "nearest" });
  box.focus({ preventScroll: true });
  if (choose) {
    const before = text.slice(0, from - line.from).join(" ").length + (from > line.from ? 1 : 0);
    box.setSelectionRange(before, before + text.slice(from - line.from, to - line.from).join(" ").length);
  }
}
$("undo").onclick = () => {
  const v = version();
  v.words = v.past.pop();
  write();
};

function show() {
  $("sheet-title").textContent = open.title;
  $("sheet-from").textContent = open.from ?? "";
  const box = $("versions");
  box.hidden = $("differ").hidden = open.versions.length < 2;
  box.replaceChildren(...open.versions.map((v, i) => {
    const b = make("button", { type: "button", textContent: v.name, onclick: () => {
      open.pick = i;
      for (const [k, other] of [...box.children].entries()) other.setAttribute("aria-pressed", String(k === i));
      write();
    } });
    b.setAttribute("aria-pressed", String(i === open.pick));
    return b;
  }));
  $("text").scrollTop = $("list").scrollTop = 0;
  $("clock").textContent = "0:00";
  $("long").textContent = open.seconds ? clock(Math.round(open.seconds)) : "";
  $("seek").max = open.seconds ?? 1;
  $("seek").value = 0;
  for (const s of sounds) s.button.setAttribute("aria-pressed", String(s === open));
  if (open.loud) strip.hear(open.loud, open.seconds);
  write();
  tell();
}

/** Light the word that is being said, and keep its line in view. */
function follow() {
  const now = audio.currentTime, words = open?.versions[open.pick].words ?? [], i = words.findIndex((w) => w.start !== undefined && now >= w.start && now < w.end);
  const box = $("text"), lit = box.querySelector(".now"), want = i >= 0 && (now > 0 || !audio.paused) ? box.querySelector(`[data-i="${i}"]`) : null;
  if (lit === want) return;
  lit?.classList.remove("now");
  want?.classList.add("now");
  if (!want || audio.paused || box.scrollHeight <= box.clientHeight) return;
  const line = want.closest("li").getBoundingClientRect(), view = box.getBoundingClientRect();
  if (line.top < view.top || line.bottom > view.bottom) box.scrollTop += line.top - view.top - view.height / 3;
}

function tick() {
  if (!open?.loud || recorder) return;
  if (until !== null && audio.currentTime >= until) (until = null), audio.pause();
  $("seek").value = audio.currentTime;
  $("seek").setAttribute("aria-valuetext", clock(audio.currentTime));
  $("clock").textContent = clock(audio.currentTime);
  strip.move(audio.ended ? 0 : audio.currentTime, !audio.paused);
  follow();
  if (!audio.paused) requestAnimationFrame(tick);
}
audio.onplay = () => ($("play").classList.add("on"), $("play").setAttribute("aria-label", "Dừng"), tick());
audio.onpause = audio.onended = () => ($("play").classList.remove("on"), $("play").setAttribute("aria-label", "Phát"), tick());
audio.onseeked = tick;
$("play").onclick = () => {
  until = null;
  if (audio.paused) audio.play();
  else audio.pause();
};
$("seek").oninput = (e) => {
  until = null;
  audio.currentTime = +e.target.value;
};
$("speed").onchange = (e) => (audio.defaultPlaybackRate = audio.playbackRate = +e.target.value);
$("text").addEventListener("click", (e) => {
  const w = e.target.classList.contains("w") && version().words[e.target.dataset.i];
  if (w && w.start !== undefined) listen(w.start + 0.01);
});
addEventListener("keydown", (e) => {
  if (e.key !== " " || e.target.closest("button, a, input, label, select, textarea")) return;
  e.preventDefault();
  $("play").click();
});

// ---- the list of sounds: every one in small, with what is left to check

function add(sound, at) {
  const name = make("b", { textContent: sound.title, title: sound.title }), says = make("span", { className: "says" }), little = make("canvas");
  little.setAttribute("aria-hidden", "true");
  const button = make("button", { type: "button", onclick: () => (sound === open ? undefined : look(sound)) }, name, make("span", { className: "time", textContent: clock(Math.round(sound.seconds)) }), says, little);
  button.dataset.id = sound.id;
  button.setAttribute("aria-pressed", "false");
  Object.assign(sound, { button, says, little });
  const li = make("li", { className: sound.own ? "own" : "" }, button);
  sounds.splice(at, 0, sound);
  $("samples").insertBefore(li, $("samples").children[at] ?? null);
  row(sound);
}
function row(sound) {
  if (!sound.says) return;
  const { words } = sound.versions[0], n = left(sound.versions[0]), all = spots(sound.versions[0]).length;
  sound.says.textContent = { new: "Chưa chép", waiting: "Đợi tới lượt", running: "Đang chép" }[sound.state] ?? (n ? `${n} chỗ cần nghe lại` : all ? "Đã nghe lại hết" : words.length ? "Không có chỗ nào được đánh dấu" : "Không có lời nói");
  small(sound.little, words, inside(ranges(words)), sound.seconds);
}
let wide = 0;
new ResizeObserver(([{ contentRect }]) => {
  if (contentRect.width !== wide) (wide = contentRect.width), sounds.forEach(row);
}).observe($("samples"));

// ---- sound

async function decode(buffer) {
  const heard = await new OfflineAudioContext(1, 1, 16000).decodeAudioData(buffer), out = new Float32Array(heard.length);
  for (let c = 0; c < heard.numberOfChannels; c += 1) heard.getChannelData(c).forEach((v, i) => (out[i] += v / heard.numberOfChannels));
  return out;
}

let url;
function load(blob) {
  URL.revokeObjectURL(url);
  audio.src = url = URL.createObjectURL(blob);
}

let word = ""; // a message that belongs to no sound: a file that cannot be read, a microphone that is not allowed
function say(text) {
  word = text;
  tell();
}
/** What is going on with the sound that is shown. */
function tell() {
  const { state, note, doing, share } = open ?? {};
  $("need").hidden = state !== "new";
  if (state === "new") $("need-says").textContent = `Cần tải model ${size()} MB, một lần duy nhất. Sau đó trang chép được cả khi mất mạng.`;
  $("busy").hidden = state !== "running" && state !== "waiting";
  $("busy-says").textContent = state === "waiting" ? `Đợi chép xong “${running?.title}”. ${running?.doing}` : (doing ?? "");
  $("bar").hidden = state === "waiting";
  if (share === undefined) $("bar").removeAttribute("value");
  else $("bar").value = share;
  $("notice").textContent = word || note || "";
  $("notice").hidden = !$("notice").textContent;
}

/** Show a sound from the list. A sample is fetched the first time. */
async function look(sound) {
  const mine = ++turn;
  audio.pause();
  until = null;
  word = "";
  if (!sound.blob) {
    const file = await fetch(`samples/${sound.file}`).then((r) => r.arrayBuffer()), heard = await decode(file.slice(0));
    Object.assign(sound, { blob: new Blob([file], { type: "audio/mp4" }), loud: loudness(heard), seconds: heard.length / 16000 });
    if (mine !== turn) return;
  }
  open = sound;
  load(sound.blob);
  show();
}

let number = 0;
/** Files, or a recording: they go on top of the list in the order given, and the first one is shown. */
async function takeAll(list) {
  let first;
  for (const [blob, title] of list) {
    const sound = await take(blob, title, first ? sounds.indexOf(first) + number - first.number + 1 : 0);
    if (sound && !first) await look((first = sound));
  }
}
async function take(blob, title, at) {
  let heard;
  try {
    heard = await decode(await blob.arrayBuffer());
  } catch {
    return say(`Trình duyệt không đọc được tệp “${title}”. Hãy thử mp3, m4a, wav hoặc ogg.`);
  }
  const seconds = heard.length / 16000;
  if (seconds < 0.3) return say(`“${title}” quá ngắn, chưa nghe được gì.`);
  if (seconds > LONGEST) return say(`“${title}” dài ${clock(seconds)}. Trang nhận tối đa ${LONGEST / 60} phút, hãy cắt nhỏ rồi mở lại.`);
  const sound = { id: `own-${(number += 1)}`, number, title, seconds, loud: loudness(heard), blob, own: true, state: "new", pick: 0, versions: [{ name: "Model này", words: [], seen: new Set() }] };
  add(sound, at);
  await chosen;
  if (ready || running || (await stored())) start(sound);
  return sound;
}

// ---- the model: one sound after the other

const worker = new Worker("lib/worker.js", { type: "module" }), from = local(location), queue = [];
let choice, ready = false, running = null, choose;
const chosen = new Promise((r) => (choose = r));
const size = () => measured.megabytes[choice.dtype];
const stored = async () => {
  try {
    const keys = await (await caches.open("transformers-cache")).keys();
    return keys.some((k) => k.url.includes(from ?? MODEL.repo) && k.url.includes(choice.dtype));
  } catch {
    return false;
  }
};

async function about() {
  const where = choice.device === "webgpu" ? "card đồ hoạ" : "CPU, sẽ chậm hơn";
  $("model").textContent = ready ? `Model đã sẵn sàng, chạy trên ${where}.` : (await stored()) ? `Model đã có trong máy, chạy trên ${where}.` : `Đoạn mẫu đã chép sẵn. Âm thanh của bạn: lần đầu cần tải model ${size()} MB, chạy trên ${where}.`;
}
$("fetch").onclick = () => sounds.filter((s) => s.state === "new").forEach(start);

function start(sound) {
  sound.state = "waiting";
  sound.note = "";
  queue.push(sound);
  next();
}
async function next() {
  if (!running && queue.length) {
    const sound = (running = queue.shift());
    Object.assign(sound, { state: "running", began: 0, share: undefined, doing: ready ? "Đang nghe…" : "Đang mở model…" });
    const samples = await decode(await sound.blob.arrayBuffer());
    worker.postMessage({ type: "run", id: sound.id, choice, from, samples }, [samples.buffer]);
  }
  for (const s of [running, ...queue]) if (s) row(s);
  tell();
}

worker.onmessage = async ({ data }) => {
  if (data.type === "chosen") {
    choice = data.choice;
    choose();
    about();
    return cores();
  }
  const sound = running;
  if (!sound) return;
  if (data.type === "loading") {
    const megabytes = data.bytes / 1e6;
    sound.share = Math.min(1, megabytes / size());
    sound.doing = sound.share < 1 ? `Đang tải model: ${Math.round(megabytes)} / ${size()} MB` : "Đang mở model…";
    return tell();
  }
  if (data.type === "ready") {
    ready = true;
    Object.assign(sound, { began: performance.now(), share: undefined, doing: "Đang nghe…" });
    about();
    return tell();
  }
  if (data.id !== sound.id) return;
  if (data.type === "failed") {
    console.error(data.message);
    sound.state = "new";
    sound.note = /fetch|network|load/i.test(data.message) ? "Không tải được model. Hãy kiểm tra mạng rồi thử lại." : "Máy này không chạy được model: có thể thiếu bộ nhớ. Hãy đóng bớt thẻ rồi thử lại.";
  } else {
    sound.versions[0].words = data.words;
    if (data.type === "heard") {
      sound.began ||= performance.now();
      const rest = ((performance.now() - sound.began) / data.seconds) * (sound.seconds - data.seconds) / 1000;
      sound.share = data.seconds / sound.seconds;
      sound.doing = `Đã chép ${clock(data.seconds)} / ${clock(sound.seconds)}${rest > 5 ? `, còn khoảng ${rest < 90 ? `${Math.ceil(rest / 5) * 5} giây` : `${Math.ceil(rest / 60)} phút`}` : ""}`;
    } else {
      sound.state = "done";
      if (!data.words.length) sound.note = "Không nghe thấy lời nói nào trong đoạn này.";
    }
  }
  if (sound === open) {
    write();
    strip.toEnd();
  }
  row(sound);
  if (sound.state === "running") return tell();
  running = null;
  next();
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
  if (!sounds.some((s) => s.own || s.versions[0].past) && !recorder && audio.paused && !audio.currentTime) location.reload();
}

// ---- giving sound

$("file").onchange = async (e) => {
  const files = [...e.target.files];
  e.target.value = "";
  await takeAll(files.map((f) => [f, f.name]));
};
for (const type of ["dragover", "drop"]) addEventListener(type, async (e) => {
  e.preventDefault();
  if (type === "drop") await takeAll([...e.dataTransfer.files].map((f) => [f, f.name]));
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
  word = "";
  open = { title: "Đang ghi âm", from: "Bấm “Dừng và chép” khi nói xong.", versions: [{ name: "Model này", words: [], seen: new Set() }], pick: 0 };
  const parts = [], began = performance.now(), button = $("record"), at = new Date();
  const ears = new AudioContext(), ear = ears.createAnalyser(), wave = new Float32Array(1024);
  show();
  const put = strip.tape();
  ear.fftSize = 1024;
  ears.createMediaStreamSource(stream).connect(ear);
  let loud = 0.05;
  (function listening() {
    if (!recorder && parts.length) return;
    ear.getFloatTimeDomainData(wave);
    const v = Math.sqrt(wave.reduce((a, x) => a + x * x, 0) / wave.length);
    loud = Math.max(loud, v);
    put((v / loud) ** 0.8, (performance.now() - began) / 1000);
    if (ears.state !== "closed") requestAnimationFrame(listening);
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
    takeAll([[new Blob(parts, { type: mimeType }), `Ghi âm lúc ${at.getHours()}:${String(at.getMinutes()).padStart(2, "0")}`]]);
  };
  recorder.start();
  button.classList.add("on");
  $("record-says").textContent = "Dừng và chép";
  $("record-time").textContent = "0:00";
};

// ---- taking the text

const words = () => version().words, name = () => open.title.replace(/\.[^.]+$/, "").replace(/[\\/:*?"<>|]+/g, " ").trim() || "ban-chep";
function save(text, ending) {
  const a = make("a", { href: URL.createObjectURL(new Blob([text], { type: "text/plain;charset=utf-8" })), download: `${name()}.${ending}` });
  a.click();
  setTimeout(() => URL.revokeObjectURL(a.href), 1000);
}
$("copy").onclick = async (e) => {
  const button = e.currentTarget;
  try {
    await navigator.clipboard.writeText(toText(words()));
    button.textContent = "Đã sao chép";
  } catch {
    button.textContent = "Trình duyệt không cho";
  }
  setTimeout(() => (button.textContent = "Sao chép"), 1800);
};
$("txt").onclick = () => save(toText(words()), "txt");
$("srt").onclick = () => save(toSrt(words()), "srt");

// ---- measurements

for (const [id, text] of Object.entries({ "scores-intro": measured.intro, "scores-note": measured.note, "scores-failed": measured.failed, "how-small": measured.small, "how-unsure": measured.unsure, care: measured.care })) $(id).textContent = text;
$("scores").replaceChildren(...measured.charts.map(({ title, about, top, rows }) => make("div", {}, make("h3", { textContent: title }), make("p", { textContent: about }), ...rows.map(({ name, value, ours }) => {
  const bar = make("i");
  bar.style.setProperty("--share", value / top);
  return make("div", { className: ours ? "score ours" : "score" }, make("span", { textContent: name }), bar, make("b", { textContent: `${vn(value)}%` }));
}))));

// ---- samples

const timed = (list) => list.map(([text, start, end, sure]) => ({ text, start: start ?? undefined, end: end ?? undefined, sure: sure ?? undefined }));
await document.fonts.load('400 14px "Source Sans 3"', "aạ");
for (const s of samples) {
  const ours = timed(s.ours), human = borrow(s.human.split(" "), ours);
  add({ id: s.id, title: s.title, from: `${s.about}. ${s.from}`, file: s.file, seconds: s.seconds, pick: 0, versions: [
    { name: "Model này", words: ours, against: human, seen: new Set() },
    { name: "Model gốc", words: timed(s.base), against: human, seen: new Set() },
    { name: "Nhãn bộ dữ liệu", words: human, human: true, seen: new Set() },
  ] }, sounds.length);
}
part(location.hash);
await look(sounds.at(-samples.length));
document.documentElement.dataset.ready = "true";
