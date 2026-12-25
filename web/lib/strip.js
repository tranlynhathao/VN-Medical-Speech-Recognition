// The strip: Vietnamese words on the lower line, medical terms on the upper one, and the sound as the border between them.
import { place, placeOf, secondOf } from "./score.js";

const still = matchMedia("(prefers-reduced-motion: reduce)");
const EVERY = 100; // loudness values per second
const NARROW = 62; // percent; the letters go down to 50, but there they run together

/** Loudness 0..1, EVERY values a second. */
export function loudness(samples, rate = 16000) {
  const step = rate / EVERY, out = new Float32Array(Math.ceil(samples.length / step));
  let top = 0;
  for (let i = 0; i < out.length; i += 1) {
    let sum = 0;
    const from = Math.floor(i * step), to = Math.min(samples.length, Math.floor((i + 1) * step));
    for (let k = from; k < to; k += 1) sum += samples[k] * samples[k];
    out[i] = Math.sqrt(sum / Math.max(1, to - from));
    top = Math.max(top, out[i]);
  }
  return top ? out.map((v) => (v / top) ** 0.8) : out;
}

export function createStrip({ strip, roll, lines, canvas, head }, onPick) {
  const g = canvas.getContext("2d"), widths = new Map();
  let words = [], marks = [], spots = { left: [], room: [], map: [[0, 0]] }, sound = new Float32Array(0), seconds = 0, spans = [];
  let size = 0, rate = 1, side = 0, now = 0, going = false, tape = null, asked = 0, passed = 0, measured = 0;

  const ruler = document.createElement("div");
  ruler.style.cssText = "position:absolute;visibility:hidden;white-space:nowrap;font-weight:800;left:0;top:0;text-rendering:geometricPrecision";
  strip.append(ruler);

  /** Widths of a text at 62%, 100% and 150% stretch, at the size in use: some systems round the letters, so widths do not scale. */
  function measure(texts) {
    if (measured !== size) widths.clear(), (measured = size);
    const unknown = [...new Set(texts)].filter((t) => !widths.has(t));
    if (!unknown.length) return;
    ruler.style.fontSize = `${size}px`;
    ruler.replaceChildren(...unknown.flatMap((t) => [NARROW, 100, 150].map((s) => {
      const span = document.createElement("span");
      span.style.cssText = `position:absolute;font-stretch:${s}%`;
      span.textContent = t;
      return span;
    })));
    const found = [...ruler.children].map((s) => s.getBoundingClientRect().width);
    unknown.forEach((t, i) => widths.set(t, found.slice(i * 3, i * 3 + 3)));
    ruler.replaceChildren();
  }
  /** The stretch that makes a text as wide as its room, and what is left over when even the widest letters are too narrow. */
  function fit(text, room) {
    const [a, b, c] = widths.get(text);
    const stretch = room <= b ? NARROW + ((100 - NARROW) * (room - a)) / (b - a) : 100 + (50 * (room - b)) / (c - b);
    return { stretch: Math.max(NARROW, Math.min(150, stretch)), held: Math.max(0, room - c) };
  }

  /** ws: words with times; term, doubt: sets of word numbers; notes: [{ at, text }] under word `at`; fresh: from which word on they land. */
  function write(ws, { term = new Set(), doubt = new Set(), notes = [], fresh = Infinity, first = false } = {}) {
    words = ws.map((w, i) => ({ ...w, up: term.has(i), doubt: doubt.has(i) }));
    marks = notes;
    set(fresh, first);
  }

  function set(fresh = Infinity, first = false) {
    const probe = document.createElement("span");
    probe.className = "word";
    lines.append(probe);
    size = parseFloat(getComputedStyle(probe).fontSize);
    probe.remove();
    rate = size * 4.1;
    side = Math.max(16, Math.min(44, innerWidth * 0.026));
    measure(words.map((w) => w.text));
    const gap = size * 0.17;
    spots = place(words, words.map((w) => widths.get(w.text)[0]), { rate, gap });
    if (fresh === 0 && !going) rest();
    const seen = roll.scrollLeft + roll.clientWidth;
    let landed = 0;
    spans = words.map((w, i) => {
      const span = document.createElement("span"), { stretch, held } = fit(w.text, spots.room[i]);
      span.className = `word${w.up ? " up" : ""}${w.doubt ? " doubt" : ""}`;
      span.dataset.i = i;
      span.textContent = w.text;
      span.style.left = `${side + spots.left[i]}px`;
      span.style.fontStretch = `${stretch}%`;
      if (held > size * 0.12) span.style.setProperty("--held", `${held - size * 0.07}px`);
      if (i >= fresh && spots.left[i] < seen && spots.left[i] + spots.room[i] > roll.scrollLeft && !still.matches) {
        span.classList.add("lands");
        span.style.setProperty("--wait", `${(first ? 0.25 : 0) + landed * (first ? 0.055 : 0.03)}s`);
        landed += 1;
      }
      return span;
    });
    let free = 0;
    const under = marks.flatMap(({ at, text }) => {
      const note = document.createElement("span"), x = Math.max(free, side + spots.left[at]);
      note.className = "note";
      note.textContent = text;
      note.style.left = `${x}px`;
      free = x + size * 0.27 * 0.56 * (text.length + 3);
      return [note];
    });
    lines.replaceChildren(...spans, ...under);
    strip.classList.toggle("first", first);
    const end = Math.max(placeOf(spots.map, seconds, rate), ...spots.left.slice(-3).map((x, i) => x + spots.room.slice(-3)[i]));
    lines.style.width = `${Math.max(end + 2 * side, 1)}px`;
    move(now, going, true);
  }

  /** Before anything is played, the first term stands in view with what is said around it. */
  function rest() {
    const i = words.findIndex((w) => w.up), end = spots.left.at(-1) ?? 0, k = spots.left.findIndex((x) => x >= spots.left[i] - roll.clientWidth * 0.5);
    lines.style.width = `${end + roll.clientWidth}px`;
    roll.scrollLeft = i < 0 ? 0 : spots.left[k];
  }

  // ---- drawing: grid, sound, spoken lengths of the terms

  function paint() {
    asked = 0;
    const w = strip.clientWidth, h = strip.clientHeight, scale = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) (canvas.width = Math.round(w * scale)), (canvas.height = Math.round(h * scale));
    g.setTransform(scale, 0, 0, scale, 0, 0);
    g.clearRect(0, 0, w, h);
    const edge = size * 1.5, deep = size * 0.86, from = tape ? tape.values.length / EVERY - (w * 0.6) / rate : secondOf(spots.map, roll.scrollLeft - side, rate);
    const x = tape ? (s) => (s - from) * rate : (s) => placeOf(spots.map, s, rate) - roll.scrollLeft + side;
    const s = tape ? (px) => from + px / rate : (px) => (px + roll.scrollLeft < side ? -1 : secondOf(spots.map, px + roll.scrollLeft - side, rate));
    const last = Math.min(s(w), tape ? Infinity : seconds);

    g.fillStyle = "#ef5f4c";
    g.font = `650 ${Math.max(13, size * 0.19)}px Anybody, sans-serif`;
    for (let t = Math.max(0, Math.floor(from * 5)); t / 5 <= last; t += 1) g.fillRect(x(t / 5) - 0.5, edge, t % 5 ? 1 : 3, h - edge);
    for (let y = edge + size * 0.5; y < h; y += size * 0.5) g.fillRect(0, y, w, 1);

    const values = tape ? tape.values : sound;
    const shape = (a, b, colour) => {
      if (b <= a) return;
      g.fillStyle = colour;
      g.beginPath();
      g.moveTo(a, edge - 1);
      for (let px = a; px <= b; px += 2) {
        const at = s(px) * EVERY, i = Math.floor(at), v = (values[i] ?? 0) + ((values[i + 1] ?? 0) - (values[i] ?? 0)) * (at - i);
        g.lineTo(px, edge + 2 + (at < 0 ? 0 : v * deep));
      }
      g.lineTo(b, edge - 1);
      g.fill();
    };
    const middle = going ? Math.max(0, Math.min(w, x(now))) : w;
    shape(0, middle, "#3a0716");
    shape(middle, w, "#b5423d");

    g.fillStyle = "#ffe3da";
    if (!tape) for (const [i, word] of words.entries()) {
      if (!word.up) continue;
      const a = x(word.start), b = x(word.end);
      if (b > 0 && a < w && (!going || word.start <= now)) g.fillRect(a, edge - size * 0.07, Math.max(3, Math.min(b, a + (word.end - word.start) * rate) - a - 2), size * 0.07);
    }
    if (tape) head.style.left = `${w * 0.6}px`;
  }
  const draw = () => (asked ||= requestAnimationFrame(paint));

  /** The number of words that have begun by a second. */
  function firstAfter(second) {
    let low = 0, high = words.length;
    while (low < high) {
      const middle = (low + high) >> 1;
      if (words[middle].start <= second) low = middle + 1;
      else high = middle;
    }
    return low;
  }
  /** Show the strip at a second. While it plays, the reading line runs to a third of the width and then the strip slides. */
  function move(second, playing, jump) {
    const was = now;
    now = second;
    going = playing || (second > 0 && second < seconds - 0.05);
    strip.classList.toggle("going", going);
    // Only the words between the last place and this one change, so a recording of half an hour costs no more than a sentence.
    const until = going ? firstAfter(now) : spans.length, steady = playing && now >= was && now - was < 0.5;
    if (jump) passed = going ? 0 : spans.length, spans.forEach((span) => span.classList.toggle("later", going));
    for (; passed < until; passed += 1) {
      const span = spans[passed];
      span.classList.remove("later");
      if (!steady || still.matches) continue;
      span.classList.remove("lands");
      void span.offsetWidth;
      span.style.setProperty("--wait", "0s");
      span.classList.add("lands");
    }
    for (; passed > until; passed -= 1) spans[passed - 1].classList.add("later");
    if (going) strip.classList.remove("first");
    const at = side + placeOf(spots.map, now, rate);
    if (playing) {
      const goal = Math.max(0, at - roll.clientWidth * 0.34), gapTo = goal - roll.scrollLeft;
      roll.scrollLeft = still.matches || Math.abs(gapTo) < 3 || jump ? goal : roll.scrollLeft + gapTo * 0.18;
    }
    head.style.left = `${at - roll.scrollLeft}px`;
    draw();
  }

  roll.addEventListener("scroll", () => {
    head.style.left = `${side + placeOf(spots.map, now, rate) - roll.scrollLeft}px`;
    draw();
  }, { passive: true });

  // A mouse can drag the strip like paper. Fingers already can.
  let held = null;
  roll.addEventListener("pointerdown", (e) => {
    if (e.pointerType === "mouse" && e.button === 0) held = { x: e.clientX, from: roll.scrollLeft, far: 0 };
  });
  addEventListener("pointermove", (e) => {
    if (!held) return;
    held.far = Math.max(held.far, Math.abs(e.clientX - held.x));
    if (held.far > 4) roll.classList.add("held"), (roll.scrollLeft = held.from - (e.clientX - held.x));
  });
  addEventListener("pointerup", () => {
    roll.classList.remove("held");
    setTimeout(() => (held = null));
  });
  roll.addEventListener("click", (e) => {
    if (tape || held?.far > 4) return;
    const i = e.target.dataset?.i, second = i ? words[i].start + 0.01 : secondOf(spots.map, e.clientX - roll.getBoundingClientRect().left + roll.scrollLeft - side, rate);
    if (second >= 0 && second < seconds) onPick(second);
  });

  new ResizeObserver(() => seconds && !tape && set()).observe(strip);

  return {
    /** A new sound: its loudness and length. The words come later. */
    hear(samples) {
      tape = null;
      strip.classList.remove("taping");
      sound = loudness(samples);
      seconds = samples.length / 16000;
      now = 0;
      going = false;
      roll.scrollLeft = 0;
      write([]);
    },
    write,
    move,
    /** The end of what has been written, for sound that is still being transcribed. */
    toEnd() {
      if (!words.length || going) return;
      const goal = side + spots.left.at(-1) + spots.room.at(-1) - roll.clientWidth * 0.8;
      if (goal > roll.scrollLeft) roll.scrollTo({ left: goal, behavior: still.matches ? "auto" : "smooth" });
    },
    /** While recording: loudness values as they come. */
    tape() {
      tape = { values: [] };
      going = false;
      words = [];
      spans = [];
      passed = 0;
      lines.replaceChildren();
      strip.classList.remove("going");
      strip.classList.add("taping");
      draw();
      return (value, second) => {
        const want = Math.round(second * EVERY);
        while (tape && tape.values.length < want) tape.values.push(value);
        draw();
      };
    },
  };
}

/** The whole sound in small: words as blocks on the two lines. */
export function small(canvas, words, term, seconds) {
  const { width, height } = canvas.getBoundingClientRect(), scale = devicePixelRatio || 1, g = canvas.getContext("2d");
  if (!width) return;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  g.scale(scale, scale);
  words.forEach((w, i) => {
    if (w.start === undefined) return;
    const x = (w.start / seconds) * width, wide = Math.max(1.5, ((w.end - w.start) / seconds) * width - 1.5), up = term.has(i);
    g.fillStyle = up ? "#ffe3da" : "#2b0610";
    g.fillRect(x, up ? height * 0.16 : height * 0.64, wide, height * 0.2);
  });
}
