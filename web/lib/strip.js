// The time line: the sound in the middle, medical terms on the track above it, all other words on the track below.
import { place, placeOf, secondOf } from "./score.js";

const still = matchMedia("(prefers-reduced-motion: reduce)");
const EVERY = 100; // loudness values per second
const LEAST = 64; // pixels per second: a sound that needs more than the screen scrolls
const SIDE = 14;
const PAD = 3; // on both sides of a word in its box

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

export function createStrip({ strip, roll, lines, wave, canvas, head }, onPick) {
  const g = canvas.getContext("2d"), widths = new Map(), css = getComputedStyle(strip), colour = (name) => css.getPropertyValue(name).trim();
  let words = [], spots = { left: [], room: [], map: [[0, 0]] }, sound = new Float32Array(0), seconds = 0, spans = [];
  let rate = LEAST, now = 0, going = false, tape = null, asked = 0, passed = 0;

  function widthOf(text, font) {
    const key = `${font}|${text}`;
    if (!widths.has(key)) (g.font = font), widths.set(key, g.measureText(text).width);
    return widths.get(key);
  }
  const reach = () => Math.max(placeOf(spots.map, seconds, rate), ...spots.left.slice(-3).map((x, i) => x + spots.room.slice(-3)[i]));

  /** ws: words with times; term, doubt: sets of word numbers. */
  function write(ws, { term = new Set(), doubt = new Set() } = {}) {
    words = ws.map((w, i) => ({ ...w, up: term.has(i), doubt: doubt.has(i) }));
    set();
  }

  function set() {
    const { fontWeight, fontSize, fontFamily } = getComputedStyle(lines), font = `${fontWeight} ${fontSize} ${fontFamily}`, room = roll.clientWidth - 2 * SIDE;
    if (room <= 0) return;
    const narrow = words.map((w) => Math.ceil(widthOf(w.text, font)) + 2 * PAD);
    const lay = (r) => ((rate = r), (spots = place(words, narrow, { rate, gap: 1 })), reach() <= room);
    // Words that need more room than their time push the end out: a lower rate then brings a short sound back onto the screen.
    let high = Math.max(LEAST, room / seconds), low = room / seconds < LEAST ? high : LEAST / 3;
    if (!lay(high) && low < high) {
      if (lay(low)) {
        while (high - low > 0.5) lay((low + high) / 2) ? (low = rate) : (high = rate);
        lay(low);
      } else lay(LEAST);
    }
    spans = words.map((w, i) => {
      const span = document.createElement("span");
      span.className = `word${w.up ? " up" : ""}${w.doubt ? " doubt" : ""}`;
      span.dataset.i = i;
      span.textContent = w.text;
      span.style.left = `${SIDE + spots.left[i]}px`;
      span.style.width = `${spots.room[i]}px`;
      return span;
    });
    lines.replaceChildren(...spans);
    lines.style.width = `${Math.max(reach() + 2 * SIDE, 1)}px`;
    move(now, going, true);
  }

  // ---- drawing: seconds, the sound, and the spoken lengths of what is marked

  function paint() {
    asked = 0;
    const w = strip.clientWidth, h = strip.clientHeight, scale = Math.min(2, devicePixelRatio || 1);
    if (canvas.width !== Math.round(w * scale) || canvas.height !== Math.round(h * scale)) (canvas.width = Math.round(w * scale)), (canvas.height = Math.round(h * scale));
    g.setTransform(scale, 0, 0, scale, 0, 0);
    g.clearRect(0, 0, w, h);
    const top = wave.offsetTop, high = wave.offsetHeight, from = tape ? tape.values.length / EVERY - (w * 0.7) / LEAST : secondOf(spots.map, roll.scrollLeft - SIDE, rate);
    const x = tape ? (s) => (s - from) * LEAST : (s) => placeOf(spots.map, s, rate) - roll.scrollLeft + SIDE;
    const s = tape ? (px) => from + px / LEAST : (px) => (px + roll.scrollLeft < SIDE ? -1 : secondOf(spots.map, px + roll.scrollLeft - SIDE, rate));
    const last = Math.min(s(w), tape ? Infinity : seconds), values = tape ? tape.values : sound;

    const step = [1, 2, 5, 10].find((n) => n * (tape ? LEAST : rate) >= 56) ?? 10;
    g.font = `12px ${css.fontFamily}`;
    g.textBaseline = "top";
    for (let t = Math.max(0, Math.floor(from / step) * step); t <= last; t += step) {
      g.fillStyle = colour("--line");
      g.fillRect(Math.round(x(t)), 0, 1, h);
      g.fillStyle = colour("--mute");
      if (x(t) + 32 < w) g.fillText(`${Math.floor(t / 60)}:${String(t % 60).padStart(2, "0")}`, x(t) + 4, 3);
    }
    if (!tape) for (const word of words) {
      if (!word.up && !word.doubt) continue;
      const a = x(word.start), b = Math.min(x(word.end), a + (word.end - word.start) * rate);
      if (b < 0 || a > w) continue;
      g.fillStyle = colour(word.doubt ? "--doubt-pale" : "--term-pale");
      g.fillRect(a, top, Math.max(3, b - a), high);
    }
    for (let px = 0; px < w; px += 3) {
      const a = s(px), b = s(px + 3);
      if (b < 0 || a > last) continue;
      let v = 0;
      for (let i = Math.max(0, Math.floor(a * EVERY)); i <= Math.min(values.length - 1, Math.floor(b * EVERY)); i += 1) v = Math.max(v, values[i]);
      const tall = Math.max(1, v * (high - 4));
      g.fillStyle = colour(!going || a <= now ? "--sound" : "--sound-later");
      g.fillRect(px, top + (high - tall) / 2, 2, tall);
    }
    if (tape) head.style.left = `${w * 0.7}px`;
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
  /** Show the time line at a second. While it plays, the reading line runs to a third of the width and then the words slide. */
  function move(second, playing, jump) {
    now = second;
    going = playing || (second > 0 && second < seconds - 0.05);
    // Only the words between the last place and this one change, so a recording of half an hour costs no more than a sentence.
    const until = going ? firstAfter(now) : spans.length;
    if (jump) passed = going ? 0 : spans.length, spans.forEach((span) => span.classList.toggle("later", going));
    for (; passed < until; passed += 1) spans[passed].classList.remove("later");
    for (; passed > until; passed -= 1) spans[passed - 1].classList.add("later");
    const at = SIDE + placeOf(spots.map, now, rate), seen = at - roll.scrollLeft;
    if (playing) {
      const goal = Math.max(0, at - roll.clientWidth * 0.34), gap = goal - roll.scrollLeft;
      roll.scrollLeft = still.matches || Math.abs(gap) < 3 || jump ? goal : roll.scrollLeft + gap * 0.18;
    } else if (going && (seen < 0 || seen > roll.clientWidth)) roll.scrollLeft = at - roll.clientWidth * 0.34;
    head.style.left = `${at - roll.scrollLeft}px`;
    draw();
  }

  roll.addEventListener("scroll", () => {
    if (tape) return;
    head.style.left = `${SIDE + placeOf(spots.map, now, rate) - roll.scrollLeft}px`;
    draw();
  }, { passive: true });
  roll.addEventListener("click", (e) => {
    if (tape) return;
    const i = e.target.dataset?.i, second = i ? words[i].start + 0.01 : secondOf(spots.map, e.clientX - roll.getBoundingClientRect().left + roll.scrollLeft - SIDE, rate);
    if (second >= 0 && second < seconds) onPick(second);
  });

  new ResizeObserver(() => (tape ? draw() : seconds && set())).observe(strip);

  return {
    /** A new sound: its loudness and length. The words come later. */
    hear(loud, long) {
      tape = null;
      sound = loud;
      seconds = long;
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
      const goal = SIDE + spots.left.at(-1) + spots.room.at(-1) - roll.clientWidth * 0.8;
      if (goal > roll.scrollLeft) roll.scrollLeft = goal;
    },
    /** While recording: loudness values as they come. */
    tape() {
      tape = { values: [] };
      going = false;
      words = [];
      spans = [];
      passed = 0;
      lines.replaceChildren();
      lines.style.width = "1px";
      draw();
      return (value, second) => {
        const want = Math.round(second * EVERY);
        while (tape && tape.values.length < want) tape.values.push(value);
        draw();
      };
    },
  };
}

/** The whole sound in small: terms on the upper line, all other words on the lower one. */
export function small(canvas, words, term, seconds) {
  const { width, height } = canvas.getBoundingClientRect(), scale = devicePixelRatio || 1, g = canvas.getContext("2d"), css = getComputedStyle(canvas);
  if (!width) return;
  canvas.width = Math.round(width * scale);
  canvas.height = Math.round(height * scale);
  g.scale(scale, scale);
  const thick = (height - 3) / 2;
  words.forEach((w, i) => {
    if (w.start === undefined) return;
    const x = (w.start / seconds) * width, wide = Math.max(1, ((w.end - w.start) / seconds) * width - 1), up = term.has(i);
    g.fillStyle = css.getPropertyValue(up ? "--term" : "--sound-later");
    g.fillRect(x, up ? 0 : thick + 3, wide, thick);
  });
}
