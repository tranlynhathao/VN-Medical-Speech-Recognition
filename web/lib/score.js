// Where every word lies on the two-line strip. Time runs to the right, and a word is as wide as it was said.
import { bare } from "./words.js";

/** Every word with a start and an end. A run of words without times shares the room between its neighbours. */
export function steady(words, seconds) {
  const out = words.map((w) => ({ ...w }));
  let last = 0;
  for (let i = 0; i < out.length; i += 1) {
    if (out[i].start === undefined) {
      let j = i;
      while (j < out.length && out[j].start === undefined) j += 1;
      const until = Math.max(last, j < out.length ? out[j].start : seconds), step = (until - last) / (j - i);
      for (let k = i; k < j; k += 1) (out[k].start = last + step * (k - i)), (out[k].end = last + step * (k - i + 1));
      i = j - 1;
    } else {
      out[i].start = Math.max(last, out[i].start);
      out[i].end = Math.max(out[i].start, out[i].end ?? out[i].start);
    }
    last = out[i].end;
  }
  return out;
}

/**
 * words: [{ start, end, up }], up = on the upper line. narrow: the least width of every word in pixels.
 * Returns { left, room, map }. map is [[second, x], ...]: straight at `rate` pixels per second, stretched only where the
 * letters of a word need more room than its time gives. The upper line is mostly empty, so a word there may hang over.
 */
export function place(words, narrow, { rate, gap }) {
  const map = [[0, 0]], left = [], room = [], end = { true: 0, false: 0 };
  words.forEach((w, i) => {
    const [t, x] = map.at(-1), up = !!w.up, from = Math.max(x + (w.start - t) * rate, end[up]), said = (w.end - w.start) * rate, wide = Math.max(said, narrow[i] + gap);
    left.push(from);
    room.push(wide - gap);
    end[up] = from + wide;
    map.push([w.start, from], [w.end, from + (up ? said : wide)]);
  });
  return { left, room, map };
}

const along = (map, value, from, to, rate) => {
  let low = 0, high = map.length - 1;
  while (low < high) {
    const middle = (low + high + 1) >> 1;
    if (map[middle][from] <= value) low = middle;
    else high = middle - 1;
  }
  const a = map[low], b = map[low + 1];
  return b && b[from] > a[from] ? a[to] + ((value - a[from]) / (b[from] - a[from])) * (b[to] - a[to]) : a[to] + (b ? 0 : (value - a[from]) * rate);
};
/** The place of a second, and the second of a place. */
export const placeOf = (map, second, rate) => along(map, second, 0, 1, rate);
export const secondOf = (map, x, rate) => along(map, x, 1, 0, 1 / rate);

/** [[i, j], ...]: the words that `a` and `b` share, in the same order, without case and punctuation. */
export function pairs(a, b) {
  const x = a.map(bare), y = b.map(bare), t = Array.from({ length: x.length + 1 }, () => new Uint16Array(y.length + 1)), out = [];
  for (let i = x.length - 1; i >= 0; i -= 1)
    for (let j = y.length - 1; j >= 0; j -= 1) t[i][j] = x[i] === y[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
  for (let i = 0, j = 0; i < x.length && j < y.length; )
    if (x[i] === y[j]) out.push([i++, j++]);
    else if (t[i + 1][j] >= t[i][j + 1]) i += 1;
    else j += 1;
  return out;
}

/** The fewest words to change, add or leave out to make `a` into `b`. */
export function distance(a, b) {
  const x = a.map(bare), y = b.map(bare);
  let row = Array.from({ length: y.length + 1 }, (_, j) => j);
  for (const [i, word] of x.entries()) {
    const next = [i + 1];
    for (let j = 1; j <= y.length; j += 1) next[j] = Math.min(row[j] + 1, next[j - 1] + 1, row[j - 1] + (word === y[j - 1] ? 0 : 1));
    row = next;
  }
  return row.at(-1);
}

/** Stretches where the two differ: { from, to, start, end }: words from..to-1 of `a` stand where `b` has start..end-1. */
export function differences(a, b) {
  const out = [];
  let i = 0, j = 0;
  for (const [p, q] of [...pairs(a, b), [a.length, b.length]]) {
    if (p > i || q > j) out.push({ from: i, to: p, start: j, end: q });
    i = p + 1;
    j = q + 1;
  }
  return out;
}

/** Times for a text written by a person, taken from the words the model heard at the same places. */
export function borrow(texts, heard) {
  const names = heard.map((w) => w.text), out = texts.map((text) => ({ text }));
  for (const [i, j] of pairs(names, texts)) (out[j].start = heard[i].start), (out[j].end = heard[i].end);
  for (const d of differences(names, texts)) {
    if (d.to === d.from) continue;
    const start = heard[d.from].start, step = (heard[d.to - 1].end - start) / (d.end - d.start);
    for (let j = d.start; j < d.end; j += 1) (out[j].start = start + step * (j - d.start)), (out[j].end = start + step * (j - d.start + 1));
  }
  return out;
}
