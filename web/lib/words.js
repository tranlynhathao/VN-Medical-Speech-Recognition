// What the page does with the words: find the medical terms, compare two versions, write files.

/** A word without its case and the punctuation around it. */
export const bare = (word) => word.toLowerCase().normalize("NFC").replace(/^[^\p{L}\p{N}]+|[^\p{L}\p{N}]+$/gu, "");

/** Places of the medical terms: [[first word, last word], ...]. terms: lower case, some of two or three words. */
export function findTerms(words, terms) {
  const known = new Set([...terms].map((t) => t.split(" ").map(bare).join(" "))), plain = words.map((w) => bare(w.text)), out = [];
  for (let i = 0; i < plain.length; i += 1)
    for (let n = 3; n > 0; n -= 1)
      if (i + n <= plain.length && known.has(plain.slice(i, i + n).join(" "))) {
        out.push([i, i + n - 1]);
        i += n - 1;
        break;
      }
  return out;
}

/** For every word of `a`: is it also in `b`, in the same order? (longest common subsequence, without case and punctuation) */
export function same(a, b) {
  const x = a.map(bare), y = b.map(bare), t = Array.from({ length: x.length + 1 }, () => new Uint16Array(y.length + 1));
  for (let i = x.length - 1; i >= 0; i -= 1)
    for (let j = y.length - 1; j >= 0; j -= 1) t[i][j] = x[i] === y[j] ? t[i + 1][j + 1] + 1 : Math.max(t[i + 1][j], t[i][j + 1]);
  const out = Array(x.length).fill(false);
  for (let i = 0, j = 0; i < x.length && j < y.length; )
    if (x[i] === y[j]) (out[i] = true), (i += 1), (j += 1);
    else if (t[i + 1][j] >= t[i][j + 1]) i += 1;
    else j += 1;
  return out;
}

const two = (n) => String(n).padStart(2, "0");
const stamp = (s) => {
  const ms = Math.round(s * 1000);
  return `${two(Math.floor(ms / 3600000))}:${two(Math.floor(ms / 60000) % 60)}:${two(Math.floor(ms / 1000) % 60)},${String(ms % 1000).padStart(3, "0")}`;
};

/** Subtitles: a new one after a sentence, a pause of 0.8 s, 80 letters or 6 seconds. Words without a time go with their neighbours. */
export function toSrt(words) {
  const cues = [];
  let cue = null, end = 0;
  for (const w of words) {
    const start = w.start ?? end;
    const full = cue && (/[.!?…]$/.test(cue.text) || start - end > 0.8 || cue.text.length + w.text.length > 80 || (w.end ?? start) - cue.start > 6);
    if (!cue || full) cues.push((cue = { start, end: start, text: "" }));
    cue.text += (cue.text && " ") + w.text;
    cue.end = Math.max(cue.end, w.end ?? start);
    end = cue.end;
  }
  return cues.map((c, i) => `${i + 1}\n${stamp(c.start)} --> ${stamp(Math.max(c.end, c.start + 0.3))}\n${c.text}\n`).join("\n");
}

/** Plain text, one paragraph for every pause longer than 1.5 s that follows a sentence. */
export function toText(words) {
  let out = "", end = 0;
  for (const w of words) {
    const gap = (w.start ?? end) - end;
    out += (out && (gap > 1.5 && /[.!?…]$/.test(out) ? "\n\n" : " ")) + w.text;
    end = w.end ?? end;
  }
  return out;
}

/** Heights 0..1 of a waveform with n bars. */
export function peaks(samples, n) {
  const out = new Float32Array(n), step = samples.length / n;
  let top = 0;
  for (let i = 0; i < n; i += 1) {
    let sum = 0;
    const from = Math.floor(i * step), to = Math.max(from + 1, Math.floor((i + 1) * step));
    for (let k = from; k < to; k += 1) sum += samples[k] * samples[k];
    out[i] = Math.sqrt(sum / (to - from));
    top = Math.max(top, out[i]);
  }
  return top ? out.map((v) => v / top) : out;
}
