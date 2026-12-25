// What the page does with the words: find the medical terms, write files.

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

const two = (n) => String(n).padStart(2, "0");
const stamp = (s) => {
  const ms = Math.round(s * 1000);
  return `${two(Math.floor(ms / 3600000))}:${two(Math.floor(ms / 60000) % 60)}:${two(Math.floor(ms / 1000) % 60)},${String(ms % 1000).padStart(3, "0")}`;
};

/** Lines of the transcript, which are also its subtitles: a new one after a sentence, a pause of 0.8 s, 80 letters or 6 seconds.
 *  { start, end, text, from, to }: words from..to-1. Words without a time go with their neighbours. */
export function cues(words) {
  const cues = [];
  let cue = null, end = 0;
  for (const [i, w] of words.entries()) {
    const start = w.start ?? end;
    const full = cue && (/[.!?…]$/.test(cue.text) || start - end > 0.8 || cue.text.length + w.text.length > 80 || (w.end ?? start) - cue.start > 6);
    if (!cue || full) cues.push((cue = { start, end: start, text: "", from: i }));
    cue.text += (cue.text && " ") + w.text;
    cue.end = Math.max(cue.end, w.end ?? start);
    cue.to = i + 1;
    end = cue.end;
  }
  return cues;
}

export function toSrt(words) {
  return cues(words).map((c, i) => `${i + 1}\n${stamp(c.start)} --> ${stamp(Math.max(c.end, c.start + 0.3))}\n${c.text}\n`).join("\n");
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
