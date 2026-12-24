// Speech to words with times and with how sure the model was of each word. Used by the page and by web/tools.

import { bare } from "./words.js";

/** Words of a decoded text. */
export const split = (text) => text.trim().split(/\s+/).filter(Boolean);

/**
 * How sure the model was of every word: the lowest probability among the tokens that wrote it.
 * steps: [[token id, probability], ...] of one stretch of audio, decode: ids -> text.
 */
export function sureness(steps, decode) {
  const out = [];
  let before = "";
  steps.forEach(([, p], k) => {
    const text = decode(steps.slice(0, k + 1).map(([id]) => id));
    if (text.trim() !== before.trim()) {
      const word = split(text).length - 1;
      out[word] = Math.min(out[word] ?? 1, p);
    }
    before = text;
  });
  return Array.from(out, (p) => p ?? 1);
}

/** Give the timed words their places among all words: the aligner leaves out the ones that it cannot place. */
export function timed(words, chunks) {
  const out = words.map((text) => ({ text }));
  let at = 0;
  for (const { text, timestamp } of chunks) {
    let k = at;
    while (k < out.length && out[k].text !== text) k += 1;
    if (k === out.length) continue;
    [out[k].start, out[k].end] = timestamp;
    at = k + 1;
  }
  return out;
}

/**
 * A model of this kind now and then writes the same phrase again and again until it runs out of room.
 * A group of 3 to 20 words that stands there three times or more in a row is kept once, and so is the piece of it at the end.
 */
export function unloop(words) {
  const plain = words.map((w) => bare(w.text)), out = [];
  for (let i = 0; i < words.length; ) {
    let size = 0, end = i;
    for (let n = 3; n <= 20 && !size; n += 1) {
      let k = i + n;
      while (k < plain.length && plain[k] === plain[k - n]) k += 1;
      if (k - i >= 3 * n) [size, end] = [n, k];
    }
    if (size) out.push(...words.slice(i, i + size)), (i = end);
    else out.push(words[i]), (i += 1);
  }
  return out;
}

/** One stretch of at most 35 seconds. */
async function stretch(asr, lib, samples, language) {
  const runs = [];
  class Watch extends lib.LogitsProcessor {
    _call(ids, logits) {
      const row = logits.data, longest = ids[0].length;
      if (!runs.length || longest <= runs.at(-1).seen) runs.push({ steps: [], seen: 0 });
      let best = 0, sum = 0;
      for (let i = 1; i < row.length; i += 1) if (row[i] > row[best]) best = i;
      for (let i = 0; i < row.length; i += 1) sum += Math.exp(row[i] - row[best]);
      runs.at(-1).steps.push([best, 1 / sum]);
      runs.at(-1).seen = longest;
      return logits;
    }
  }
  const list = new lib.LogitsProcessorList();
  list.push(new Watch());
  const { text, chunks } = await asr(samples, { language, return_timestamps: "word", logits_processor: list });
  const decode = (ids) => asr.tokenizer.decode(ids, { skip_special_tokens: true });
  const sure = runs.flatMap(({ steps }) => sureness(steps, decode)), words = split(text);
  return unloop(timed(words, chunks).map((w, i) => ({ ...w, sure: sure.length === words.length ? sure[i] : undefined })));
}

/**
 * asr: the loaded pipeline, lib: the library it came from, samples: 16 kHz mono.
 * A long recording is cut at quiet moments, and `heard(words, seconds done)` is called after every stretch.
 * Returns { text, words: [{ text, start, end, sure }] }.
 */
export async function transcribe(asr, lib, samples, language = "vi", heard = () => {}) {
  const words = [];
  let at = 0;
  for (const part of asr.processor.feature_extractor.split_audio(samples)) {
    if (part.length >= 1600) {
      const from = at / 16000, move = (t) => (t === undefined ? t : Math.round((from + t) * 100) / 100);
      words.push(...(await stretch(asr, lib, part, language)).map((w) => (w.start === undefined ? w : { ...w, start: move(w.start), end: move(w.end) })));
    }
    at += part.length;
    heard(words, at / 16000);
  }
  return { text: words.map((w) => w.text).join(" "), words };
}
