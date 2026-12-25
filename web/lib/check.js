// The places in a transcript that a person should listen to again, and what happens when they correct one.
import { borrow, differences, pairs } from "./score.js";

/**
 * In order: { from, to, term, doubt, number, label }, words from..to-1: number, for a dose is lost with one digit. ranges: the medical terms; below: a word the machine is less sure
 * of than this is doubtful; against: the same speech as the data set wrote it, if there is such a text. `label` is then what
 * stands there, "" for nothing. A place with from = to is one where the machine left something out.
 */
export function places(words, ranges, below, against) {
  let out = ranges.map(([a, b]) => ({ from: a, to: b + 1, term: true }));
  words.forEach((w, i) => {
    if (/\d/.test(w.text) && !w.mended && !out.some((p) => p.from <= i && i < p.to)) out.push({ from: i, to: i + 1, number: true });
    if (w.mended || w.sure === undefined || w.sure >= below) return;
    const at = out.find((p) => (p.from <= i && i < p.to) || (p.to === i && p.doubt && !p.term && !p.number));
    if (at) (at.doubt = true), (at.to = Math.max(at.to, i + 1));
    else out.push({ from: i, to: i + 1, doubt: true });
  });
  const texts = against?.map((w) => w.text) ?? [];
  if (against) for (const d of differences(words.map((w) => w.text), texts)) {
    const label = texts.slice(d.start, d.end).join(" "), touch = d.to > d.from ? out.filter((p) => p.from < d.to && d.from < p.to) : [];
    const one = { from: d.from, to: d.to, label };
    for (const p of touch) {
      one.from = Math.min(one.from, p.from);
      one.to = Math.max(one.to, p.to);
      if (p.term) one.term = true;
      if (p.doubt) one.doubt = true;
      if (p.number) one.number = true;
      if (p.label !== undefined) one.label = `${p.label} … ${label}`;
    }
    out = out.filter((p) => !touch.includes(p));
    out.push(one);
  }
  return out.sort((a, b) => a.from - b.from || a.to - b.to);
}

/** The words with `text` in place of words from..to-1. A word that stays keeps its time and what is known about it. */
export function mend(words, from, to, text) {
  const old = words.slice(from, to), texts = text.split(/\s+/).filter(Boolean), fresh = borrow(texts, old);
  for (const w of fresh) {
    w.mended = true;
    if (!(w.start >= 0 && w.end >= 0)) delete w.start, delete w.end;
  }
  for (const [i, j] of pairs(old.map((w) => w.text), texts)) fresh[j] = texts[j] === old[i].text ? old[i] : { ...old[i], text: texts[j], mended: true };
  return [...words.slice(0, from), ...fresh, ...words.slice(to)];
}
