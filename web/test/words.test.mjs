import assert from "node:assert/strict";
import { test } from "node:test";
import { bare, findTerms, peaks, same, toSrt, toText } from "../lib/words.js";

const at = (text, start, step = 0.3) => text.split(" ").map((w, i) => ({ text: w, start: +(start + i * step).toFixed(2), end: +(start + (i + 1) * step).toFixed(2) }));

test("punctuation and case do not matter, letters with accents do", () => {
  assert.equal(bare("“Klebsiella,”"), "klebsiella");
  assert.equal(bare("beta-glucan."), "beta-glucan");
  assert.notEqual(bare("gan"), bare("gân"));
});

test("terms of more than one word are found as one", () => {
  const words = "Vi khuẩn E. coli, và Klebsiella pneumoniae.".split(" ").map((text) => ({ text }));
  assert.deepEqual(findTerms(words, ["e. coli", "coli", "klebsiella", "pneumoniae"]), [[2, 3], [5, 5], [6, 6]]);
  assert.deepEqual(findTerms([], ["x"]), []);
});

test("only the words that differ are marked", () => {
  assert.deepEqual(same("Dùng Colistin, mỗi ngày".split(" "), "dùng cholestine mỗi ngày".split(" ")), [true, false, true, true]);
  assert.deepEqual(same(["a"], []), [false]);
});

test("subtitles break after sentences, pauses and long lines, and lose no word", () => {
  const words = [...at("Xin chào.", 0), ...at("Hôm nay nói về insulin", 0.6), ...at("và gan", 4), { text: "nhé" }];
  const srt = toSrt(words);
  assert.match(srt, /^1\n00:00:00,000 --> 00:00:00,600\nXin chào\.\n\n2\n00:00:00,600 --> /);
  assert.equal(srt.split("\n").filter((l) => l && !/^\d+$|-->/.test(l)).join(" "), words.map((w) => w.text).join(" "));
  assert.equal((srt.match(/-->/g) ?? []).length, 3);
  assert.match(toSrt([{ text: "a", start: 3661.5, end: 3661.6 }]), /01:01:01,500 --> 01:01:01,800/);
  assert.equal(toSrt([]), "");
});

test("a long pause after a sentence starts a paragraph", () => {
  assert.equal(toText([...at("Một câu.", 0), ...at("Câu sau.", 3), ...at("Liền câu.", 3.6)]), "Một câu.\n\nCâu sau. Liền câu.");
});

test("the waveform is scaled to its loudest bar, silence stays flat", () => {
  assert.deepEqual([...peaks(new Float32Array([0, 0, 0.5, -0.5, 0.25, 0.25]), 3)], [0, 1, 0.5]);
  assert.deepEqual([...peaks(new Float32Array(8), 2)], [0, 0]);
});
