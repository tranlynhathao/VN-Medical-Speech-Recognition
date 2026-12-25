import assert from "node:assert/strict";
import { test } from "node:test";
import { mend, places } from "../lib/check.js";
import { distance } from "../lib/score.js";

const heard = (text, sure = {}) => text.split(" ").map((t, i) => ({ text: t, start: i, end: i + 1, sure: sure[i] ?? 0.9 }));
const short = (list) => list.map(({ from, to, ...why }) => [from, to, ...Object.keys(why).filter((k) => why[k] !== undefined && k !== "label"), ...("label" in why ? [why.label] : [])]);

test("terms and doubtful words are listed in order, and neighbours in doubt make one place", () => {
  const words = heard("a insulin b c d e", { 0: 0.2, 3: 0.1, 4: 0.3 });
  assert.deepEqual(short(places(words, [[1, 1]], 0.5)), [[0, 1, "doubt"], [1, 2, "term"], [3, 5, "doubt"]]);
  words[3].mended = true;
  assert.deepEqual(short(places(words, [[1, 1]], 0.5)), [[0, 1, "doubt"], [1, 2, "term"], [4, 5, "doubt"]]);
  assert.deepEqual(places(heard("a b"), [], 0.5), []);
  assert.deepEqual(short(places(heard("dùng 500 mg vitamin b12 nhé", { 1: 0.1, 2: 0.2 }), [[3, 4]], 0.5)), [[1, 2, "number", "doubt"], [2, 3, "doubt"], [3, 5, "term"]]);
});

test("against a text: another word, a word too many and a word left out", () => {
  const against = heard("dùng insulin mỗi ngày nhé");
  assert.deepEqual(short(places(heard("dùng inulin mỗi ngày nhé", { 1: 0.2 }), [], 0.5, against)), [[1, 2, "doubt", "insulin"]]);
  assert.deepEqual(short(places(heard("dùng insulin mỗi một ngày nhé"), [[1, 1]], 0.5, against)), [[1, 2, "term"], [3, 4, ""]]);
  assert.deepEqual(short(places(heard("dùng insulin mỗi nhé"), [], 0.5, against)), [[3, 3, "ngày"]]);
  assert.equal(distance(["Dùng", "inulin,", "nhé"], ["dùng", "insulin", "mỗi", "nhé."]), 2);
  assert.equal(distance([], ["a"]), 1);
});

test("a correction keeps the time and the marks of what stays, and gives times to what is new", () => {
  const words = heard("dùng inu lin mỗi ngày", { 4: 0.1 }), out = mend(words, 0, 5, "Dùng insulin  mỗi ngày");
  assert.deepEqual(out.map((w) => [w.text, w.start, w.end]), [["Dùng", 0, 1], ["insulin", 1, 3], ["mỗi", 3, 4], ["ngày", 4, 5]]);
  assert.equal(out[2], words[3]);
  assert.equal(out[3], words[4]);
  assert.ok(out[0].mended && out[1].mended && !out[3].mended);
  assert.deepEqual(mend(words, 1, 3, " ").map((w) => w.text), ["dùng", "mỗi", "ngày"]);
  assert.deepEqual(mend(words, 0, 1, "xin dùng").map((w) => [w.text, w.start]), [["xin", undefined], ["dùng", 0], ["inu", 1], ["lin", 2], ["mỗi", 3], ["ngày", 4]]);
  assert.equal(words.length, 5, "the old words are left as they were, for taking it back");
});
