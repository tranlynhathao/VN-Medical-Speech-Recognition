import assert from "node:assert/strict";
import { test } from "node:test";
import { split, sureness, timed, transcribe, unloop } from "../lib/asr.js";

const pieces = { 1: "Dùng ", 2: "col", 3: "istin", 4: "", 5: " ngay.", 6: "Xin", 7: " chào" };
const decode = (ids) => ids.map((id) => pieces[id]).join("");

test("a word is as sure as its least sure token, and tokens that write nothing count for nothing", () => {
  assert.deepEqual(sureness([[1, 0.9], [2, 0.8], [3, 0.3], [4, 0.01], [5, 0.95]], decode), [0.9, 0.3, 0.95]);
  assert.deepEqual(sureness([], decode), []);
});

test("words that the aligner left out stay, without a time", () => {
  assert.deepEqual(timed(["a", "b", "a", "c"], [{ text: "b", timestamp: [1, 2] }, { text: "a", timestamp: [2, 3] }]), [
    { text: "a" }, { text: "b", start: 1, end: 2 }, { text: "a", start: 2, end: 3 }, { text: "c" }]);
  assert.deepEqual(timed(["a"], [{ text: "x", timestamp: [0, 1] }]), [{ text: "a" }]);
});

/** A pipeline that writes the given stretches token by token, as the library does. A stretch is two seconds of samples here. */
const lib = { LogitsProcessor: class {}, LogitsProcessorList: class { list = []; push(x) { this.list.push(x); } } };
const fake = (stretches) => {
  let turn = 0;
  return Object.assign(async (samples, { logits_processor, language, return_timestamps }) => {
    assert.equal(language, "vi");
    assert.equal(return_timestamps, "word");
    const ids = stretches[turn++], sofar = [9n, 9n, 9n];
    for (const id of ids) {
      const data = new Float32Array(10).fill(-20);
      data[id] = 0;
      data[9] = id === 3 ? 0 : -20; // the token 3 is a coin toss against another one
      logits_processor.list[0]._call([sofar], { data });
      sofar.push(BigInt(id));
    }
    const text = decode(ids).trim();
    return { text, chunks: split(text).map((t, i) => ({ text: t, timestamp: [i, i + 1] })) };
  }, {
    tokenizer: { decode },
    processor: { feature_extractor: { split_audio: (x) => Array.from({ length: Math.ceil(x.length / 32000) }, (_, i) => x.subarray(i * 32000, (i + 1) * 32000)) } },
  });
};

test("a long recording is heard stretch by stretch, with times from its start", async () => {
  const heard = [];
  const { text, words } = await transcribe(fake([[1, 2, 7], [6, 7]]), lib, new Float32Array(64000), "vi", (w, s) => heard.push([w.length, s]));
  assert.equal(text, "Dùng col chào Xin chào");
  assert.deepEqual(words.map((w) => w.start), [0, 1, 2, 2, 3]);
  assert.ok(words.every((w) => w.sure > 0.99 && w.end === w.start + 1));
  assert.deepEqual(heard, [[3, 2], [5, 4]]);
});

test("a coin toss between two tokens shows as a word that is half sure", async () => {
  const { words } = await transcribe(fake([[1, 3]]), lib, new Float32Array(32000));
  assert.ok(words[0].sure > 0.99 && Math.abs(words[1].sure - 0.5) < 0.01);
});

test("a phrase that is written again and again is kept once, ordinary repeats stay", () => {
  const cut = (text) => unloop(text.split(" ").map((text) => ({ text }))).map((w) => w.text).join(" ");
  assert.equal(cut("Đó là một trong những chất này, một trong những chất này, một trong những chất này, một trong những"), "Đó là một trong những chất này,");
  assert.equal(cut("không không không đau, rất rất rất rất đau"), "không không không đau, rất rất rất rất đau");
  assert.equal(cut("uống thuốc này, uống thuốc này, rồi nghỉ"), "uống thuốc này, uống thuốc này, rồi nghỉ");
  assert.equal(cut(""), "");
});
