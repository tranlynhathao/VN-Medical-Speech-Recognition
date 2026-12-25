import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { join } from "node:path";
import { test } from "node:test";
import { borrow, differences, pairs, place, placeOf, secondOf, steady } from "../lib/score.js";

const samples = JSON.parse(readFileSync(join(import.meta.dirname, "../samples/samples.json"), "utf8"));

test("words without a time share the room between their neighbours", () => {
  const out = steady([{ text: "a", start: 1, end: 2 }, { text: "b" }, { text: "c" }, { text: "d", start: 4, end: 5 }, { text: "e" }], 7);
  assert.deepEqual(out.map((w) => [w.start, w.end]), [[1, 2], [2, 3], [3, 4], [4, 5], [5, 7]]);
  assert.deepEqual(steady([], 3), []);
});

test("a word is as wide as it was said, wider only when its letters need it", () => {
  const words = [{ start: 0, end: 1 }, { start: 1, end: 1.1 }, { start: 3, end: 4 }], { left, room, map } = place(words, [20, 50, 20], { rate: 100, gap: 10 });
  assert.deepEqual(left, [0, 100, 350]);
  assert.deepEqual(room, [90, 50, 90]);
  assert.equal(placeOf(map, 0.5, 100), 50);
  assert.equal(placeOf(map, 5, 100), 550);
});

test("a wide term hangs over the lower line instead of pushing it, but not over the next term", () => {
  const words = [{ start: 0, end: 0.5, up: true }, { start: 0.5, end: 1 }, { start: 1, end: 1.5, up: true }], { left } = place(words, [190, 20, 20], { rate: 100, gap: 10 });
  assert.deepEqual(left, [0, 50, 200]);
});

test("seconds and places are each other's inverse, and time never runs back", () => {
  for (const s of samples) {
    const words = steady(s.ours.map(([text, start, end], i) => ({ text, start: start ?? undefined, end: end ?? undefined, up: i % 5 === 0 })), s.seconds);
    const { map, left } = place(words, words.map((w) => w.text.length * 21), { rate: 330, gap: 13 });
    for (let i = 1; i < map.length; i += 1) assert.ok(map[i][0] >= map[i - 1][0] && map[i][1] >= map[i - 1][1]);
    for (let t = 0; t < s.seconds; t += 0.07) assert.ok(Math.abs(secondOf(map, placeOf(map, t, 330), 330) - t) < 1e-6);
    words.forEach((w, i) => assert.ok(left[i] >= placeOf(map, w.start, 330) - 1e-6 || left[i] === placeOf(map, w.start, 330)));
  }
});

test("only what differs is noted, also a word that is missing", () => {
  assert.deepEqual(pairs("Dùng Colistin, mỗi ngày".split(" "), "dùng cholestine mỗi ngày".split(" ")), [[0, 0], [2, 2], [3, 3]]);
  assert.deepEqual(differences("a x c".split(" "), "a b c d".split(" ")), [{ from: 1, to: 2, start: 1, end: 2 }, { from: 3, to: 3, start: 3, end: 4 }]);
  assert.deepEqual(differences(["a"], ["A."]), []);
});

test("the label of the data set takes its times from what was heard at the same place", () => {
  const heard = [{ text: "dùng", start: 0, end: 1 }, { text: "cô", start: 1, end: 2 }, { text: "lít", start: 2, end: 3 }, { text: "nhé", start: 4, end: 5 }];
  assert.deepEqual(borrow(["Dùng", "colistin", "nhé", "bạn"], heard), [{ text: "Dùng", start: 0, end: 1 }, { text: "colistin", start: 1, end: 3 }, { text: "nhé", start: 4, end: 5 }, { text: "bạn" }]);
});
