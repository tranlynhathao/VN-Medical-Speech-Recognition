// The page's own cut of endless repeats, on transcripts from elsewhere.   node web/tools/unloop.mjs IN.jsonl OUT.jsonl
import { readFileSync, writeFileSync } from "node:fs";
import { unloop } from "../lib/asr.js";

const [from, to] = process.argv.slice(2);
const rows = readFileSync(from, "utf8").trim().split("\n").map((l) => JSON.parse(l));
const cut = (text) => unloop(text.split(/\s+/).filter(Boolean).map((text) => ({ text }))).map((w) => w.text).join(" ");
writeFileSync(to, rows.map(({ id, text }) => JSON.stringify({ id, text: cut(text) })).join("\n") + "\n");
