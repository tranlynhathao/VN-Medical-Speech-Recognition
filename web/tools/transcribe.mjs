// Transcribe a list of recordings with the browser version of the model, through the library that the page uses.
//
//   node web/tools/transcribe.mjs MODELS_FOLDER MODEL LIST.tsv AUDIO_FOLDER OUT.jsonl [q4|q4f16] [LIMIT]
//
// MODELS_FOLDER is "hub" to take MODEL from Hugging Face; MODEL may then end in @revision.
// LIST.tsv has two columns, id and seconds. AUDIO_FOLDER/<id>.f32 holds 16 kHz mono samples as 32-bit floats.
// A second start goes on after the recordings that OUT.jsonl already has; a last line cut off in the middle is done again.
import { appendFileSync, existsSync, readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
import { transcribe } from "../lib/asr.js";

const [models, model, list, audio, out, dtype = "q4", limit = "1e9"] = process.argv.slice(2);
const lib = createRequire(join(process.cwd(), "x.js")).resolve("@huggingface/transformers"); // installed in the folder it is started from
const library = await import(pathToFileURL(lib).href.replace("transformers.node.cjs", "transformers.node.mjs"));
const { env, pipeline } = library;
env.allowRemoteModels = models === "hub";
if (models !== "hub") env.localModelPath = resolve(models) + "/";

const whole = existsSync(out) ? readFileSync(out, "utf8").replace(/[^\n]*$/, "") : "";
if (existsSync(out)) writeFileSync(out, whole);
const done = new Set(whole.split("\n").filter(Boolean).map((l) => JSON.parse(l).id));
const todo = readFileSync(list, "utf8").trim().split("\n").map((l) => l.split("\t")).slice(0, Number(limit)).filter(([id]) => !done.has(id));
const [name, revision] = model.split("@");
const asr = await pipeline("automatic-speech-recognition", name, { dtype, device: "cpu", ...(revision && { revision }) });
const began = Date.now();
let seconds = 0;
for (const [id] of todo) {
  const raw = readFileSync(join(audio, `${id}.f32`)), samples = new Float32Array(raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.length));
  const { text, words } = await transcribe(asr, library, samples);
  seconds += samples.length / 16000;
  appendFileSync(out, JSON.stringify({ id, text, words: words.map((w) => [w.text, w.start ?? null, w.end ?? null, w.sure === undefined ? null : +w.sure.toFixed(4)]) }) + "\n");
}
const took = (Date.now() - began) / 1000;
console.log(JSON.stringify({ model, dtype, clips: todo.length, audio_s: Math.round(seconds), seconds: Math.round(took), times_real_time: +(seconds / took).toFixed(2) }));
