// The model, away from the page's own thread.
import { transcribe } from "./asr.js";
import { LIBRARY, MODEL } from "./source.js";

let asr, lib;

/** The smallest version that this computer can run: on its GPU with 16-bit numbers, on its GPU without them, or on its CPU. */
export async function choose() {
  const adapter = await self.navigator.gpu?.requestAdapter().catch(() => null);
  if (!adapter) return { device: "wasm", dtype: "q4" };
  return { device: "webgpu", dtype: adapter.features.has("shader-f16") ? "q4f16" : "q4" };
}

async function load({ device, dtype }, from) {
  if (asr) return;
  lib = await import(LIBRARY);
  if (from) {
    const cut = from.lastIndexOf("/");
    lib.env.allowLocalModels = true;
    lib.env.allowRemoteModels = false;
    lib.env.localModelPath = from.slice(0, cut + 1); // a path, not an address: the library looks for files only at paths
    from = from.slice(cut + 1);
  }
  const got = new Map();
  const progress_callback = (e) => {
    if (e.status !== "progress") return;
    got.set(e.file, e.loaded);
    postMessage({ type: "loading", bytes: [...got.values()].reduce((a, b) => a + b, 0) });
  };
  asr = await lib.pipeline("automatic-speech-recognition", from ?? MODEL.repo, { revision: from ? undefined : MODEL.revision, device, dtype, progress_callback });
  postMessage({ type: "ready" });
}

onmessage = async ({ data }) => {
  try {
    if (data.type === "choose") postMessage({ type: "chosen", choice: await choose() });
    if (data.type === "load") await load(data.choice, data.from);
    if (data.type === "run") {
      await load(data.choice, data.from);
      const { words } = await transcribe(asr, lib, data.samples, "vi", (words, seconds) => postMessage({ type: "heard", id: data.id, words, seconds }));
      postMessage({ type: "done", id: data.id, words });
    }
  } catch (error) {
    postMessage({ type: "failed", id: data.id, message: String(error?.message ?? error) });
  }
};
