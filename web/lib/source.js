// Where the model comes from. The revision is pinned to one commit. Only the q4 files in it were scored.
export const MODEL = { repo: "nhathao-tran/VN-Medical-Speech-Recognition-ONNX", revision: "8ddfd9a71d9e3a78c27ad2108bad9390b4bb7d23" };
export const LIBRARY = "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.4.0-next.2/dist/transformers.min.js";

/** On this computer only: `?models=/models/name` takes the files from the local server instead (see tools/serve.mjs). */
export const local = (location) => (["localhost", "127.0.0.1"].includes(location.hostname) ? new URLSearchParams(location.search).get("models") : null);
