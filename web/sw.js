// Two jobs. (1) The page opens again without a network. (2) It is served "cross-origin isolated", which browsers ask for
// before a page may use more than one CPU core; a static host such as GitHub Pages cannot send these headers itself.
// Every page under one github.io address shares the same storage, so the name must be this page's own.
const PAGE = "medical-speech-page-", STORE = `${PAGE}1`, LIBRARY = "https://cdn.jsdelivr.net/";

self.addEventListener("install", () => self.skipWaiting());
self.addEventListener("activate", (e) => e.waitUntil(caches.keys().then((names) => Promise.all(names.filter((n) => n.startsWith(PAGE) && n !== STORE).map((n) => caches.delete(n)))).then(() => self.clients.claim())));

function isolated(response) {
  if (response.status === 0) return response;
  const headers = new Headers(response.headers);
  headers.set("Cross-Origin-Opener-Policy", "same-origin");
  headers.set("Cross-Origin-Embedder-Policy", "require-corp");
  return new Response(response.body, { status: response.status, statusText: response.statusText, headers });
}
async function fresh(request) {
  const store = await caches.open(STORE);
  try {
    const response = await fetch(request);
    if (response.status === 200) await store.put(request, response.clone());
    return response;
  } catch (error) {
    const kept = await store.match(request, { ignoreSearch: request.mode === "navigate" });
    if (kept) return kept;
    throw error;
  }
}
async function pinned(request) {
  const store = await caches.open(STORE), kept = await store.match(request);
  if (kept) return kept;
  const response = await fetch(request);
  if (response.status === 200) await store.put(request, response.clone());
  return response;
}

self.addEventListener("fetch", (e) => {
  const { request } = e, url = new URL(request.url);
  if (request.method !== "GET" || url.pathname.startsWith("/models/")) return;
  if (url.origin === self.location.origin) e.respondWith(fresh(request).then(isolated));
  else if (request.url.startsWith(LIBRARY) && request.mode === "cors") e.respondWith(pinned(request)); // versions are pinned in the address
});
