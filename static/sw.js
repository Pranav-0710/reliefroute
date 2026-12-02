// Lets the report and driver pages open without signal. Only the page shells and fonts are kept: a driver's route
// and unsent updates live in the page's own storage, answers with people's data are never cached, and no secret link
// is stored here (every driver link gets the same shell, kept under one name).
const CACHE = "reliefroute-pages-1";
const SHELLS = { report: "/report", driver: "/driver/app" };
const shellOf = path => path === "/report" ? SHELLS.report : path.startsWith("/driver/") ? SHELLS.driver : null;

self.addEventListener("install", e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(Object.values(SHELLS))).then(() => self.skipWaiting()));
});
self.addEventListener("activate", e => {
  e.waitUntil(caches.keys().then(keys => Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))).then(() => self.clients.claim()));
});

// the newest page when the network answers within 5 s, else the one kept on the phone
async function page(request, key) {
  const cache = await caches.open(CACHE);
  const fresh = fetch(request).then(r => { if (r.ok) cache.put(key, r.clone()); return r; });
  fresh.catch(() => {});
  const slow = new Promise(done => setTimeout(done, 5000));
  try {
    const r = await Promise.race([fresh, slow]);
    if (r && r.status < 500) return r;
  } catch {}
  return (await cache.match(key)) || fresh;
}

async function font(request) {
  const cache = await caches.open(CACHE), kept = await cache.match(request);
  const fresh = fetch(request).then(r => { if (r.ok || r.type === "opaque") cache.put(request, r.clone()); return r; });
  if (!kept) return fresh;
  fresh.catch(() => {});
  return kept;
}

self.addEventListener("fetch", e => {
  const url = new URL(e.request.url);
  if (e.request.method !== "GET") return;
  if (url.hostname === "fonts.googleapis.com" || url.hostname === "fonts.gstatic.com") { e.respondWith(font(e.request)); return; }
  const key = url.origin === location.origin && e.request.mode === "navigate" && shellOf(url.pathname);
  if (key) e.respondWith(page(e.request, key));
});
