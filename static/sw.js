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

// ---- saved reports, sent with the page closed where the browser offers Background Sync (Chrome and Edge on Android).
// The page keeps each report in IndexedDB before sending it and asks for a sync when it could not; this sends them
// oldest first with the same id (a repeat counts once) and keeps each answer in "sent", which the page shows when it opens.
const DB = "reliefroute", DB_VERSION = 2;
const openDb = () => new Promise((ok, bad) => {
  const r = indexedDB.open(DB, DB_VERSION);
  r.onupgradeneeded = () => ["reports", "sent"].forEach(s => r.result.objectStoreNames.contains(s) || r.result.createObjectStore(s, { keyPath: "id" }));
  r.onsuccess = () => { r.result.onversionchange = () => r.result.close(); ok(r.result); };
  r.onerror = () => bad(r.error);
});
const inDb = (db, stores, mode, run) => new Promise((ok, bad) => {
  const tx = db.transaction(stores, mode), out = run(tx);
  tx.oncomplete = () => ok(out && out.result); tx.onerror = tx.onabort = () => bad(tx.error);
});
const oneAtATime = f => navigator.locks ? navigator.locks.request("reliefroute-reports", f) : f();

function reportForm(rec) {
  const fd = new FormData();
  fd.append("text", rec.text); fd.append("source", "phone"); fd.append("rid", rec.id);
  fd.append("age_min", Math.round((Date.now() - rec.at) / 60000));
  if (rec.coords) { fd.append("lat", rec.coords.lat); fd.append("lng", rec.coords.lng); }
  if (rec.photo) fd.append("image", rec.photo, "photo.jpg");
  if (rec.audio) fd.append("audio", rec.audio, rec.audio.type === "audio/wav" ? "voice.wav" : "voice.webm");
  return fd;
}

async function sendReports() {
  const db = await openDb();
  try {
    const list = await inDb(db, "reports", "readonly", tx => tx.objectStore("reports").getAll());
    for (const rec of list.filter(r => !r.refused).sort((x, y) => x.at - y.at)) {
      const r = await fetch("/api/reports", { method: "POST", body: reportForm(rec) });  // no signal: throws, the browser tries again later
      if (r.status === 429 || r.status >= 500) throw new Error(`the server could not take it (${r.status})`);
      if (!r.ok) {  // refused (too large, empty): the page says why and gives the text back when it opens
        await inDb(db, "reports", "readwrite", tx => tx.objectStore("reports").put({ ...rec, refused: true }));
        continue;
      }
      const b = await r.json();
      const body = { incidents: b.incidents, merged: b.merged, track_url: b.track_url, intake: { hazards: b.intake.hazards } };
      await inDb(db, ["reports", "sent"], "readwrite", tx => {
        tx.objectStore("sent").put({ id: rec.id, at: Date.now(), body });
        tx.objectStore("reports").delete(rec.id);
      });
      if (b.wake) fetch("/api/agent/nudge", { method: "POST" }).catch(() => {});
    }
  } finally { db.close(); }
}

self.addEventListener("sync", e => { if (e.tag === "reports") e.waitUntil(oneAtATime(sendReports)); });
