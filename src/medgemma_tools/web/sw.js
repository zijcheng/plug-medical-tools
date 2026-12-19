/* Keeps every file of one version of the app on the device, and answers from that copy: after the first visit the app
   needs no network. A new export has another version, so another copy of this file: the browser then fetches all of it
   anew and drops the old copy once nothing shows it any more. */
const VERSION = '__VERSION__';
const MINE = 'mgt:' + self.registration.scope + ':';              // other apps of the same host keep their own copies
const CACHE = MINE + VERSION;

self.addEventListener('install', event => {
  event.waitUntil((async () => {
    const config = await (await fetch('config.json', {cache: 'no-store'})).json();
    if (config.version !== VERSION) throw new Error('the files on the server are of another version');        // half an old app and half a new one is no app
    const cache = await caches.open(CACHE);
    await Promise.all(config.files.map(async file => {
      const answer = await fetch(file, {cache: 'no-store'});
      if (!answer.ok) throw new Error(file + ': ' + answer.status);
      await cache.put(file, answer);
    }));
    await self.skipWaiting();
  })());
});

self.addEventListener('activate', event => {
  event.waitUntil((async () => {
    for (const name of await caches.keys()) {
      if (name.startsWith(MINE) && name !== CACHE) await caches.delete(name);
    }
    await self.clients.claim();
  })());
});

self.addEventListener('fetch', event => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.origin !== location.origin) return;
  event.respondWith((async () => {
    const held = await (await caches.open(CACHE)).match(event.request, {ignoreSearch: true});
    return held || fetch(event.request);
  })());
});
