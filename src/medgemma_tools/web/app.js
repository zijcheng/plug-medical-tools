/* The app: one image in, the result card out, all of it on this device. core.js holds the arithmetic. */
(async function () {
  'use strict';
  const $ = id => document.getElementById(id), core = self.MGT;
  const MOST = 16777216;                                       // pixels a canvas takes on a phone
  let config, sessions = null, cases = 0, refused = false;

  function say(text, wrong) {
    $('status').textContent = text;
    $('status').className = wrong ? 'wrong' : '';
  }

  const pause = () => new Promise(done => setTimeout(done));   // lets the page draw between two passes

  // ------------------------------------------------------------------ the image
  async function decode(blob) {
    try {
      return await createImageBitmap(blob, {imageOrientation: 'from-image', premultiplyAlpha: 'none', colorSpaceConversion: 'none'});
    } catch (first) {
      const address = URL.createObjectURL(blob);
      try {
        const image = new Image();
        image.src = address;
        await image.decode();
        return image;
      } catch (second) {
        throw new Error('This is no image the device can open. PNG and JPEG are safe choices.');
      } finally {
        URL.revokeObjectURL(address);
      }
    }
  }

  /* the bytes of the image on white, and a small copy for the card */
  async function pixelsOf(blob) {
    const image = await decode(blob);
    let width = image.naturalWidth || image.width, height = image.naturalHeight || image.height, reduced = false;
    if (width * height > MOST) {                               // more than a canvas holds: the browser makes it smaller first
      const by = Math.sqrt(MOST / (width * height));
      width = Math.floor(width * by);
      height = Math.floor(height * by);
      reduced = true;
    }
    const canvas = document.createElement('canvas');
    canvas.width = width;
    canvas.height = height;
    const context = canvas.getContext('2d', {willReadFrequently: true});
    context.fillStyle = '#ffffff';
    context.fillRect(0, 0, width, height);
    context.drawImage(image, 0, 0, width, height);
    const rgba = context.getImageData(0, 0, width, height).data;
    const small = document.createElement('canvas'), by = Math.min(1, 112 / Math.max(width, height));
    small.width = Math.max(1, Math.round(width * by));
    small.height = Math.max(1, Math.round(height * by));
    small.getContext('2d').drawImage(canvas, 0, 0, small.width, small.height);
    return {rgba: rgba, width: width, height: height, reduced: reduced, thumb: small.toDataURL('image/png')};
  }

  // ------------------------------------------------------------------ the network
  async function load() {
    ort.env.wasm.wasmPaths = new URL('ort/', location.href).href;
    if (!self.crossOriginIsolated) ort.env.wasm.numThreads = 1;
    const made = [];
    for (const model of config.models) {                       // a large network comes in parts: joined here, and checked as a whole
      const bytes = new Uint8Array(model.bytes);
      let at = 0;
      for (const part of model.parts) {
        const piece = new Uint8Array(await (await fetch(part)).arrayBuffer());
        if (at + piece.length <= bytes.length) bytes.set(piece, at);
        at += piece.length;
      }
      const digest = Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)), b => b.toString(16).padStart(2, '0')).join('');
      if (at !== model.bytes || digest !== model.sha256) throw new Error(model.file + ' is not the file of this version of the app. Load the app again with a network.');
      made.push(await ort.InferenceSession.create(bytes, {executionProviders: ['wasm']}));
    }
    return made;
  }

  /* [passes][labels] for a prepared image: every network, config.samples passes each, a new draw at every pass */
  async function passes(x, tell) {
    const input = new ort.Tensor('float32', x, [1, config.input.colour === 'grey' ? 1 : 3, config.input.size[0], config.input.size[1]]);
    const out = [], all = sessions.length * config.samples;
    for (const session of sessions) {
      for (let i = 0; i < config.samples; i++) {
        if (tell) {
          tell(out.length + 1, all);
          await pause();
        }
        out.push(Array.from((await session.run({x: input})).p.data));
      }
    }
    return out;
  }

  // ------------------------------------------------------------------ the checks
  /* the whole chain on the export's made-up images. Run once per version on a device (and again when asked). */
  async function checkChain() {
    for (const one of config.vectors.chain) {
      const image = await pixelsOf(await (await fetch('data:image/png;base64,' + one.png)).blob());
      const x = core.prepare(image.rgba, image.width, image.height, config.input);
      let samples = [];
      while (samples.length < 8) samples = samples.concat(await passes(x));        // enough passes to tell a frozen network from chance
      const wrong = core.checkPrepared(x, one) || core.checkPasses(samples, one);
      if (wrong) return wrong;
    }
    return '';
  }

  async function kept() {                                      // whether every file of this version is held on the device
    const name = 'mgt:' + new URL('./', location.href).href + ':' + config.version;
    if (!('caches' in self) || !navigator.serviceWorker || !navigator.serviceWorker.controller || !await caches.has(name)) return false;
    return (await (await caches.open(name)).keys()).length >= config.files.length;
  }

  async function foot() {
    const megabytes = Math.ceil(config.models.reduce((sum, model) => sum + model.bytes, 16e6) / 1e6);
    const where = await kept() ? 'Kept on this device: works without a network.'
      : refused ? 'This device did not keep the app (it may lack the room for ' + megabytes + ' MB): it needs the network to open.'
        : 'Not kept on this device yet: it needs the network to open.';
    $('foot').textContent = where + ' The image stays on this device. Version ' + config.version + '.';
  }

  // ------------------------------------------------------------------ one case
  async function readImage(file) {
    $('pick').disabled = true;
    try {
      say('Opening the image');
      await pause();
      const image = await pixelsOf(file);
      const x = core.prepare(image.rgba, image.width, image.height, config.input);
      const samples = await passes(x, (i, n) => say(n > 1 ? 'Pass ' + i + ' of ' + n : 'Reading the image'));
      cases += 1;
      const result = core.read(config, samples, new Date().toLocaleTimeString([], {hour: '2-digit', minute: '2-digit'}) + ' #' + cases);
      $('result').innerHTML = core.card(result, config.card, '<img class="mgt-thumb" alt="The image of the case" src="' + image.thumb + '">');
      say(image.reduced ? 'The image was larger than this device can hold and was made smaller before it was read.' : '');
      $('pick-label').textContent = 'Read another image';
    } catch (problem) {
      $('result').innerHTML = '';
      say(problem.message || String(problem), true);
    } finally {
      $('pick').disabled = false;
      $('file').value = '';
    }
  }

  // ------------------------------------------------------------------ the start
  try {
    config = await (await fetch('config.json')).json();
    document.title = config.title;
    $('title').textContent = config.title;
    $('about').textContent = config.tool.description;
    if ('serviceWorker' in navigator) {
      navigator.serviceWorker.register('sw.js').then(registration => {
        const keeper = registration.installing;                // fetches every file; it ends as redundant if one cannot be kept
        if (keeper) keeper.addEventListener('statechange', () => { refused = keeper.state === 'redundant' || refused; foot(); });
        return navigator.serviceWorker.ready;
      }).then(foot, foot);
      navigator.serviceWorker.addEventListener('controllerchange', foot);
    }
    await foot();
    say('Getting ready');
    let wrong = core.checkRule(config);
    if (!wrong) {
      sessions = await load();
      const asked = new URLSearchParams(location.search).has('check');
      if (asked || localStorage.getItem('mgt-checked') !== config.version) {
        say('Checking this device against the export');
        await pause();
        wrong = await checkChain();
        if (!wrong) localStorage.setItem('mgt-checked', config.version);
      }
    }
    if (wrong) throw new Error('This device does not compute what the export computed: ' + wrong + '. It reads nothing.');
    $('file').addEventListener('change', () => $('file').files.length && readImage($('file').files[0]));
    $('pick').addEventListener('click', () => $('file').click());
    $('pick').disabled = false;
    say('');
    foot();
  } catch (problem) {
    say(problem.message || String(problem), true);
  }
  self.MGT.ready = true;                                       // for whoever drives the page in a test
})();
