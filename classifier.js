/* Local ResNet18 inference. No file is sent off this device. */
(() => {
  'use strict';
  const side = 224, maxPixels = 16_000_000;
  const classes = ['Crazing', 'Inclusion', 'Patches', 'Pitted surface', 'Rolled-in scale', 'Scratches'];
  const mean = [.485, .456, .406], std = [.229, .224, .225];
  const privacy = 'Runs offline in your browser. Your image stays on this device.';
  const $ = id => document.getElementById(id);
  const input = $('steel-input'), choose = $('steel-choose'), drop = $('steel-drop-zone');
  const status = $('steel-status'), empty = $('steel-empty'), result = $('steel-result');
  const visuals = $('steel-visuals'), heatFigure = $('steel-heat-figure');
  let engine, busy = false;

  function showStatus(text, error = false) {
    status.textContent = text;
    status.classList.toggle('is-error', error);
  }

  function addScript(name) {
    return new Promise((resolve, reject) => {
      const script = document.createElement('script');
      script.src = `runtime/${name}.js`;
      script.onload = resolve;
      script.onerror = () => { script.remove(); reject(new Error('Missing runtime file')); };
      document.head.append(script);
    });
  }

  async function unpack(name) {
    const parts = window.SteelAssets[name].map(part => Uint8Array.from(atob(part), c => c.charCodeAt(0)));
    const stream = new Blob(parts).stream().pipeThrough(new DecompressionStream('gzip'));
    return new Response(stream).arrayBuffer();
  }

  async function openEngine() {
    window.SteelAssets = {};
    try {
      await Promise.all(['ort.wasm.min', 'model', 'wasm', 'loader'].map(addScript));
      const [model, wasm, loader] = await Promise.all(['model', 'wasm', 'loader'].map(unpack));
      const url = URL.createObjectURL(new Blob([loader], {type: 'text/javascript'}));
      try {
        // A single WASM thread works for both file:// and ordinary static hosting.
        window.ort.env.wasm.numThreads = 1;
        window.ort.env.wasm.wasmBinary = wasm;
        window.ort.env.wasm.wasmPaths = {mjs: url};
        return await window.ort.InferenceSession.create(model, {executionProviders: ['wasm']});
      } finally { URL.revokeObjectURL(url); }
    } finally { delete window.SteelAssets; }
  }

  function decode(file) {
    return new Promise((resolve, reject) => {
      const url = URL.createObjectURL(file), image = new Image();
      function finish(ok) {
        URL.revokeObjectURL(url);
        if (ok) resolve(image);
        else reject(new Error('This picture could not be opened. Try a JPG, PNG, WebP, or BMP.'));
      }
      image.onload = () => finish(true);
      image.onerror = () => finish(false);
      image.src = url;
    });
  }

  // Same separable bilinear filter and fixed-point rounding as Pillow, including
  // its wider support when reducing an image. Round to 8 bits after each pass.
  function weights(size) {
    const scale = size / side, support = Math.max(scale, 1), precision = 1 << 22;
    return Array.from({length: side}, (_, i) => {
      const center = (i + .5) * scale;
      const start = Math.max(0, Math.trunc(center - support + .5));
      const end = Math.min(size, Math.trunc(center + support + .5));
      const raw = Array.from({length: end - start}, (_, k) => Math.max(0, 1 - Math.abs((start + k - center + .5) / support)));
      const sum = raw.reduce((a, b) => a + b, 0);
      return [start, Int32Array.from(raw, v => Math.round(v * precision / sum))];
    });
  }

  function preprocess(image) {
    const w = image.naturalWidth, h = image.naturalHeight;
    if (w * h > maxPixels || Math.max(w,h) > 8192) throw new Error('This picture is too large. Crop around one defect and try again.');
    const source = document.createElement('canvas'); source.width = w; source.height = h;
    const ctx = source.getContext('2d');
    // Composite transparent images on white; use an opaque image for byte parity with the training script.
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h); ctx.drawImage(image, 0, 0);
    const rgba = ctx.getImageData(0, 0, w, h).data;
    const gray = new Uint8Array(w * h);
    for (let p = 0, j = 0; p < gray.length; p++, j += 4) gray[p] = (rgba[j]*19595 + rgba[j+1]*38470 + rgba[j+2]*7471 + 32768) >> 16;
    source.width = source.height = 0;
    const wx = weights(w), wy = weights(h), rows = new Uint8Array(side * h), pix = new Uint8Array(side * side);
    for (let y = 0; y < h; y++) for (let x = 0; x < side; x++) {
      const [start, coeff] = wx[x]; let v = 1 << 21;
      for (let k = 0; k < coeff.length; k++) v += gray[y*w + start + k] * coeff[k];
      rows[y*side+x] = v >> 22;
    }
    for (let y = 0; y < side; y++) {
      const [start, coeff] = wy[y];
      for (let x = 0; x < side; x++) {
        let v = 1 << 21;
        for (let k = 0; k < coeff.length; k++) v += rows[(start+k)*side+x] * coeff[k];
        pix[y*side+x] = v >> 22;
      }
    }
    const data = new Float32Array(3 * pix.length);
    for (let ch = 0; ch < 3; ch++) for (let i = 0; i < pix.length; i++) {
      data[ch*pix.length+i] = Math.fround(Math.fround(Math.fround(pix[i]/255) - Math.fround(mean[ch])) / Math.fround(std[ch]));
    }
    return {pix, data};
  }

  function toImage(canvas, pix, colors) {
    const ctx = canvas.getContext('2d');
    const frame = ctx.createImageData(side, side);
    for (let i = 0; i < pix.length; i++) {
      const rgb = colors ? colors(pix[i], i) : [pix[i], pix[i], pix[i]];
      const o = i * 4;
      frame.data[o] = rgb[0]; frame.data[o+1] = rgb[1]; frame.data[o+2] = rgb[2]; frame.data[o+3] = 255;
    }
    ctx.putImageData(frame, 0, 0);
  }

  // Same align_corners=false interpolation as the Python Grad-CAM script.
  function heatOverlay(map, pix) {
    const lo = Math.min(...map), hi = Math.max(...map);
    const clamp = x => Math.max(0, Math.min(x, 1));
    toImage($('steel-heat'), pix, (gray, i) => {
      const x = Math.max(0, Math.min(6, (i % side + .5) / 32 - .5));
      const y = Math.max(0, Math.min(6, (Math.floor(i / side) + .5) / 32 - .5));
      const x0 = Math.floor(x), x1 = Math.min(x0+1,6), y0 = Math.floor(y), y1 = Math.min(y0+1,6);
      const upper = map[y0*7+x0] + (map[y0*7+x1] - map[y0*7+x0]) * (x-x0);
      const lower = map[y1*7+x0] + (map[y1*7+x1] - map[y1*7+x0]) * (x-x0);
      const v = (upper + (lower - upper)*(y-y0) - lo) / (hi-lo + 49e-8);
      if (hi - lo < 1e-8) return [gray, gray, gray];
      return [3,2,1].map(c => .55*gray + .45*255*clamp(1.5-Math.abs(4*v-c)));
    });
  }

  function probabilities(logits) {
    const peak = Math.max(...logits), exps = Array.from(logits, v => Math.exp(v-peak));
    const sum = exps.reduce((a,b) => a+b,0);
    return exps.map((v, i) => ({label: classes[i], score: v/sum, i})).sort((a,b) => b.score-a.score);
  }

  function pct(p) {
    if (p >= .99995) return '>99.99%';
    if (p < .00005) return '<0.01%';
    return (p * 100).toFixed(2) + '%';
  }

  function renderScores(ranked) {
    $('steel-label').textContent = ranked[0].label;
    $('steel-confidence').textContent = `${pct(ranked[0].score)} model confidence`;
    const items = ranked.map(({label, score}) => {
      const row = document.createElement('li'); row.className = 'demo-score';
      const name = document.createElement('span'); name.textContent = label;
      const number = document.createElement('span'); number.textContent = pct(score);
      const track = document.createElement('span'); track.className = 'demo-score-track'; track.setAttribute('aria-hidden','true');
      const fill = document.createElement('span'); fill.className = 'demo-score-fill'; fill.style.width = `${score*100}%`;
      track.append(fill); row.append(name,number,track);
      return row;
    });
    $('steel-scores').replaceChildren(...items);
    result.hidden = false; empty.hidden = true;
  }

  // Animate the old pair out before swapping the DOM; keep it visible while
  // classifying the new image, so the layout never collapses between results.
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  reduced.addEventListener('change', event => {
    if (event.matches) [visuals, result].forEach(el => el.getAnimations().forEach(animation => animation.cancel()));
  });
  const paint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  function transitionResult(entering) {
    if (reduced.matches || typeof result.animate !== 'function') return [];
    const full = {opacity: 1, transform: 'translateY(0)'};
    const faded = {opacity: 0, transform: `translateY(${entering ? 5 : -4}px)`};
    return [visuals, result].map(el => el.animate(entering ? [faded, full] : [full, faded], {
      duration: entering ? 260 : 155,
      easing: entering ? 'ease-out' : 'ease-in',
      fill: 'both'
    }));
  }

  async function classify(file) {
    if (!file || busy) return;
    busy = true; choose.disabled = true;
    const replacing = !result.hidden;
    if (!replacing) empty.querySelector('h3').textContent = 'Checking image';
    showStatus('Reading image…');
    try {
      if (!/\.(jpe?g|png|webp|bmp)$/i.test(file.name)) throw new Error('Use a JPG, PNG, WebP, or BMP image.');
      if (file.size > 64 * 1024 * 1024) throw new Error('This file is too large. Crop around one defect and try again.');
      const image = await decode(file);
      const {pix, data} = preprocess(image);
      if (!engine) {
        showStatus('Opening the local model. The first run may take a moment.'); await paint();
        try { engine = await openEngine(); }
        catch (error) { console.error(error); throw new Error('The local model could not open. Extract the entire ZIP first, then try a current version of Chrome or Edge.'); }
      }
      showStatus(replacing ? 'Classifying the new image…' : 'Classifying image…'); await paint();
      let output;
      try { output = await engine.run({image: new window.ort.Tensor('float32', data, [1, 3, side, side])}); }
      catch (error) { console.error(error); throw new Error('The model could not finish. Try the image again or reload this page.'); }
      const ranked = probabilities(output.logits.data);
      const start = ranked[0].i * 49;
      const outgoing = replacing ? transitionResult(false) : [];
      await Promise.allSettled(outgoing.map(animation => animation.finished));
      outgoing.forEach(animation => animation.cancel());
      toImage($('steel-preview'), pix);
      heatOverlay(output.maps.data.slice(start, start+49), pix);
      visuals.hidden = heatFigure.hidden = false;
      renderScores(ranked);
      transitionResult(true).forEach(animation => animation.finished.then(() => animation.cancel(), () => {}));
      showStatus(`${ranked[0].label} · ${pct(ranked[0].score)} model confidence. Image processed on this device.`);
    } catch (error) {
      if (!replacing) empty.querySelector('h3').textContent = 'No prediction';
      showStatus((error.message || 'This image could not be processed.') + (replacing ? ' Still showing the previous image.' : ''), true);
    } finally {
      busy = false; choose.disabled = false; choose.textContent = 'Choose another';
    }
  }

  if (typeof WebAssembly === 'undefined' || typeof DecompressionStream === 'undefined') {
    showStatus('This browser is missing features needed for the model. Try a current version of Chrome or Edge.', true);
    return;
  }
  choose.disabled = false;
  showStatus(privacy);
  choose.addEventListener('click', () => input.click());
  input.addEventListener('change', () => { const file = input.files[0]; input.value = ''; classify(file); });
  drop.addEventListener('dragover', event => { event.preventDefault(); if (!busy) drop.classList.add('drag-over'); });
  drop.addEventListener('dragleave', event => { if (!drop.contains(event.relatedTarget)) drop.classList.remove('drag-over'); });
  drop.addEventListener('drop', event => { event.preventDefault(); drop.classList.remove('drag-over'); classify(event.dataTransfer.files[0]); });
})();
