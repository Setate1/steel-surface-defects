/* Runs the trained KNN classifier in the page. No file is sent off this device. */
(() => {
  'use strict';
  const model = window.SteelKNN, pipeline = window.SteelPipeline;
  const pretty = { crazing: 'Crazing', inclusion: 'Inclusion', patches: 'Patches', pitted_surface: 'Pitted surface', 'rolled-in_scale': 'Rolled-in scale', scratches: 'Scratches' };
  const nameOf = label => pretty[label] || label;
  const maxPixels = 16_000_000, side = pipeline ? pipeline.SIDE : 128;
  const privacy = 'Runs offline in your browser. Your image stays on this device.';
  const $ = id => document.getElementById(id);
  const input = $('steel-input'), choose = $('steel-choose'), drop = $('steel-drop-zone');
  const status = $('steel-status'), empty = $('steel-empty'), result = $('steel-result');
  const visuals = $('steel-visuals');
  let busy = false;

  const vectors = (() => {
    const raw = atob(model.X), bytes = new Uint8Array(raw.length);
    for (let i = 0; i < raw.length; i++) bytes[i] = raw.charCodeAt(i);
    const x = new Float32Array(bytes.buffer, 0, model.nTrain * model.nComponents);
    const labels = new Uint8Array(atob(model.y).split('').map(c => c.charCodeAt(0)));
    const classDist = new Array(model.classes.length).fill(Infinity);
    return { x, labels, classDist };
  })();

  function showStatus(text, error = false) {
    status.textContent = text;
    status.classList.toggle('is-error', error);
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

  // Canvas pixels in the order the Python pipeline sees them: greyscale values
  // from an RGB image composited on white.
  function pixels(image) {
    const w = image.naturalWidth, h = image.naturalHeight;
    if (w * h > maxPixels || Math.max(w, h) > 8192) throw new Error('This picture is too large. Crop around one defect and try again.');
    const canvas = document.createElement('canvas');
    canvas.width = w; canvas.height = h;
    const ctx = canvas.getContext('2d', { willReadFrequently: true });
    ctx.fillStyle = '#fff'; ctx.fillRect(0, 0, w, h); ctx.drawImage(image, 0, 0);
    const data = ctx.getImageData(0, 0, w, h).data;
    canvas.width = canvas.height = 0;
    return { data, w, h };
  }

  // Standardise with the training mean and scale, project on the fitted PCA
  // components, then take the Euclidean distance to every training image.
  function classify(vector) {
    const nComp = model.nComponents, point = new Float64Array(nComp);
    for (let c = 0; c < nComp; c++) {
      let sum = 0;
      const row = model.components[c];
      for (let i = 0; i < vector.length; i++) sum += row[i] * (vector[i] - model.mean[i]) / model.scale[i] - row[i] * model.pcaMean[i];
      point[c] = sum;
    }
    const best = [];
    for (let t = 0; t < model.nTrain; t++) {
      let d = 0;
      for (let c = 0; c < nComp; c++) { const v = point[c] - vectors.x[t * nComp + c]; d += v * v; }
      best.push([Math.sqrt(d), t]);
    }
    best.sort((a, b) => a[0] - b[0]);
    vectors.classDist.fill(Infinity);
    for (const [d, t] of best) {
      const c = vectors.labels[t];
      if (d < vectors.classDist[c]) vectors.classDist[c] = d;
    }
    return { nearest: best[0], ranked: model.classes.map((label, i) => ({ label, i, d: vectors.classDist[i] })).sort((a, b) => a.d - b.d) };
  }

  function toImage(canvas, values, colors) {
    const ctx = canvas.getContext('2d');
    const frame = ctx.createImageData(side, side);
    for (let i = 0; i < values.length; i++) {
      const rgb = colors ? colors(values[i]) : [values[i], values[i], values[i]];
      const o = i * 4;
      frame.data[o] = rgb[0]; frame.data[o + 1] = rgb[1]; frame.data[o + 2] = rgb[2]; frame.data[o + 3] = 255;
    }
    ctx.putImageData(frame, 0, 0);
  }

  function renderScores(ranked) {
    const far = ranked[ranked.length - 1].d, near = ranked[0].d;
    const span = Math.max(far - near, 1e-6);
    const items = ranked.map(({ label, d }) => {
      const row = document.createElement('li'); row.className = 'demo-score';
      const name = document.createElement('span'); name.textContent = nameOf(label);
      const number = document.createElement('span'); number.textContent = d.toFixed(2);
      const track = document.createElement('span'); track.className = 'demo-score-track'; track.setAttribute('aria-hidden', 'true');
      const fill = document.createElement('span'); fill.className = 'demo-score-fill';
      fill.style.width = `${(1 - (d - near) / span) * 100}%`;
      track.append(fill); row.append(name, number, track);
      return row;
    });
    $('steel-scores').replaceChildren(...items);
  }

  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)');
  reduced.addEventListener('change', event => {
    if (event.matches) [visuals, result].forEach(el => el.getAnimations().forEach(animation => animation.cancel()));
  });
  const paint = () => new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  function transitionResult(entering) {
    if (reduced.matches || typeof result.animate !== 'function') return [];
    const full = { opacity: 1, transform: 'translateY(0)' };
    const faded = { opacity: 0, transform: `translateY(${entering ? 5 : -4}px)` };
    return [visuals, result].map(el => el.animate(entering ? [faded, full] : [full, faded], {
      duration: entering ? 260 : 155,
      easing: entering ? 'ease-out' : 'ease-in',
      fill: 'both'
    }));
  }

  async function classifyFile(file) {
    if (!file || busy) return;
    busy = true; choose.disabled = true;
    const replacing = !result.hidden;
    if (!replacing) empty.querySelector('h3').textContent = 'Reading image';
    showStatus('Reading image…');
    try {
      if (!/\.(jpe?g|png|webp|bmp)$/i.test(file.name)) throw new Error('Use a JPG, PNG, WebP, or BMP image.');
      if (file.size > 64 * 1024 * 1024) throw new Error('This file is too large. Crop around one defect and try again.');
      const image = await decode(file);
      const { data, w, h } = pixels(image);
      showStatus('Extracting the 32 features…'); await paint();
      const shot = pipeline.analyse(data, w, h);
      const { nearest, ranked } = classify(shot.vector);
      const outgoing = replacing ? transitionResult(false) : [];
      await Promise.allSettled(outgoing.map(animation => animation.finished));
      outgoing.forEach(animation => animation.cancel());
      toImage($('steel-preview'), shot.enhanced);
      toImage($('steel-mask'), shot.mask);
      toImage($('steel-edges'), shot.edges, v => (v ? [255, 255, 255] : [0, 0, 0]));
      visuals.hidden = false;
      $('steel-label').textContent = nameOf(ranked[0].label);
      $('steel-confidence').textContent = `closest of ${model.nTrain.toLocaleString('en-US')} training images · ${nearest[0].toFixed(2)} away`;
      renderScores(ranked);
      result.hidden = false; empty.hidden = true;
      transitionResult(true).forEach(animation => animation.finished.then(() => animation.cancel(), () => {}));
      showStatus('Image processed on this device.');
    } catch (error) {
      if (!replacing) empty.querySelector('h3').textContent = 'No prediction';
      showStatus((error.message || 'This image could not be processed.') + (replacing ? ' Still showing the previous image.' : ''), true);
    } finally {
      busy = false; choose.disabled = false; choose.textContent = 'Choose another';
    }
  }

  if (!model || !pipeline) {
    showStatus('The classifier files did not load. Keep the whole folder together and reload.', true);
    return;
  }
  choose.disabled = false;
  showStatus(privacy);
  choose.addEventListener('click', () => input.click());
  input.addEventListener('change', () => { const file = input.files[0]; input.value = ''; classifyFile(file); });
  drop.addEventListener('dragover', event => { event.preventDefault(); if (!busy) drop.classList.add('drag-over'); });
  drop.addEventListener('dragleave', event => { if (!drop.contains(event.relatedTarget)) drop.classList.remove('drag-over'); });
  drop.addEventListener('drop', event => { event.preventDefault(); drop.classList.remove('drag-over'); classifyFile(event.dataTransfer.files[0]); });
})();
