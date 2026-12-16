/* Feature extraction for the KNN classifier, run in the browser.
   Each step mirrors the OpenCV calls in main_defect_recognition.py:
   greyscale -> resize 128x128 -> Gaussian blur -> CLAHE -> Otsu -> Canny -> 32 features. */
(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory();
  else root.SteelPipeline = factory();
})(typeof self !== 'undefined' ? self : this, function () {
  'use strict';
  var SIDE = 128, SCALE = 1 << 11, BLUR = [64, 128, 64];

  function toGray(rgba, w, h) {
    var out = new Uint8Array(w * h);
    for (var p = 0, j = 0; p < out.length; p++, j += 4) {
      out[p] = (rgba[j] * 4899 + rgba[j + 1] * 9617 + rgba[j + 2] * 1868 + 8192) >> 14;
    }
    return out;
  }

  // OpenCV INTER_LINEAR: half-pixel centres, two taps, fixed point 1/2048.
  function taps(srcN, dstN) {
    var scale = srcN / dstN, idx = new Int32Array(dstN), a0 = new Int32Array(dstN), a1 = new Int32Array(dstN);
    for (var d = 0; d < dstN; d++) {
      var f = (d + 0.5) * scale - 0.5, s = Math.floor(f);
      f -= s;
      if (s < 0) { s = 0; f = 0; }
      if (s > srcN - 2) { s = Math.max(0, srcN - 2); f = srcN > 1 ? 1 : 0; }
      idx[d] = s;
      a0[d] = Math.round((1 - f) * SCALE);
      a1[d] = Math.round(f * SCALE);
    }
    return { idx: idx, a0: a0, a1: a1 };
  }

  function resize(gray, sw, sh) {
    var tx = taps(sw, SIDE), ty = taps(sh, SIDE);
    var rows = new Int32Array(sh * SIDE);
    for (var y = 0; y < sh; y++) {
      var base = y * sw;
      for (var x = 0; x < SIDE; x++) {
        var s = tx.idx[x];
        rows[y * SIDE + x] = s + 1 < sw
          ? gray[base + s] * tx.a0[x] + gray[base + s + 1] * tx.a1[x]
          : gray[base + s] * SCALE;
      }
    }
    var out = new Uint8Array(SIDE * SIDE);
    for (var yy = 0; yy < SIDE; yy++) {
      var t = ty.idx[yy], t2 = Math.min(sh - 1, t + 1);
      for (var xx = 0; xx < SIDE; xx++) {
        var v = rows[t * SIDE + xx] * ty.a0[yy] + rows[t2 * SIDE + xx] * ty.a1[yy];
        var r = (v + (1 << 21)) >> 22;
        out[yy * SIDE + xx] = r < 0 ? 0 : r > 255 ? 255 : r;
      }
    }
    return out;
  }

  function clampIdx(i, n) {
    if (i < 0) return n > 1 ? 1 : 0;
    if (i >= n) return n > 1 ? n - 2 : 0;
    return i;
  }

  function edgeIdx(i, n, mode) {
    if (mode === 'replicate') return i < 0 ? 0 : i >= n ? n - 1 : i;
    return clampIdx(i, n);
  }

  // 3x3 Gaussian, sigma 0 -> OpenCV's [0.25 0.5 0.25] separable kernel, 8-bit fixed point.
  function blur(src) {
    var n = SIDE, rows = new Int32Array(n * n), out = new Uint8Array(n * n);
    for (var y = 0; y < n; y++) {
      for (var x = 0; x < n; x++) {
        var l = y * n + clampIdx(x - 1, n), c = y * n + x, r = y * n + clampIdx(x + 1, n);
        rows[y * n + x] = (src[l] * BLUR[0] + src[c] * BLUR[1] + src[r] * BLUR[2] + 128) >> 8;
      }
    }
    for (var yy = 0; yy < n; yy++) {
      var u = clampIdx(yy - 1, n) * n, cc = yy * n, d = clampIdx(yy + 1, n) * n;
      for (var xx = 0; xx < n; xx++) {
        var v = (rows[u + xx] * BLUR[0] + rows[cc + xx] * BLUR[1] + rows[d + xx] * BLUR[2] + 128) >> 8;
        out[cc + xx] = v < 0 ? 0 : v > 255 ? 255 : v;
      }
    }
    return out;
  }

  // CLAHE: 8x8 tiles, clip limit 2, bilinear blend of neighbouring tile LUTs.
  function clahe(src, clip, tiles) {
    var n = SIDE, tile = n / tiles, lutScale = 255 / (tile * tile);
    var limit = Math.max(1, Math.floor(clip * tile * tile / 256));
    var luts = new Float64Array(tiles * tiles * 256), hist = new Int32Array(256);
    for (var ty = 0; ty < tiles; ty++) {
      for (var tx = 0; tx < tiles; tx++) {
        hist.fill(0);
        for (var y = ty * tile; y < (ty + 1) * tile; y++) {
          var row = y * n + tx * tile;
          for (var x = 0; x < tile; x++) hist[src[row + x]]++;
        }
        var excess = 0;
        for (var i = 0; i < 256; i++) if (hist[i] > limit) { excess += hist[i] - limit; hist[i] = limit; }
        var batch = Math.floor(excess / 256), residual = excess - batch * 256;
        for (var j = 0; j < 256; j++) hist[j] += batch;
        if (residual > 0) {
          var step = Math.max(Math.floor(256 / residual), 1);
          for (var k = 0; k < 256 && residual > 0; k += step, residual--) hist[k]++;
        }
        var base = (ty * tiles + tx) * 256, sum = 0;
        for (var q = 0; q < 256; q++) { sum += hist[q]; luts[base + q] = sum * lutScale; }
      }
    }
    var out = new Uint8Array(n * n);
    for (var oy = 0; oy < n; oy++) {
      var fyRaw = (oy + 0.5) / tile - 0.5, fy0 = Math.floor(fyRaw), fy = fyRaw - fy0;
      var fy1 = Math.min(Math.max(fy0, 0), tiles - 1);
      var fy2 = Math.min(Math.max(fy0 + 1, 0), tiles - 1);
      for (var ox = 0; ox < n; ox++) {
        var fxRaw = (ox + 0.5) / tile - 0.5, fx0 = Math.floor(fxRaw), fx = fxRaw - fx0;
        var fx1 = Math.min(Math.max(fx0, 0), tiles - 1);
        var fx2 = Math.min(Math.max(fx0 + 1, 0), tiles - 1);
        var v = src[oy * n + ox];
        var l11 = luts[(fy1 * tiles + fx1) * 256 + v], l12 = luts[(fy1 * tiles + fx2) * 256 + v];
        var l21 = luts[(fy2 * tiles + fx1) * 256 + v], l22 = luts[(fy2 * tiles + fx2) * 256 + v];
        var res = (1 - fx) * (1 - fy) * l11 + fx * (1 - fy) * l12 + (1 - fx) * fy * l21 + fx * fy * l22;
        var r = Math.floor(res + 0.5);
        out[oy * n + ox] = r < 0 ? 0 : r > 255 ? 255 : r;
      }
    }
    return out;
  }

  // Otsu: the threshold that maximises between-class variance.
  function otsu(img) {
    var hist = new Float64Array(256), i;
    for (i = 0; i < img.length; i++) hist[img[i]]++;
    var scale = 1 / img.length, mu = 0;
    for (i = 0; i < 256; i++) mu += i * hist[i] * scale;
    var q1 = 0, mu1 = 0, best = -1, threshold = 0;
    for (i = 0; i < 256; i++) {
      var p = hist[i] * scale;
      mu1 += i * p; q1 += p;
      if (q1 === 0) continue;
      var q2 = 1 - q1;
      if (q2 === 0) break;
      var mu2 = (mu - mu1) / q2, diff = mu1 / q1 - mu2;
      var sigma = q1 * q2 * diff * diff;
      if (sigma > best) { best = sigma; threshold = i; }
    }
    return threshold;
  }

  function sobel(img, dx, mode) {
    var n = SIDE, out = new Float64Array(n * n);
    for (var y = 0; y < n; y++) {
      var u = edgeIdx(y - 1, n, mode) * n, c = y * n, d = edgeIdx(y + 1, n, mode) * n;
      for (var x = 0; x < n; x++) {
        var l = edgeIdx(x - 1, n, mode), r = edgeIdx(x + 1, n, mode);
        out[c + x] = dx
          ? (img[u + r] + 2 * img[c + r] + img[d + r]) - (img[u + l] + 2 * img[c + l] + img[d + l])
          : (img[d + l] + 2 * img[d + x] + img[d + r]) - (img[u + l] + 2 * img[u + x] + img[u + r]);
      }
    }
    return out;
  }

  // Canny: L1 gradient, non-maximum suppression along the gradient, 8-connected
  // hysteresis. Thresholds are the low/high pair from the Python pipeline.
  function canny(img, low, high) {
    var n = SIDE, size = n * n, i;
    var gx = sobel(img, 1, 'replicate'), gy = sobel(img, 0, 'replicate');
    var mag = new Float64Array(size), keep = new Uint8Array(size);
    for (i = 0; i < size; i++) mag[i] = Math.abs(gx[i]) + Math.abs(gy[i]);
    for (var y = 1; y < n - 1; y++) {
      for (var x = 1; x < n - 1; x++) {
        var idx = y * n + x, m = mag[idx];
        var sx = gx[idx] > 0 ? 1 : gx[idx] < 0 ? -1 : 0;
        var sy = gy[idx] > 0 ? 1 : gy[idx] < 0 ? -1 : 0;
        if (sx === 0 && sy === 0) { keep[idx] = 1; continue; }
        var fwd = mag[(y + sy) * n + (x + sx)], back = mag[(y - sy) * n + (x - sx)];
        keep[idx] = m >= fwd && m >= back ? 1 : 0;
      }
    }
    var strong = new Uint8Array(size), weak = new Uint8Array(size);
    for (i = 0; i < size; i++) {
      if (!keep[i]) continue;
      if (mag[i] > high) strong[i] = 1;
      else if (mag[i] >= low) weak[i] = 1;
    }
    var out = Uint8Array.from(strong), stack = [];
    for (i = 0; i < size; i++) if (strong[i]) stack.push(i);
    while (stack.length) {
      var cur = stack.pop(), cy = (cur / n) | 0, cx = cur % n;
      for (var dy = -1; dy <= 1; dy++) {
        for (var dx2 = -1; dx2 <= 1; dx2++) {
          var ny = cy + dy, nx = cx + dx2;
          if (ny < 0 || ny >= n || nx < 0 || nx >= n) continue;
          var ni = ny * n + nx;
          if (weak[ni] && !out[ni]) { out[ni] = 1; stack.push(ni); }
        }
      }
    }
    return out;
  }

  // 32 features: 7 intensity statistics, a 16-bin histogram, 7 gradient/texture
  // measures and 2 segmentation measures, in the order the Python model expects.
  function features(enh, mask, edges) {
    var n = enh.length, f = new Float64Array(32), i;
    var mean = 0, m2 = 0, m3 = 0, m4 = 0;
    for (i = 0; i < n; i++) mean += enh[i];
    mean /= n;
    for (i = 0; i < n; i++) {
      var d = enh[i] - mean;
      m2 += d * d; m3 += d * d * d; m4 += d * d * d * d;
    }
    var std = Math.sqrt(m2 / n), sd = std + 1e-6;
    f[0] = mean;
    f[1] = sd;
    f[2] = (m3 / n) / (sd * sd * sd);
    f[3] = (m4 / n) / (sd * sd * sd * sd);
    // percentiles with linear interpolation between order statistics (numpy default)
    var sorted = Array.prototype.slice.call(enh).sort(function (a, b) { return a - b; });
    var pct = function (p) {
      var pos = (n - 1) * p / 100, lo = Math.floor(pos), hi = Math.min(lo + 1, n - 1);
      return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
    };
    f[4] = pct(25); f[5] = pct(50); f[6] = pct(75);
    var hist = new Float64Array(16);
    for (i = 0; i < n; i++) hist[enh[i] >> 4]++;
    for (i = 0; i < 16; i++) f[7 + i] = hist[i] / n;
    var sx = sobel(enh, 1, 'reflect101'), sy = sobel(enh, 0, 'reflect101');
    var asx = 0, asy = 0, magSum = 0, magSq = 0, sxSum = 0, sySum = 0, sxSq = 0, sySq = 0;
    for (i = 0; i < n; i++) {
      var ax = Math.abs(sx[i]), ay = Math.abs(sy[i]), mg = Math.sqrt(sx[i] * sx[i] + sy[i] * sy[i]);
      asx += ax; asy += ay; magSum += mg; magSq += mg * mg;
      sxSum += sx[i]; sySum += sy[i]; sxSq += sx[i] * sx[i]; sySq += sy[i] * sy[i];
    }
    var sxMean = sxSum / n, syMean = sySum / n, magMean = magSum / n;
    f[23] = asx / n;
    f[24] = Math.sqrt(Math.max(0, sxSq / n - sxMean * sxMean));
    f[25] = asy / n;
    f[26] = Math.sqrt(Math.max(0, sySq / n - syMean * syMean));
    f[27] = magMean;
    f[28] = Math.sqrt(Math.max(0, magSq / n - magMean * magMean));
    // Laplacian variance, 4-neighbour kernel
    var lapSum = 0, lapSq = 0;
    for (var ly = 0; ly < SIDE; ly++) {
      var u = clampIdx(ly - 1, SIDE) * SIDE, c = ly * SIDE, dn = clampIdx(ly + 1, SIDE) * SIDE;
      for (var lx = 0; lx < SIDE; lx++) {
        var v = enh[u + lx] + enh[dn + lx] + enh[c + clampIdx(lx - 1, SIDE)] + enh[c + clampIdx(lx + 1, SIDE)] - 4 * enh[c + lx];
        lapSum += v; lapSq += v * v;
      }
    }
    f[29] = lapSq / n - (lapSum / n) * (lapSum / n);
    var fg = 0, ed = 0;
    for (i = 0; i < n; i++) { if (mask[i] > 0) fg++; if (edges[i] > 0) ed++; }
    f[30] = fg / n;
    f[31] = ed / n;
    return f;
  }

  function analyse(rgba, w, h) {
    var gray = toGray(rgba, w, h);
    var small = resize(gray, w, h);
    var enh = clahe(blur(small), 2, 8);
    var t = otsu(enh);
    var mask = new Uint8Array(enh.length);
    for (var i = 0; i < enh.length; i++) mask[i] = enh[i] > t ? 255 : 0;
    var edges = canny(enh, 50, 150);
    return { gray: small, enhanced: enh, mask: mask, edges: edges, threshold: t, vector: features(enh, mask, edges) };
  }

  return { analyse: analyse, SIDE: SIDE };
});
