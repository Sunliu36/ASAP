/* ASAP interactive demo: single-view RGB-D -> completion -> deformable superquadrics, in the browser.
 *
 * Examples: GraspNet-1Billion RealSense frames with results precomputed by the released Python code
 * (feed-forward and with OTR). Live runs (examples or your own RGB-D) repeat the paper's real-sensor
 * preprocessing in JavaScript and run the two ASAP networks with onnxruntime-web (wasm, feed-forward only).
 */
(function () {
  "use strict";

  var BASE = "static/demo/";
  var MODELS = { completer: "static/models/asap_completer.onnx", decoder: "static/models/asap_decoder.onnx" };
  var ORT_URL = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.js";
  var PALETTE = ["#1f5bd0", "#e0732d", "#2a9d6f", "#c43d5f", "#8a5cd1", "#d4a72c", "#2b9bb5", "#7a8f2e",
    "#b5523b", "#5a6fd8", "#3e8e5e", "#cf6aa6", "#6c7a89", "#a0782c", "#3b6f9c", "#9c4f9e"];
  var N_IN = 2048, N_OBS = 4096, N_COMPL = 4096;

  // ------------------------------------------------------------------ helpers
  function $(id) { return document.getElementById(id); }
  function mulberry32(a) {
    return function () {
      a |= 0; a = (a + 0x6D2B79F5) | 0;
      var t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }
  function nextFrame() { return new Promise(function (r) { requestAnimationFrame(function () { setTimeout(r, 0); }); }); }
  function fmt(x, d) { return Number(x).toFixed(d); }

  // ------------------------------------------------------------------ PNG (8/16-bit, first channel) and .npy
  function inflate(bytes) {
    var ds = new DecompressionStream("deflate");
    var stream = new Blob([bytes]).stream().pipeThrough(ds);
    return new Response(stream).arrayBuffer().then(function (b) { return new Uint8Array(b); });
  }
  function decodePNG(buffer) {
    var b = new Uint8Array(buffer), dv = new DataView(buffer);
    var sig = [137, 80, 78, 71, 13, 10, 26, 10];
    for (var i = 0; i < 8; i++) if (b[i] !== sig[i]) return Promise.reject(new Error("This file is not a PNG image."));
    var p = 8, w = 0, h = 0, depth = 0, ctype = 0, interlace = 0, parts = [], total = 0;
    while (p < b.length) {
      var len = dv.getUint32(p);
      var type = String.fromCharCode(b[p + 4], b[p + 5], b[p + 6], b[p + 7]);
      if (type === "IHDR") { w = dv.getUint32(p + 8); h = dv.getUint32(p + 12); depth = b[p + 16]; ctype = b[p + 17]; interlace = b[p + 20]; }
      else if (type === "IDAT") { parts.push(b.subarray(p + 8, p + 8 + len)); total += len; }
      else if (type === "IEND") break;
      p += 12 + len;
    }
    var ch = { 0: 1, 2: 3, 4: 2, 6: 4 }[ctype];
    if (interlace) return Promise.reject(new Error("Interlaced PNG files are not supported."));
    if (!ch || (depth !== 8 && depth !== 16)) return Promise.reject(new Error("Unsupported PNG format (use an 8- or 16-bit PNG)."));
    var z = new Uint8Array(total), o = 0;
    parts.forEach(function (d) { z.set(d, o); o += d.length; });
    return inflate(z).then(function (raw) {
      var bpp = ch * depth / 8, stride = w * bpp, out = new Uint8Array(h * stride), prev = new Uint8Array(stride);
      for (var y = 0; y < h; y++) {
        var f = raw[y * (stride + 1)], src = y * (stride + 1) + 1, row = y * stride;
        for (var x = 0; x < stride; x++) {
          var a = x >= bpp ? out[row + x - bpp] : 0, up = prev[x], c = x >= bpp ? prev[x - bpp] : 0, v = raw[src + x];
          if (f === 1) v += a;
          else if (f === 2) v += up;
          else if (f === 3) v += (a + up) >> 1;
          else if (f === 4) { var pp = a + up - c, pa = Math.abs(pp - a), pb = Math.abs(pp - up), pc = Math.abs(pp - c); v += (pa <= pb && pa <= pc) ? a : (pb <= pc ? up : c); }
          out[row + x] = v & 255;
        }
        prev = out.subarray(row, row + stride);
      }
      var n = w * h, px;
      if (depth === 16) { px = new Uint16Array(n); for (var k = 0; k < n; k++) px[k] = (out[k * bpp] << 8) | out[k * bpp + 1]; }
      else { px = new Uint8Array(n); for (var q = 0; q < n; q++) px[q] = out[q * bpp]; }
      return { width: w, height: h, bitDepth: depth, data: px };
    });
  }
  function parseNPY(buffer) {
    var b = new Uint8Array(buffer), dv = new DataView(buffer);
    if (b[0] !== 0x93 || String.fromCharCode(b[1], b[2], b[3], b[4], b[5]) !== "NUMPY") throw new Error("This file is not a .npy array.");
    var major = b[6], hlen = major === 1 ? dv.getUint16(8, true) : dv.getUint32(8, true), hstart = major === 1 ? 10 : 12;
    var header = new TextDecoder().decode(b.subarray(hstart, hstart + hlen));
    var descr = /'descr':\s*'([^']+)'/.exec(header)[1], fortran = /'fortran_order':\s*True/.test(header);
    var shape = /'shape':\s*\(([^)]*)\)/.exec(header)[1].split(",").map(function (s) { return s.trim(); }).filter(Boolean).map(Number);
    if (fortran || shape.length < 2) throw new Error("Expected a C-ordered H x W depth array.");
    var off = hstart + hlen, slice = buffer.slice(off), data;
    if (descr === "<f4") data = new Float32Array(slice);
    else if (descr === "<f8") data = new Float64Array(slice);
    else if (descr === "<u2") data = new Uint16Array(slice);
    else if (descr === "<i4") data = new Int32Array(slice);
    else if (descr === "<i2") data = new Int16Array(slice);
    else throw new Error("Unsupported .npy dtype " + descr + " (use float32, float64 or uint16).");
    return { width: shape[1], height: shape[0], dtype: descr, data: data };
  }

  // ------------------------------------------------------------------ small linear algebra
  function eigSym3(A) { // Jacobi; returns {values, vectors (columns)} for a symmetric 3x3 [a00,a01,a02,a11,a12,a22]
    var a = [[A[0], A[1], A[2]], [A[1], A[3], A[4]], [A[2], A[4], A[5]]], V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    for (var it = 0; it < 50; it++) {
      var p = 0, q = 1, m = Math.abs(a[0][1]);
      if (Math.abs(a[0][2]) > m) { p = 0; q = 2; m = Math.abs(a[0][2]); }
      if (Math.abs(a[1][2]) > m) { p = 1; q = 2; m = Math.abs(a[1][2]); }
      if (m < 1e-15) break;
      var th = 0.5 * Math.atan2(2 * a[p][q], a[q][q] - a[p][p]), c = Math.cos(th), s = Math.sin(th);
      for (var k = 0; k < 3; k++) { var akp = a[k][p], akq = a[k][q]; a[k][p] = c * akp - s * akq; a[k][q] = s * akp + c * akq; }
      for (var l = 0; l < 3; l++) { var apl = a[p][l], aql = a[q][l]; a[p][l] = c * apl - s * aql; a[q][l] = s * apl + c * aql; }
      for (var r = 0; r < 3; r++) { var vrp = V[r][p], vrq = V[r][q]; V[r][p] = c * vrp - s * vrq; V[r][q] = s * vrp + c * vrq; }
    }
    return { values: [a[0][0], a[1][1], a[2][2]], vectors: V };
  }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function norm(a) { return Math.sqrt(dot(a, a)); }

  // ------------------------------------------------------------------ real-sensor preprocessing (paper's 'plane' variant)
  function erodeCross(mask, w, h) {
    var out = new Uint8Array(w * h);
    for (var y = 1; y < h - 1; y++) for (var x = 1; x < w - 1; x++) {
      var i = y * w + x;
      if (mask[i] && mask[i - 1] && mask[i + 1] && mask[i - w] && mask[i + w]) out[i] = 1;
    }
    return out;
  }
  function dilateDiamond(mask, w, h, r) { // city-block distance <= r (= r iterations of a cross dilation)
    var INF = 1e9, d = new Float32Array(w * h), x, y, i;
    for (i = 0; i < w * h; i++) d[i] = mask[i] ? 0 : INF;
    for (y = 0; y < h; y++) for (x = 0; x < w; x++) { i = y * w + x; if (x > 0) d[i] = Math.min(d[i], d[i - 1] + 1); if (y > 0) d[i] = Math.min(d[i], d[i - w] + 1); }
    for (y = h - 1; y >= 0; y--) for (x = w - 1; x >= 0; x--) { i = y * w + x; if (x < w - 1) d[i] = Math.min(d[i], d[i + 1] + 1); if (y < h - 1) d[i] = Math.min(d[i], d[i + w] + 1); }
    var out = new Uint8Array(w * h);
    for (i = 0; i < w * h; i++) out[i] = d[i] <= r ? 1 : 0;
    return out;
  }
  function backproject(depth, K, w, sel, list) { // list: pixel indices
    var P = new Float64Array(list.length * 3);
    for (var j = 0; j < list.length; j++) {
      var i = list[j], u = i % w, v = (i - u) / w, z = depth[i];
      P[3 * j] = (u - K[2]) * z / K[0]; P[3 * j + 1] = (v - K[3]) * z / K[1]; P[3 * j + 2] = z;
    }
    return P;
  }
  function sampleIdx(n, k, rng) { // k distinct indices of [0, n) (all if n <= k)
    var a = new Int32Array(n); for (var i = 0; i < n; i++) a[i] = i;
    if (n <= k) return a;
    for (var j = 0; j < k; j++) { var r = j + Math.floor(rng() * (n - j)); var t = a[j]; a[j] = a[r]; a[r] = t; }
    return a.slice(0, k);
  }
  function sor(P, n, k, ratio) { // statistical outlier removal on <= ~8k points (brute force)
    var md = new Float64Array(n), best = new Float64Array(k);
    for (var i = 0; i < n; i++) {
      best.fill(Infinity);
      var xi = P[3 * i], yi = P[3 * i + 1], zi = P[3 * i + 2];
      for (var j = 0; j < n; j++) {
        if (j === i) continue;
        var dx = P[3 * j] - xi, dy = P[3 * j + 1] - yi, dz = P[3 * j + 2] - zi, d = dx * dx + dy * dy + dz * dz;
        if (d < best[k - 1]) { var q = k - 1; while (q > 0 && best[q - 1] > d) { best[q] = best[q - 1]; q--; } best[q] = d; }
      }
      var s = 0; for (var m = 0; m < k; m++) s += Math.sqrt(best[m]); md[i] = s / k;
    }
    var mean = 0, sd = 0; for (i = 0; i < n; i++) mean += md[i]; mean /= n;
    for (i = 0; i < n; i++) sd += (md[i] - mean) * (md[i] - mean); sd = Math.sqrt(sd / n);
    var keep = []; for (i = 0; i < n; i++) if (md[i] <= mean + ratio * sd) keep.push(i);
    return keep;
  }
  function fitPlane(depth, K, w, h, excludeMask, objPts, nObj, rng) {
    var cand = [];
    for (var y = 0; y < h; y += 2) for (var x = 0; x < w; x += 2) { var i = y * w + x; if (depth[i] > 0 && !(excludeMask && excludeMask[i])) cand.push(i); }
    if (cand.length < 50) throw new Error("Too few valid depth pixels to find the support plane.");
    var sub = sampleIdx(cand.length, 60000, rng), list = new Int32Array(sub.length);
    for (var s = 0; s < sub.length; s++) list[s] = cand[sub[s]];
    var P = backproject(depth, K, w, null, list), n = list.length;
    var objS = null, nS = 0;
    if (objPts) { var oi = sampleIdx(nObj, 400, rng); nS = oi.length; objS = new Float64Array(nS * 3); for (var t = 0; t < nS; t++) for (var c = 0; c < 3; c++) objS[3 * t + c] = objPts[3 * oi[t] + c]; }
    // No camera-orientation prior (max_tilt=None), as in the paper's GraspNet preprocessing.
    var cosTilt = -2, thr = 0.01, best = null, bc = -1, anyBest = null, anyBc = -1, tmp = new Float64Array(nS);
    for (var it = 0; it < 500; it++) {
      var i0 = Math.floor(rng() * n), i1 = Math.floor(rng() * n), i2 = Math.floor(rng() * n);
      if (i0 === i1 || i1 === i2 || i0 === i2) continue;
      var a = [P[3 * i0], P[3 * i0 + 1], P[3 * i0 + 2]], b = [P[3 * i1], P[3 * i1 + 1], P[3 * i1 + 2]], cc = [P[3 * i2], P[3 * i2 + 1], P[3 * i2 + 2]];
      var nn = cross([b[0] - a[0], b[1] - a[1], b[2] - a[2]], [cc[0] - a[0], cc[1] - a[1], cc[2] - a[2]]), ln = norm(nn);
      if (ln < 1e-12) continue;
      nn = [nn[0] / ln, nn[1] / ln, nn[2] / ln];
      if (-dot(nn, a) < 0) nn = [-nn[0], -nn[1], -nn[2]];
      var cnt = 0, off = dot(nn, a);
      for (var j = 0; j < n; j++) if (Math.abs(nn[0] * P[3 * j] + nn[1] * P[3 * j + 1] + nn[2] * P[3 * j + 2] - off) < thr) cnt++;
      if (cnt > anyBc) { anyBc = cnt; anyBest = [nn, a]; }
      if (-nn[1] < cosTilt) continue;
      if (objS) {
        for (var q = 0; q < nS; q++) tmp[q] = nn[0] * objS[3 * q] + nn[1] * objS[3 * q + 1] + nn[2] * objS[3 * q + 2] - off;
        var sorted = Array.prototype.slice.call(tmp).sort(function (u, v) { return u - v; });
        if (sorted[Math.floor(nS / 2)] < -thr) continue;
      }
      if (cnt > bc) { bc = cnt; best = [nn, a]; }
    }
    if (!best) { best = anyBest; bc = anyBc; }
    var N = best[0], A = best[1], o2 = dot(N, A), mx = 0, my = 0, mz = 0, m = 0;
    for (j = 0; j < n; j++) if (Math.abs(N[0] * P[3 * j] + N[1] * P[3 * j + 1] + N[2] * P[3 * j + 2] - o2) < thr) { mx += P[3 * j]; my += P[3 * j + 1]; mz += P[3 * j + 2]; m++; }
    mx /= m; my /= m; mz /= m;
    var C = [0, 0, 0, 0, 0, 0];
    for (j = 0; j < n; j++) if (Math.abs(N[0] * P[3 * j] + N[1] * P[3 * j + 1] + N[2] * P[3 * j + 2] - o2) < thr) {
      var dx = P[3 * j] - mx, dy = P[3 * j + 1] - my, dz = P[3 * j + 2] - mz;
      C[0] += dx * dx; C[1] += dx * dy; C[2] += dx * dz; C[3] += dy * dy; C[4] += dy * dz; C[5] += dz * dz;
    }
    var e = eigSym3(C), k = 0;
    for (var z = 1; z < 3; z++) if (e.values[z] < e.values[k]) k = z;
    var nr = [e.vectors[0][k], e.vectors[1][k], e.vectors[2][k]];
    if (-dot(nr, [mx, my, mz]) < 0) nr = [-nr[0], -nr[1], -nr[2]];
    return { normal: nr, point: [mx, my, mz], inlier: bc / n };
  }
  function gravityFrame(up, centroid) {
    var y = up.slice(), ly = norm(y); y = [y[0] / ly, y[1] / ly, y[2] / ly];
    var mc = [-centroid[0], -centroid[1], -centroid[2]], pr = dot(mc, y);
    var hz = [mc[0] - pr * y[0], mc[1] - pr * y[1], mc[2] - pr * y[2]];
    if (norm(hz) < 0.02 * norm(centroid)) { var e = [0, -1, 0], pe = dot(e, y); hz = [e[0] - pe * y[0], e[1] - pe * y[1], e[2] - pe * y[2]]; }
    var lz = norm(hz), zz = [hz[0] / lz, hz[1] / lz, hz[2] / lz];
    return [cross(y, zz), y, zz]; // rows
  }
  // Mask -> normalized 4,096-point observation P and camera c in the y-up input frame.
  function prepareInput(depth, K, w, h, mask, seed) {
    var rng = mulberry32(seed), er = erodeCross(mask, w, h), list = [];
    for (var i = 0; i < w * h; i++) if (er[i] && depth[i] > 0) list.push(i);
    if (list.length < 300) throw new Error("The selected region has only " + list.length + " valid depth pixels (300 needed).");
    var sub = sampleIdx(list.length, 8000, rng), l2 = new Int32Array(sub.length);
    for (var s = 0; s < sub.length; s++) l2[s] = list[sub[s]];
    var P0 = backproject(depth, K, w, null, l2), keep = sor(P0, l2.length, 16, 2.0), n = keep.length;
    var P = new Float64Array(n * 3);
    for (var j = 0; j < n; j++) for (var c = 0; c < 3; c++) P[3 * j + c] = P0[3 * keep[j] + c];
    var plane = fitPlane(depth, K, w, h, dilateDiamond(mask, w, h, 10), P, n, rng);
    var cen = [0, 0, 0]; for (j = 0; j < n; j++) for (c = 0; c < 3; c++) cen[c] += P[3 * j + c] / n;
    var G = gravityFrame(plane.normal, cen), Pg = new Float64Array(n * 3), lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
    for (j = 0; j < n; j++) for (var r = 0; r < 3; r++) {
      var v = G[r][0] * P[3 * j] + G[r][1] * P[3 * j + 1] + G[r][2] * P[3 * j + 2];
      Pg[3 * j + r] = v; if (v < lo[r]) lo[r] = v; if (v > hi[r]) hi[r] = v;
    }
    var ctr = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], scale = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]);
    var pts = new Float32Array(N_OBS * 3), withRep = n < N_OBS, perm = withRep ? null : sampleIdx(n, N_OBS, rng);
    for (var q = 0; q < N_OBS; q++) { var t = withRep ? Math.floor(rng() * n) : perm[q]; for (r = 0; r < 3; r++) pts[3 * q + r] = (Pg[3 * t + r] - ctr[r]) / scale; }
    return { points: pts, camera: [-ctr[0] / scale, -ctr[1] / scale, -ctr[2] / scale], G: G, nVisible: list.length, planeInlier: plane.inlier };
  }
  // Click-seeded object mask for custom input: support plane, points above it, 4-connected region growing.
  function segmentClick(depth, K, w, h, px, py) {
    var rng = mulberry32(12345), plane = fitPlane(depth, K, w, h, null, null, 0, rng);
    var N = plane.normal, off = dot(N, plane.point), fg = new Uint8Array(w * h), Z = depth;
    for (var i = 0; i < w * h; i++) {
      var z = Z[i]; if (!(z > 0)) continue;
      var u = i % w, v = (i - u) / w, X = (u - K[2]) * z / K[0], Y = (v - K[3]) * z / K[1];
      if (N[0] * X + N[1] * Y + N[2] * z - off > 0.006) fg[i] = 1;
    }
    var seed = -1, bestD = Infinity;
    for (var dy = -15; dy <= 15; dy++) for (var dx = -15; dx <= 15; dx++) {
      var x = px + dx, y = py + dy; if (x < 0 || y < 0 || x >= w || y >= h) continue;
      var j = y * w + x, d = dx * dx + dy * dy; if (fg[j] && d < bestD) { bestD = d; seed = j; }
    }
    if (seed < 0) throw new Error("No object above the support plane near this point. Click on an object.");
    // Pixels without depth (specular or dark surfaces) inside a foreground blob are bridged by a closing of
    // radius 6; depth continuity is checked against the last valid depth along the growth path.
    var closed = dilateDiamond(fg, w, h, 6), back = new Uint8Array(w * h);
    for (i = 0; i < w * h; i++) back[i] = closed[i] ? 0 : 1;
    closed = dilateDiamond(back, w, h, 6);
    for (i = 0; i < w * h; i++) closed[i] = (fg[i] || (!closed[i] && !(Z[i] > 0))) ? 1 : 0;
    var mask = new Uint8Array(w * h), refZ = new Float32Array(w * h), stack = [seed], cnt = 0, limit = 0.4 * w * h;
    mask[seed] = 1; refZ[seed] = Z[seed];
    while (stack.length) {
      var p = stack.pop(); cnt++;
      if (cnt > limit) throw new Error("The region grew over most of the image. Try a frame where the object stands apart.");
      var pu = p % w, pz = refZ[p], nb = [pu > 0 ? p - 1 : -1, pu < w - 1 ? p + 1 : -1, p - w, p + w];
      for (var k = 0; k < 4; k++) {
        var q = nb[k]; if (q < 0 || q >= w * h || mask[q] || !closed[q]) continue;
        var zq = Z[q];
        if (!(zq > 0)) { mask[q] = 1; refZ[q] = pz; stack.push(q); }
        else if (Math.abs(zq - pz) < 0.01 + 0.01 * pz) { mask[q] = 1; refZ[q] = zq; stack.push(q); }
      }
    }
    for (i = 0; i < w * h; i++) if (mask[i] && !(Z[i] > 0)) mask[i] = 1; // kept for display; no depth -> no point
    return mask;
  }

  // ------------------------------------------------------------------ ASAP frames and FPS
  function fps(pts, N, n) { // CUDA-kernel semantics: start at 0, skip squared norm <= 1e-3, argmax
    var idx = new Int32Array(n), dist = new Float32Array(N).fill(1e10), valid = new Uint8Array(N), last = 0;
    for (var i = 0; i < N; i++) { var a = pts[3 * i], b = pts[3 * i + 1], c = pts[3 * i + 2]; valid[i] = a * a + b * b + c * c > 1e-3 ? 1 : 0; }
    for (var k = 1; k < n; k++) {
      var lx = pts[3 * last], ly = pts[3 * last + 1], lz = pts[3 * last + 2], best = -1, bi = 0;
      for (var j = 0; j < N; j++) {
        if (!valid[j]) continue;
        var dx = pts[3 * j] - lx, dy = pts[3 * j + 1] - ly, dz = pts[3 * j + 2] - lz, d = dx * dx + dy * dy + dz * dz;
        if (d < dist[j]) dist[j] = d;
        if (dist[j] > best) { best = dist[j]; bi = j; }
      }
      idx[k] = bi; last = bi;
    }
    return idx;
  }
  function gather(pts, idx) { var o = new Float32Array(idx.length * 3); for (var i = 0; i < idx.length; i++) { o[3 * i] = pts[3 * idx[i]]; o[3 * i + 1] = pts[3 * idx[i] + 1]; o[3 * i + 2] = pts[3 * idx[i] + 2]; } return o; }

  var ortSessions = null;
  function loadScript(url) {
    return new Promise(function (res, rej) { var s = document.createElement("script"); s.src = url; s.onload = res; s.onerror = function () { rej(new Error("Could not load " + url)); }; document.head.appendChild(s); });
  }
  function fetchWithProgress(url, onBytes) {
    return fetch(url).then(function (r) {
      if (!r.ok) throw new Error("Could not download " + url + " (HTTP " + r.status + ").");
      var total = +r.headers.get("Content-Length") || 0;
      if (!r.body || !r.body.getReader) return r.arrayBuffer();
      var reader = r.body.getReader(), chunks = [], got = 0;
      function pump() {
        return reader.read().then(function (st) {
          if (st.done) { var out = new Uint8Array(got), o = 0; chunks.forEach(function (c) { out.set(c, o); o += c.length; }); return out.buffer; }
          chunks.push(st.value); got += st.value.length; onBytes(got, total); return pump();
        });
      }
      return pump();
    });
  }
  function ensureModels(status) {
    if (ortSessions) return Promise.resolve(ortSessions);
    var p = window.ort ? Promise.resolve() : loadScript(ORT_URL);
    return p.then(function () {
      ort.env.wasm.numThreads = window.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1;
      var done = { c: 0, d: 0 }, tot = { c: 0, d: 0 };
      function show() { var g = done.c + done.d, t = tot.c + tot.d; status("Downloading the ASAP networks (first run only): " + fmt(g / 1e6, 0) + (t ? " / " + fmt(t / 1e6, 0) : "") + " MB"); }
      return Promise.all([
        fetchWithProgress(MODELS.completer, function (g, t) { done.c = g; tot.c = t; show(); }),
        fetchWithProgress(MODELS.decoder, function (g, t) { done.d = g; tot.d = t; show(); }),
      ]);
    }).then(function (bufs) {
      status("Preparing the networks...");
      var o = { executionProviders: ["wasm"], graphOptimizationLevel: "all" };
      return Promise.all([ort.InferenceSession.create(new Uint8Array(bufs[0]), o), ort.InferenceSession.create(new Uint8Array(bufs[1]), o)]);
    }).then(function (s) { ortSessions = { completer: s[0], decoder: s[1] }; return ortSessions; });
  }
  var KEYS = ["scale", "shape", "rotate", "trans", "tapering", "bending_k", "bending_a", "exist"];
  function runASAP(input, status) {
    var t0 = performance.now();
    return ensureModels(status).then(function (S) {
      status("Completing the hidden shape..."); return nextFrame().then(function () { return S; });
    }).then(function (S) {
      var t1 = performance.now(), P = input.points, cam = input.camera;
      var x = gather(P, fps(P, N_OBS, N_IN)), lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (var i = 0; i < N_IN; i++) for (var c = 0; c < 3; c++) { var v = x[3 * i + c]; if (v < lo[c]) lo[c] = v; if (v > hi[c]) hi[c] = v; }
      var bc = [(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, (lo[2] + hi[2]) / 2], ell = Math.max(hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2], 1e-6);
      var vv = [bc[0] - cam[0], bc[1] - cam[1], bc[2] - cam[2]], lv = Math.max(norm(vv), 1e-6);
      var tC = [bc[0] + 0.025 * ell * vv[0] / lv, bc[1] + 0.025 * ell * vv[1] / lv, bc[2] + 0.025 * ell * vv[2] / lv], sC = 1.4 * ell;
      var xin = new Float32Array(N_IN * 3);
      for (i = 0; i < N_IN; i++) for (c = 0; c < 3; c++) xin[3 * i + c] = (x[3 * i + c] - tC[c]) / sC;
      return S.completer.run({ x: new ort.Tensor("float32", xin, [1, N_IN, 3]) }).then(function (r) {
        var y = r.y.data, M = y.length / 3, ys = new Float32Array(y.length);
        for (var j = 0; j < M; j++) for (var c2 = 0; c2 < 3; c2++) ys[3 * j + c2] = y[3 * j + c2] * sC + tC[c2];
        status("Abstracting into primitives...");
        return nextFrame().then(function () {
          var Y = gather(ys, fps(ys, M, N_COMPL)), tD = [0, 0, 0];
          for (var a = 0; a < N_COMPL; a++) for (var b = 0; b < 3; b++) tD[b] += Y[3 * a + b] / N_COMPL;
          var mx = 0; for (a = 0; a < N_COMPL; a++) for (b = 0; b < 3; b++) mx = Math.max(mx, Math.abs(Y[3 * a + b] - tD[b]));
          var sD = Math.max(2 * mx, 1e-4), yd = new Float32Array(N_COMPL * 3);
          for (a = 0; a < N_COMPL; a++) for (b = 0; b < 3; b++) yd[3 * a + b] = (Y[3 * a + b] - tD[b]) / sD;
          var t2 = performance.now();
          return S.decoder.run({ y: new ort.Tensor("float32", yd, [1, N_COMPL, 3]) }).then(function (o) {
            var t3 = performance.now(), prims = [];
            for (var s = 0; s < 16; s++) {
              var e = o.exist.data[s]; if (!(e > 0.5)) continue;
              var R = o.rotate.data;
              prims.push({
                slot: s, existence: e,
                half_axes: [0, 1, 2].map(function (k) { return o.scale.data[3 * s + k] * sD; }),
                exponents: [o.shape.data[2 * s], o.shape.data[2 * s + 1]],
                rotation: [0, 1, 2].map(function (r) { return [0, 1, 2].map(function (cc) { return R[9 * s + 3 * r + cc]; }); }),
                translation: [0, 1, 2].map(function (k) { return o.trans.data[3 * s + k] * sD + tD[k]; }),
                taper: [o.tapering.data[2 * s], o.tapering.data[2 * s + 1]],
                bend_curvature: [0, 1, 2].map(function (k) { return o.bending_k.data[3 * s + k] / sD; }),
                bend_angle: [0, 1, 2].map(function (k) { return o.bending_a.data[3 * s + k]; }),
              });
            }
            return { prims: prims, completion: Y, obs: P, camera: cam, ms: { total: t3 - t0, nets: (t3 - t1), decoder: t3 - t2 } };
          });
        });
      });
    });
  }

  // ------------------------------------------------------------------ DSQ field (SuperFlex sdf_batch) and meshing
  function sgnMax(x, e) { return (x > 0 ? 1 : -1) * Math.max(Math.abs(x), e); }
  function safePow(x, y) { return Math.min(Math.max(Math.pow(Math.min(Math.max(Math.abs(x), 1e-3), 5e2), y), 1e-3), 5e2); }
  function safeMul(x, y) { var sx = Math.sign(x) * Math.min(Math.max(Math.abs(x), 1e-4), 1e6), sy = Math.sign(y) * Math.min(Math.max(Math.abs(y), 1e-4), 1e6); return sx * sy + 1e-4; }
  function invBend(x, y, z, kb, al, axis) {
    var u, v, w;
    if (axis === 0) { u = x; v = y; w = z; } else if (axis === 1) { u = y; v = z; w = x; } else { u = z; v = x; w = y; }
    var inv = 1 / (kb + 1e-6), off = Math.atan2(v, u), R = Math.sqrt(u * u + v * v) * Math.cos(al - off);
    var g = Math.atan2(w, inv - R), r = inv - Math.sqrt(w * w + (inv - R) * (inv - R));
    u = u - (R - r) * Math.cos(al); v = v - (R - r) * Math.sin(al); w = inv * g;
    if (axis === 0) return [u, v, w]; if (axis === 1) return [w, u, v]; return [v, w, u];
  }
  function dsqField(p) { // local coordinates -> phi (< 0 inside, same zero set as SuperFlex's DSQ sdf)
    var sx = p.half_axes[0], sy = p.half_axes[1], sz = p.half_axes[2], e1 = p.exponents[0], e2 = p.exponents[1];
    var kx = p.taper ? p.taper[0] : 0, ky = p.taper ? p.taper[1] : 0, bk = p.bend_curvature || [0, 0, 0], ba = p.bend_angle || [0, 0, 0];
    return function (x, y, z) {
      x = sgnMax(x, 1e-6); y = sgnMax(y, 1e-6); z = sgnMax(z, 1e-6);
      var q = invBend(x, y, z, bk[0], ba[0], 0); q = invBend(q[0], q[1], q[2], bk[1], ba[1], 1); q = invBend(q[0], q[1], q[2], bk[2], ba[2], 2);
      x = q[0]; y = q[1]; z = q[2];
      var fx = sgnMax(safeMul(kx / sz, z) + 1, 1e-6), fy = sgnMax(safeMul(ky / sz, z) + 1, 1e-6);
      x /= fx; y /= fy;
      var t1 = safePow(safePow(x / sx, 2), 1 / e2), t2 = safePow(safePow(y / sy, 2), 1 / e2), t3 = safePow(safePow(z / sz, 2), 1 / e1);
      var inner = safePow(t1 + t2, e2 / e1) + t3;
      return Math.pow(Math.min(Math.max(inner, 1e-3), 5e2), e1 / 2) - 1;
    };
  }
  var TETS = [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]];
  function meshPrimitive(p) {
    var f = dsqField(p), a = p.half_axes, tp = p.taper ? Math.max(Math.abs(p.taper[0]), Math.abs(p.taper[1])) : 0;
    var Rb = 1.25 * norm(a) * (1 + tp), C = 24, hc = 2 * Rb / C, lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity], found = false;
    for (var i = 0; i <= C; i++) for (var j = 0; j <= C; j++) for (var k = 0; k <= C; k++) {
      var x = -Rb + i * hc, y = -Rb + j * hc, z = -Rb + k * hc;
      if (f(x, y, z) < 0) { found = true; if (x < lo[0]) lo[0] = x; if (y < lo[1]) lo[1] = y; if (z < lo[2]) lo[2] = z; if (x > hi[0]) hi[0] = x; if (y > hi[1]) hi[1] = y; if (z > hi[2]) hi[2] = z; }
    }
    if (!found) { lo = [-a[0] * (1 + tp), -a[1] * (1 + tp), -a[2]]; hi = [a[0] * (1 + tp), a[1] * (1 + tp), a[2]]; }
    for (var c = 0; c < 3; c++) { lo[c] -= 1.5 * hc; hi[c] += 1.5 * hc; }
    var L = [hi[0] - lo[0], hi[1] - lo[1], hi[2] - lo[2]], Lmax = Math.max(L[0], L[1], L[2]), Lmin = Math.min(L[0], L[1], L[2]);
    var h = Math.max(Lmax / 64, Math.min(Lmin / 10, Lmax / 24)), n;
    for (; ;) { n = [Math.ceil(L[0] / h) + 1, Math.ceil(L[1] / h) + 1, Math.ceil(L[2] / h) + 1]; if (n[0] * n[1] * n[2] <= 220000) break; h *= 1.1; }
    var nx = n[0], ny = n[1], nz = n[2], val = new Float32Array(nx * ny * nz);
    function id(i2, j2, k2) { return (k2 * ny + j2) * nx + i2; }
    for (k = 0; k < nz; k++) for (j = 0; j < ny; j++) for (i = 0; i < nx; i++) val[id(i, j, k)] = f(lo[0] + i * h, lo[1] + j * h, lo[2] + k * h);
    var verts = [], idx = [], emap = new Map();
    function vtx(A, B) {
      var key = A < B ? A * 1e7 + B : B * 1e7 + A, got = emap.get(key);
      if (got !== undefined) return got;
      var va = val[A], vb = val[B], t = va / (va - vb);
      var ia = A % nx, ja = Math.floor(A / nx) % ny, ka = Math.floor(A / (nx * ny)), ib = B % nx, jb = Math.floor(B / nx) % ny, kb = Math.floor(B / (nx * ny));
      var lx = lo[0] + h * (ia + t * (ib - ia)), ly = lo[1] + h * (ja + t * (jb - ja)), lz = lo[2] + h * (ka + t * (kb - ka));
      var R = p.rotation, T = p.translation, vi = verts.length / 3;
      verts.push(R[0][0] * lx + R[0][1] * ly + R[0][2] * lz + T[0], R[1][0] * lx + R[1][1] * ly + R[1][2] * lz + T[1], R[2][0] * lx + R[2][1] * ly + R[2][2] * lz + T[2]);
      emap.set(key, vi); return vi;
    }
    function pos(I) { var i3 = I % nx, j3 = Math.floor(I / nx) % ny, k3 = Math.floor(I / (nx * ny)); return [i3, j3, k3]; }
    function tri(A, B, Cc, inside, outside) { // orient outward: normal along (outside - inside)
      var pa = verts.slice(3 * A, 3 * A + 3), pb = verts.slice(3 * B, 3 * B + 3), pc = verts.slice(3 * Cc, 3 * Cc + 3);
      var nrm = cross([pb[0] - pa[0], pb[1] - pa[1], pb[2] - pa[2]], [pc[0] - pa[0], pc[1] - pa[1], pc[2] - pa[2]]);
      var pi = pos(inside), po = pos(outside), dl = [po[0] - pi[0], po[1] - pi[1], po[2] - pi[2]], R = p.rotation;
      var dw = [R[0][0] * dl[0] + R[0][1] * dl[1] + R[0][2] * dl[2], R[1][0] * dl[0] + R[1][1] * dl[1] + R[1][2] * dl[2], R[2][0] * dl[0] + R[2][1] * dl[1] + R[2][2] * dl[2]];
      if (dot(nrm, dw) < 0) idx.push(A, Cc, B); else idx.push(A, B, Cc);
    }
    var corner = new Array(8);
    for (k = 0; k < nz - 1; k++) for (j = 0; j < ny - 1; j++) for (i = 0; i < nx - 1; i++) {
      var any = 0, all = 0;
      for (var q = 0; q < 8; q++) { var I = id(i + (q & 1), j + ((q >> 1) & 1), k + ((q >> 2) & 1)); corner[q] = I; if (val[I] < 0) any++; }
      if (any === 0 || any === 8) continue;
      for (var tt = 0; tt < 6; tt++) {
        var T4 = TETS[tt], ins = [], outs = [];
        for (var m = 0; m < 4; m++) { var g = corner[T4[m]]; if (val[g] < 0) ins.push(g); else outs.push(g); }
        if (ins.length === 0 || ins.length === 4) continue;
        if (ins.length === 1) tri(vtx(ins[0], outs[0]), vtx(ins[0], outs[1]), vtx(ins[0], outs[2]), ins[0], outs[0]);
        else if (ins.length === 3) tri(vtx(outs[0], ins[0]), vtx(outs[0], ins[1]), vtx(outs[0], ins[2]), ins[0], outs[0]);
        else {
          var v00 = vtx(ins[0], outs[0]), v01 = vtx(ins[0], outs[1]), v11 = vtx(ins[1], outs[1]), v10 = vtx(ins[1], outs[0]);
          tri(v00, v01, v11, ins[0], outs[0]); tri(v00, v11, v10, ins[0], outs[0]);
        }
      }
      all++;
    }
    return { positions: new Float32Array(verts), indices: verts.length / 3 > 65535 ? new Uint32Array(idx) : new Uint16Array(idx) };
  }

  // ------------------------------------------------------------------ 3D viewer
  function Viewer(host) {
    this.host = host;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.setClearColor(0xffffff, 1);
    host.appendChild(this.renderer.domElement);
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 0.01, 100);
    this.controls = new THREE.OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true; this.controls.dampingFactor = 0.12;
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8a94a0, 0.75));
    var d1 = new THREE.DirectionalLight(0xffffff, 0.75); d1.position.set(2, 3, 2.5); this.scene.add(d1);
    var d2 = new THREE.DirectionalLight(0xffffff, 0.35); d2.position.set(-2.5, 1, -2); this.scene.add(d2);
    this.groups = { obs: new THREE.Group(), completion: new THREE.Group(), prims: new THREE.Group() };
    for (var g in this.groups) this.scene.add(this.groups[g]);
    this.sensorDir = new THREE.Vector3(0, 0.5, 1).normalize();
    var self = this;
    this.resize();
    if (window.ResizeObserver) new ResizeObserver(function () { self.resize(); }).observe(host);
    (function loop() { self.controls.update(); self.renderer.render(self.scene, self.camera); requestAnimationFrame(loop); })();
  }
  Viewer.prototype.resize = function () {
    var w = this.host.clientWidth || 600, h = this.host.clientHeight || 420;
    this.renderer.setSize(w, h, false); this.camera.aspect = w / h; this.camera.updateProjectionMatrix();
  };
  Viewer.prototype.clear = function (name) {
    var g = this.groups[name];
    while (g.children.length) { var c = g.children.pop(); if (c.geometry) c.geometry.dispose(); if (c.material) c.material.dispose(); }
  };
  Viewer.prototype.setPoints = function (name, arr, color, size) {
    this.clear(name);
    var geo = new THREE.BufferGeometry(); geo.setAttribute("position", new THREE.BufferAttribute(arr instanceof Float32Array ? arr : new Float32Array(arr), 3));
    this.groups[name].add(new THREE.Points(geo, new THREE.PointsMaterial({ color: color, size: size, sizeAttenuation: true })));
  };
  Viewer.prototype.setPrims = function (meshes) {
    this.clear("prims");
    var self = this;
    meshes.forEach(function (m, i) {
      if (!m.indices.length) return;
      var geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.BufferAttribute(m.positions, 3));
      geo.setIndex(new THREE.BufferAttribute(m.indices, 1));
      geo.computeVertexNormals();
      var mat = new THREE.MeshStandardMaterial({ color: PALETTE[i % PALETTE.length], roughness: 0.55, metalness: 0.0, transparent: true, opacity: 0.92, side: THREE.DoubleSide });
      self.groups.prims.add(new THREE.Mesh(geo, mat));
    });
  };
  // G: rows of the camera -> y-up frame rotation. Gravity stays the screen's up axis; for a (near) top-down sensor
  // the camera view is tilted slightly so that the image's up direction (-y in camera coordinates) points up on
  // screen, as in the input image. Side and hidden views look from 20 deg above the support plane.
  Viewer.prototype.setSensor = function (cam, G) {
    var v = new THREE.Vector3(cam[0], cam[1], cam[2]);
    if (v.length() < 1e-6) v.set(0, 0.5, 1);
    v.normalize();
    var iu = G ? new THREE.Vector3(-G[0][1], -G[1][1], -G[2][1]) : new THREE.Vector3(0, 1, 0);
    var away = new THREE.Vector3(-iu.x, 0, -iu.z);
    var hz = new THREE.Vector3(v.x, 0, v.z);
    if (hz.length() < 0.25 && away.length() > 1e-6) {
      away.normalize().multiplyScalar(0.25);
      v = new THREE.Vector3(away.x, Math.sqrt(1 - 0.0625) * Math.sign(v.y || 1), away.z);
      hz.set(v.x, 0, v.z);
    }
    this.sensorDir = v;
    this.front = hz.length() > 1e-6 ? hz.normalize() : new THREE.Vector3(0, 0, 1);
  };
  Viewer.prototype.view = function (which) {
    var d;
    if (which === "sensor") d = this.sensorDir.clone();
    else {
      var f = this.front.clone(), e = 20 * Math.PI / 180;
      if (which === "hidden") f.multiplyScalar(-1);
      else f.set(-this.front.z, 0, this.front.x);
      d = new THREE.Vector3(f.x * Math.cos(e), Math.sin(e), f.z * Math.cos(e));
    }
    this.camera.up.set(0, 1, 0);
    this.camera.position.copy(d.multiplyScalar(1.75));
    this.controls.target.set(0, 0, 0); this.camera.lookAt(0, 0, 0); this.controls.update();
  };
  Viewer.prototype.show = function (name, on) { this.groups[name].visible = on; };

  // ------------------------------------------------------------------ UI
  var state = { examples: [], current: null, kind: null, mode: "ff", data: null, live: null, meshCache: new Map() };
  var viewer = null, imgCanvas, imgCtx, overlay = null;

  function setStatus(t, isErr) { var s = $("dm-status"); s.textContent = t; s.classList.toggle("err", !!isErr); }
  function setStats(items) {
    var host = $("dm-stats"); host.innerHTML = "";
    items.forEach(function (it) { var d = document.createElement("div"); d.className = "dm-stat"; d.innerHTML = "<span></span><b></b>"; d.firstChild.textContent = it[0]; d.lastChild.textContent = it[1]; host.appendChild(d); });
  }
  function drawImage() {
    var src = state.image; if (!src) return;
    var W = src.width, H = src.height;
    imgCanvas.width = W; imgCanvas.height = H;
    imgCtx.drawImage(src, 0, 0);
    if (overlay) imgCtx.drawImage(overlay, 0, 0);
  }
  function setOverlay(mask, w, h) {
    if (!mask) { overlay = null; drawImage(); return; }
    var c = document.createElement("canvas"); c.width = w; c.height = h;
    var cx = c.getContext("2d"), im = cx.createImageData(w, h), d = im.data;
    for (var i = 0; i < w * h; i++) {
      if (!mask[i]) continue;
      var u = i % w, edge = (u > 0 && !mask[i - 1]) || (u < w - 1 && !mask[i + 1]) || (i >= w && !mask[i - w]) || (i < w * (h - 1) && !mask[i + w]);
      d[4 * i] = edge ? 255 : 31; d[4 * i + 1] = edge ? 255 : 91; d[4 * i + 2] = edge ? 255 : 208; d[4 * i + 3] = edge ? 255 : 120;
    }
    cx.putImageData(im, 0, 0); overlay = c; drawImage();
  }
  function primsFor(key, prims) {
    if (state.meshCache.has(key)) return state.meshCache.get(key);
    var m = prims.map(meshPrimitive); state.meshCache.set(key, m); return m;
  }
  function render(result, key, extra) {
    viewer.setSensor(result.camera, result.G);
    viewer.setPoints("obs", result.obs, 0x1b2430, 0.012);
    viewer.setPoints("completion", result.completion, 0x9aa3ad, 0.009);
    viewer.setPrims(primsFor(key, result.prims));
    applyLayers();
    if (!state.keepView) viewer.view("sensor");
    state.keepView = true;
    setStats(extra);
  }
  function applyLayers() {
    viewer.show("obs", $("dm-l-obs").checked);
    viewer.show("completion", $("dm-l-compl").checked);
    viewer.show("prims", $("dm-l-prims").checked);
  }
  function showExampleObject(oid) {
    var ex = state.current, o = state.data.objects[String(oid)];
    if (!o) { setStatus("This object has too few valid depth pixels for a reliable view. Pick another one.", true); return; }
    state.oid = oid; state.live = null;
    setOverlay(maskOf(oid), ex.width, ex.height);
    var otr = state.mode === "otr", prims = otr ? o.otr : o.ff;
    render({ obs: o.obs, completion: o.completion, prims: prims, camera: o.camera, G: o.G }, ex.id + ":" + oid + ":" + state.mode,
      [["Object", "#" + oid], ["Visible pixels", o.n_visible.toLocaleString("en-US")], ["Primitives", String(prims.length)], ["Result", otr ? "ASAP + OTR, precomputed" : "ASAP feed-forward, precomputed"]]);
    setStatus("Precomputed with the released code. Drag to rotate, scroll to zoom. Click another object in the image, or run ASAP in this browser.");
    $("dm-run").disabled = false; $("dm-otr").disabled = false;
  }
  function maskOf(oid) {
    var L = state.label, m = new Uint8Array(L.data.length);
    for (var i = 0; i < m.length; i++) m[i] = L.data[i] === oid ? 1 : 0;
    return m;
  }
  function loadImage(url) {
    return new Promise(function (res, rej) { var im = new Image(); im.onload = function () { res(im); }; im.onerror = function () { rej(new Error("Could not load " + url)); }; im.src = url; });
  }
  function selectExample(i) {
    var ex = state.examples[i]; state.current = ex; state.kind = "example"; state.keepView = false; state.depth = null;
    document.querySelectorAll(".dm-chip").forEach(function (c, j) { c.setAttribute("aria-pressed", j === i ? "true" : "false"); });
    $("dm-custom").hidden = true;
    setStatus("Loading example...");
    var dir = BASE + "examples/" + ex.id + "/";
    return Promise.all([loadImage(dir + "rgb.jpg"), fetch(dir + "label.png").then(function (r) { return r.arrayBuffer(); }).then(decodePNG),
      fetch(dir + "results.json").then(function (r) { return r.json(); })]).then(function (r) {
      if (state.current !== ex) return;
      state.image = r[0]; state.label = r[1]; state.data = r[2];
      $("dm-img-caption").textContent = "GraspNet-1Billion, scene " + ex.scene + ", RealSense view " + ex.ann + ". Click an object.";
      showExampleObject(ex.default_object);
    }).catch(function (e) { setStatus(e.message, true); });
  }
  function exampleDepth() {
    var ex = state.current;
    if (state.depth) return Promise.resolve(state.depth);
    return fetch(BASE + "examples/" + ex.id + "/depth.png").then(function (r) { return r.arrayBuffer(); }).then(decodePNG).then(function (d) {
      var z = new Float32Array(d.data.length); for (var i = 0; i < z.length; i++) z[i] = d.data[i] * ex.depth_scale;
      state.depth = { data: z, width: d.width, height: d.height, K: ex.K }; return state.depth;
    });
  }
  function runLive(mask) {
    var D = state.depth, btn = $("dm-run");
    btn.disabled = true;
    setStatus("Preparing the observation...");
    return nextFrame().then(function () {
      var input = prepareInput(D.data, D.K, D.width, D.height, mask, 7);
      return runASAP(input, setStatus).then(function (res) { res.nVisible = input.nVisible; res.G = input.G; return res; });
    }).then(function (res) {
      state.live = res; state.mode = "ff"; syncMode();
      render(res, "live:" + performance.now(), [["Visible pixels", res.nVisible.toLocaleString("en-US")], ["Primitives", String(res.prims.length)],
        ["Networks in this browser", fmt(res.ms.nets / 1000, 2) + " s"], ["Result", "ASAP feed-forward, live"]]);
      setStatus("Done. ASAP ran in this browser (CPU, WebAssembly). Drag to rotate, scroll to zoom.");
      $("dm-otr").disabled = true;
    }).catch(function (e) { console.error(e); setStatus(e.message || String(e), true); }).then(function () { btn.disabled = false; });
  }
  function onRun() {
    if (state.kind === "example") {
      exampleDepth().then(function () { state.keepView = true; return runLive(maskOf(state.oid)); }).catch(function (e) { setStatus(e.message, true); });
    } else if (state.kind === "custom" && state.customMask) {
      runLive(state.customMask);
    }
  }
  function syncMode() {
    document.querySelectorAll("#dm-otr button").forEach(function (b) { b.setAttribute("aria-pressed", b.getAttribute("data-mode") === state.mode ? "true" : "false"); });
  }
  function onImageClick(ev) {
    if (!state.image) return;
    var r = imgCanvas.getBoundingClientRect(), x = Math.floor((ev.clientX - r.left) / r.width * imgCanvas.width), y = Math.floor((ev.clientY - r.top) / r.height * imgCanvas.height);
    if (state.kind === "example") {
      var oid = state.label.data[y * state.label.width + x];
      if (!oid) { setStatus("That pixel is the table. Click an object.", true); return; }
      state.mode = "ff"; syncMode(); showExampleObject(oid);
    } else if (state.kind === "custom") {
      var D = state.depth;
      setStatus("Segmenting the object...");
      nextFrame().then(function () {
        try {
          var m, Lb = state.customLabels;
          if (Lb) {
            var lv = Lb.data[y * Lb.width + x];
            if (!lv) throw new Error("This pixel is outside the mask. Click inside the object mask.");
            m = new Uint8Array(Lb.data.length); for (var i = 0; i < m.length; i++) m[i] = Lb.data[i] === lv ? 1 : 0;
          } else m = segmentClick(D.data, D.K, D.width, D.height, x, y);
          state.customMask = m; setOverlay(m, D.width, D.height);
          return runLive(m);
        } catch (e) { setStatus(e.message, true); }
      });
    }
  }

  // ---------- custom input
  var PRESETS = {
    rs: { name: "RealSense D435, 1280 x 720 (GraspNet)", K: [927.17, 927.37, 651.32, 349.62] },
    kn: { name: "Azure Kinect, 1280 x 720 (GraspNet)", K: [631.55, 631.21, 638.43, 366.50] },
  };
  function readFile(input) { var f = input.files && input.files[0]; if (!f) return Promise.resolve(null); return f.arrayBuffer().then(function (b) { return { name: f.name, buf: b, file: f }; }); }
  function depthToImage(z, w, h) {
    var c = document.createElement("canvas"); c.width = w; c.height = h;
    var cx = c.getContext("2d"), im = cx.createImageData(w, h), d = im.data, lo = Infinity, hi = -Infinity;
    for (var i = 0; i < z.length; i++) if (z[i] > 0) { if (z[i] < lo) lo = z[i]; if (z[i] > hi) hi = z[i]; }
    for (i = 0; i < z.length; i++) { var t = z[i] > 0 ? 1 - (z[i] - lo) / Math.max(hi - lo, 1e-6) : 0; d[4 * i] = 30 + 200 * t; d[4 * i + 1] = 40 + 150 * t; d[4 * i + 2] = 60 + 120 * t; d[4 * i + 3] = 255; }
    cx.putImageData(im, 0, 0); return c;
  }
  function onLoadCustom() {
    var K = [+$("dm-fx").value, +$("dm-fy").value, +$("dm-cx").value, +$("dm-cy").value], ds = +$("dm-dscale").value;
    if (!(K[0] > 0 && K[1] > 0)) { setStatus("Enter the depth camera intrinsics (fx, fy, cx, cy in pixels).", true); return; }
    setStatus("Reading the files...");
    state.customLabels = null;
    Promise.all([readFile($("dm-depth")), readFile($("dm-rgb")), readFile($("dm-mask"))]).then(function (f) {
      if (!f[0]) throw new Error("Choose a depth file (16-bit PNG or .npy).");
      var isNpy = /\.npy$/i.test(f[0].name);
      var dP = isNpy ? Promise.resolve(parseNPY(f[0].buf)) : decodePNG(f[0].buf);
      return dP.then(function (d) {
        if (!isNpy && d.bitDepth !== 16) throw new Error("The depth PNG is 8-bit. Use the sensor's 16-bit depth PNG.");
        var z = new Float32Array(d.data.length), isFloat = isNpy && /f/.test(d.dtype);
        for (var i = 0; i < z.length; i++) { var v = d.data[i]; z[i] = isFloat ? (v > 0 && isFinite(v) ? v : 0) : v * ds; }
        state.depth = { data: z, width: d.width, height: d.height, K: K };
        var maskP = f[2] ? decodePNG(f[2].buf).then(function (mk) {
          if (mk.width !== d.width || mk.height !== d.height) throw new Error("The mask (" + mk.width + " x " + mk.height + ") and the depth map (" + d.width + " x " + d.height + ") differ in size.");
          state.customLabels = mk;
        }) : Promise.resolve();
        return maskP.then(function () {
        if (!f[1]) return depthToImage(z, d.width, d.height);
        return loadImage(URL.createObjectURL(f[1].file)).then(function (im) {
          if (im.width !== d.width || im.height !== d.height) throw new Error("The RGB image (" + im.width + " x " + im.height + ") and the depth map (" + d.width + " x " + d.height + ") differ in size. Use an RGB image aligned to the depth map.");
          return im;
        });
        });
      });
    }).then(function (im) {
      state.kind = "custom"; state.image = im; state.customMask = null; state.keepView = false; overlay = null; drawImage();
      $("dm-img-caption").textContent = state.customLabels ? "Your frame. Click inside a masked object." : "Your frame. Click an object that stands on a table.";
      setStatus("Click an object in the image. ASAP then segments it, downloads the networks once (about 90 MB) and runs in this browser.");
    }).catch(function (e) { setStatus(e.message, true); });
  }
  function selectCustom() {
    document.querySelectorAll(".dm-chip").forEach(function (c) { c.setAttribute("aria-pressed", c.id === "dm-chip-custom" ? "true" : "false"); });
    $("dm-custom").hidden = false;
    setStatus("Load an aligned depth map (16-bit PNG in millimetres, or a .npy in metres) with its intrinsics, plus an optional RGB image.");
  }

  function init() {
    var root = $("asap-demo"); if (!root || !window.THREE) return;
    imgCanvas = $("dm-img"); imgCtx = imgCanvas.getContext("2d");
    viewer = new Viewer($("dm-view"));
    imgCanvas.addEventListener("click", onImageClick);
    ["dm-l-obs", "dm-l-compl", "dm-l-prims"].forEach(function (id) { $(id).addEventListener("change", applyLayers); });
    document.querySelectorAll("#dm-otr button").forEach(function (b) {
      b.addEventListener("click", function () { if (state.kind !== "example" || state.live) return; state.mode = b.getAttribute("data-mode"); state.keepView = true; syncMode(); showExampleObject(state.oid); });
    });
    document.querySelectorAll("[data-view]").forEach(function (b) { b.addEventListener("click", function () { viewer.view(b.getAttribute("data-view")); }); });
    $("dm-run").addEventListener("click", onRun);
    $("dm-load").addEventListener("click", onLoadCustom);
    $("dm-preset").addEventListener("change", function () {
      var p = PRESETS[this.value]; if (!p) return;
      $("dm-fx").value = p.K[0]; $("dm-fy").value = p.K[1]; $("dm-cx").value = p.K[2]; $("dm-cy").value = p.K[3];
    });
    fetch(BASE + "examples/examples.json").then(function (r) { return r.json(); }).then(function (list) {
      state.examples = list;
      var host = $("dm-chips");
      list.forEach(function (ex, i) {
        var b = document.createElement("button"); b.type = "button"; b.className = "dm-chip"; b.setAttribute("aria-pressed", "false");
        b.innerHTML = '<img alt="" width="160" height="90"><span></span>'; b.firstChild.src = BASE + "examples/" + ex.id + "/thumb.jpg"; b.lastChild.textContent = ex.title;
        b.addEventListener("click", function () { selectExample(i); }); host.appendChild(b);
      });
      var c = document.createElement("button"); c.type = "button"; c.className = "dm-chip dm-chip-custom"; c.id = "dm-chip-custom"; c.setAttribute("aria-pressed", "false");
      c.innerHTML = '<span class="dm-plus">+</span><span>Your RGB-D</span>'; c.addEventListener("click", selectCustom); host.appendChild(c);
      return selectExample(0);
    }).catch(function (e) { setStatus("Could not load the examples: " + e.message, true); });
    window.ASAPDemo = { fitPlane: fitPlane, mulberry32: mulberry32, segmentClick: segmentClick, prepareInput: prepareInput, runASAP: runASAP, meshPrimitive: meshPrimitive, dsqField: dsqField, decodePNG: decodePNG, fps: fps, state: state };
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init); else init();
})();
