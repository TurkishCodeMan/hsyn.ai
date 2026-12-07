// hsyn.ai: etkileşimli 3D kayıp yüzeyi. Saf WebGL 1, bağımlılık yok.
//
// Veri: data/landscapes.js (window.HSYN_LANDSCAPES) ya da data/landscapes.json, landscape.py üretir.
// Her faz için 25 x 25 ızgarada ölçülmüş kayıp, PCA düzlemine izdüşürülmüş snapshot yolu ve eğitim eğrisi.
//
// Çizim: log10 kayıp, Catmull-Rom ile 4x yumuşatma, viridis renkler (koyu = düşük), log ölçekte eşit aralıklı
// kontur çizgileri, yüzeyin altında zemine inen bir "kaide" ve zemin ızgarası. Fazlar arasında yüzey biçim değiştirir
// (morph). Zaman çubuğu eğitim yolunu adım adım oynatır.
(function () {
  "use strict";

  var stage = document.querySelector(".stage");
  var canvas = stage.querySelector(".gl");
  var $ = function (id) { return document.getElementById(id); };
  var NOOP = { set textContent(v) {}, set innerHTML(v) {}, addEventListener: function () {}, setAttribute: function () {},
               getContext: function () { return null; }, getBoundingClientRect: function () { return { width: 0, height: 0 }; } };
  var $o = function (id) { return $(id) || NOOP; };   // isteğe bağlı öğeler (ablasyon sayfasında olmayabilir)
  // veri değişkeni sayfadan seçilir: <section class="stage" data-var="HSYN_ARCH" data-json="data/arch.json">
  var DATA_VAR = stage.dataset.var || "HSYN_LANDSCAPES", DATA_JSON = stage.dataset.json || "data/landscapes.json";

  // ------------------------------------------------------------------ sabitler
  var UP = 4;                  // ızgara yumuşatma çarpanı
  var WIDTH = 2.5;             // yön 1 boyunca dünya genişliği
  var ZH = 0.95;               // en yüksek kaybın dünya yüksekliği
  var FLOOR = -0.16;           // kaidenin indiği zemin
  var VIRIDIS = ["#440154", "#482878", "#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
  var DEF = { az: -100, el: 36, dist: 4.6 };
  var PHASE_LABEL = { base: "Base", long: "Long", instruct: "Instruct" };
  function labelOf(k) { var m = (DATA && DATA._meta && DATA._meta.labels) || {}; return m[k] || PHASE_LABEL[k] || k; }
  function shortOf(k) { var m = (DATA && DATA._meta && DATA._meta.short) || {}; return m[k] || PHASE_LABEL[k] || k; }
  var reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  // ------------------------------------------------------------------ küçük matematik
  function rgb(h) { return [parseInt(h.slice(1, 3), 16) / 255, parseInt(h.slice(3, 5), 16) / 255, parseInt(h.slice(5, 7), 16) / 255]; }
  function sub(a, b) { return [a[0] - b[0], a[1] - b[1], a[2] - b[2]]; }
  function cross(a, b) { return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]]; }
  function dot(a, b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
  function norm(a) { var l = Math.hypot(a[0], a[1], a[2]) || 1; return [a[0] / l, a[1] / l, a[2] / l]; }
  function clamp(x, a, b) { return Math.max(a, Math.min(b, x)); }
  function perspective(fy, asp, n, f) {
    var t = 1 / Math.tan(fy / 2), nf = 1 / (n - f);
    return [t / asp, 0, 0, 0, 0, t, 0, 0, 0, 0, (f + n) * nf, -1, 0, 0, 2 * f * n * nf, 0];
  }
  function lookAt(e, c, up) {
    var z = norm(sub(e, c)), x = norm(cross(up, z)), y = cross(z, x);
    return [x[0], y[0], z[0], 0, x[1], y[1], z[1], 0, x[2], y[2], z[2], 0, -dot(x, e), -dot(y, e), -dot(z, e), 1];
  }
  function mul(a, b) {
    var o = new Array(16);
    for (var c = 0; c < 4; c++) for (var r = 0; r < 4; r++)
      o[c * 4 + r] = a[r] * b[c * 4] + a[4 + r] * b[c * 4 + 1] + a[8 + r] * b[c * 4 + 2] + a[12 + r] * b[c * 4 + 3];
    return o;
  }
  function catmull(p0, p1, p2, p3, t) {
    var t2 = t * t, t3 = t2 * t;
    return 0.5 * (2 * p1 + (p2 - p0) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 + (3 * p1 - p0 - 3 * p2 + p3) * t3);
  }
  function smooth(t) { return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2; }
  function fmtLoss(x) { return x >= 10 ? x.toFixed(1) : x.toFixed(3); }
  function fmtInt(x) { return Math.round(x).toLocaleString("tr-TR"); }
  function fmtBig(x) { return x >= 1e9 ? (x / 1e9).toFixed(2) + " B" : x >= 1e6 ? (x / 1e6).toFixed(1) + " M" : x >= 1e3 ? (x / 1e3).toFixed(0) + " K" : String(x); }
  function fmtDur(s) { return s >= 3600 ? (s / 3600).toFixed(1) + " sa" : s >= 60 ? (s / 60).toFixed(1) + " dk" : Math.round(s) + " sn"; }

  // ------------------------------------------------------------------ WebGL
  var gl = canvas.getContext("webgl", { antialias: true, alpha: true, premultipliedAlpha: true });
  function fail() { var n = stage.querySelector(".nogl"); if (n) n.hidden = false; }
  if (!gl) { fail(); return; }
  var DERIV = !!gl.getExtension("OES_standard_derivatives");

  function compile(type, src) {
    var s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s));
    return s;
  }
  function program(vs, fs, attrs) {
    var p = gl.createProgram();
    gl.attachShader(p, compile(gl.VERTEX_SHADER, vs));
    gl.attachShader(p, compile(gl.FRAGMENT_SHADER, fs));
    attrs.forEach(function (a, i) { gl.bindAttribLocation(p, i, a); });
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p));
    var u = {}, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS);
    for (var i = 0; i < n; i++) { var inf = gl.getActiveUniform(p, i); u[inf.name.replace(/\[0\]$/, "")] = gl.getUniformLocation(p, inf.name); }
    return { p: p, u: u, n: attrs.length };
  }

  var SURF_VS = [
    "attribute vec3 aPA; attribute vec3 aNA; attribute float aHA;",
    "attribute vec3 aPB; attribute vec3 aNB; attribute float aHB;",
    "uniform mat4 uMVP; uniform float uMix;",
    "varying vec3 vN; varying float vH; varying vec3 vP;",
    "void main() {",
    "  vec3 p = mix(aPA, aPB, uMix);",
    "  vN = mix(aNA, aNB, uMix); vH = mix(aHA, aHB, uMix); vP = p;",
    "  gl_Position = uMVP * vec4(p, 1.0);",
    "}"].join("\n");
  var SURF_FS = [
    DERIV ? "#extension GL_OES_standard_derivatives : enable" : "",
    "precision highp float;",
    "varying vec3 vN; varying float vH; varying vec3 vP;",
    "uniform vec3 uEye; uniform vec3 uRamp[10]; uniform float uFloor; uniform float uZH; uniform float uLines;",
    "vec3 viridis(float t) {",
    "  t = clamp(t, 0.0, 1.0) * 9.0; vec3 c = uRamp[0];",
    "  for (int k = 0; k < 9; k++) { if (t >= float(k)) c = mix(uRamp[k], uRamp[k + 1], clamp(t - float(k), 0.0, 1.0)); }",
    "  return c;",
    "}",
    "void main() {",
    "  float skirt = step(1.5, vH); float h = vH - 2.0 * skirt;",          // h >= 2: kaide yüzleri
    "  vec3 n = normalize(vN); if (!gl_FrontFacing) n = -n;",
    "  vec3 V = normalize(uEye - vP);",
    "  vec3 L1 = normalize(vec3(-0.5, -0.65, 0.8));",                        // sıcak ana ışık
    "  vec3 L2 = normalize(vec3(0.75, 0.3, 0.4));",                          // soğuk dolgu
    "  float d1 = max(dot(n, L1), 0.0), d2 = max(dot(n, L2), 0.0);",
    "  float rim = pow(1.0 - max(dot(n, V), 0.0), 3.0);",
    "  float sp = pow(max(dot(n, normalize(L1 + V)), 0.0), 56.0);",
    "  vec3 base = viridis(h);",
    "  vec3 col = base * (0.28 + 0.85 * d1 * vec3(1.0, 0.95, 0.88) + 0.3 * d2 * vec3(0.78, 0.86, 1.0))",
    "           + rim * 0.18 * vec3(0.7, 0.82, 1.0) + sp * 0.16;",
    "  float t = h * 22.0, f = fract(t);",
    DERIV ? "  float w = fwidth(t); float line = 1.0 - smoothstep(0.0, 1.25 * w, min(f, 1.0 - f));"
          : "  float line = step(f, 0.04);",
    "  line *= step(0.02, h) * (1.0 - skirt) * uLines;",
    "  col = mix(col, vec3(0.95, 0.96, 1.0), line * 0.36);",
    "  float depth = clamp((vP.z - uFloor) / (uZH * 0.9), 0.0, 1.0);",       // kaide aşağı doğru kararır
    "  col = mix(col, base * mix(0.05, 0.55, depth) + rim * 0.05, skirt);",
    "  gl_FragColor = vec4(col, 1.0);",
    "}"].join("\n");
  var LINE_VS = [
    "attribute vec3 aP; attribute vec3 aQ; attribute vec2 aSI;",          // aSI: (taraf, nokta indeksi)
    "uniform mat4 uMVP; uniform vec2 uRes; uniform float uW;",
    "varying float vI;",
    "void main() {",
    "  vec4 a = uMVP * vec4(aP, 1.0), b = uMVP * vec4(aQ, 1.0);",
    "  vec2 sa = a.xy / a.w * uRes, sb = b.xy / b.w * uRes;",
    "  vec2 d = normalize(sb - sa + vec2(1e-6, 0.0));",
    "  a.xy += vec2(-d.y, d.x) * aSI.x * uW / uRes * a.w;",
    "  vI = aSI.y; gl_Position = a;",
    "}"].join("\n");
  var LINE_FS = [
    "precision mediump float; varying float vI; uniform vec4 uC; uniform float uCut;",
    "void main() { float k = vI <= uCut + 0.001 ? 1.0 : 0.22; gl_FragColor = vec4(uC.rgb * uC.a * k, uC.a * k); }"].join("\n");
  var DOT_VS = [
    "attribute vec3 aP; attribute vec2 aSI; attribute vec3 aC;",
    "uniform mat4 uMVP; uniform float uDpr; varying vec3 vC; varying float vI;",
    "void main() { gl_Position = uMVP * vec4(aP, 1.0); gl_PointSize = aSI.x * uDpr; vC = aC; vI = aSI.y; }"].join("\n");
  var DOT_FS = [
    "precision mediump float; varying vec3 vC; varying float vI; uniform float uA; uniform float uCut; uniform float uGlow;",
    "void main() {",
    "  vec2 c = gl_PointCoord * 2.0 - 1.0; float r = dot(c, c); if (r > 1.0) discard;",
    "  float k = vI <= uCut + 0.001 ? 1.0 : 0.25;",
    "  float a = mix(smoothstep(1.0, 0.72, r), exp(-r * 3.0), uGlow);",
    "  vec3 col = mix(vec3(0.06), vC, smoothstep(0.98, 0.6, r));",
    "  if (uGlow > 0.5) col = mix(vC, vec3(1.0), smoothstep(0.25, 0.0, r));",
    "  gl_FragColor = vec4(col * a * uA * k, a * uA * k);",
    "}"].join("\n");
  var GRID_VS = [
    "attribute vec3 aP; uniform mat4 uMVP; varying vec2 vXY;",
    "void main() { vXY = aP.xy; gl_Position = uMVP * vec4(aP, 1.0); }"].join("\n");
  var GRID_FS = [
    "precision mediump float; varying vec2 vXY; uniform float uA;",
    "void main() { float f = 1.0 - smoothstep(0.6, 3.2, length(vXY * vec2(0.8, 1.0))); gl_FragColor = vec4(vec3(0.62, 0.7, 0.85) * f * uA, f * uA); }"].join("\n");

  var P_SURF, P_LINE, P_DOT, P_GRID;
  try {
    P_SURF = program(SURF_VS, SURF_FS, ["aPA", "aNA", "aHA", "aPB", "aNB", "aHB"]);
    P_LINE = program(LINE_VS, LINE_FS, ["aP", "aQ", "aSI"]);
    P_DOT = program(DOT_VS, DOT_FS, ["aP", "aSI", "aC"]);
    P_GRID = program(GRID_VS, GRID_FS, ["aP"]);
  } catch (e) { console.error(e); fail(); return; }

  // ------------------------------------------------------------------ bir fazın yüzeyi
  function build(key, d) {
    var nA = d.a.length, nB = d.b.length, N = (nA - 1) * UP + 1, M = (nB - 1) * UP + 1;
    var G = d.loss.map(function (row) { return row.map(function (x) { return Math.log10(Math.max(x, 1e-6)); }); });
    var lo = Infinity, hi = -Infinity;
    G.forEach(function (row) { row.forEach(function (x) { lo = Math.min(lo, x); hi = Math.max(hi, x); }); });
    if (hi - lo < 1e-6) hi = lo + 1e-6;
    // Catmull-Rom: önce satırlar (yön 1), sonra sütunlar (yön 2); ölçülen aralığa kırpılır
    var R = G.map(function (row) {
      var o = new Float64Array(N);
      for (var q = 0; q < N; q++) {
        var u = q / UP, j = Math.min(Math.floor(u), nA - 2), t = u - j;
        o[q] = catmull(row[Math.max(j - 1, 0)], row[j], row[j + 1], row[Math.min(j + 2, nA - 1)], t);
      }
      return o;
    });
    var Hn = new Float32Array(N * M);
    for (var p = 0; p < M; p++) {
      var v = p / UP, i = Math.min(Math.floor(v), nB - 2), s = v - i;
      for (var q = 0; q < N; q++) {
        var val = catmull(R[Math.max(i - 1, 0)][q], R[i][q], R[i + 1][q], R[Math.min(i + 2, nB - 1)][q], s);
        Hn[p * N + q] = (clamp(val, lo, hi) - lo) / (hi - lo);
      }
    }
    // dünya koordinatları: yön 1 genişliği WIDTH; yön 2 kendi oranında ama 0.55..1 arasına sıkıştırılmış (ölçekli değil)
    var A0 = d.a[0], A1 = d.a[nA - 1], B0 = d.b[0], B1 = d.b[nB - 1];
    var depth = WIDTH * clamp((B1 - B0) / (A1 - A0), 0.55, 1.0);
    var kx = WIDTH / (A1 - A0), ky = depth / (B1 - B0);
    var cx = (A0 + A1) / 2, cy = (B0 + B1) / 2;
    function wx(a) { return (a - cx) * kx; }
    function wy(b) { return (b - cy) * ky; }
    function hAt(x, y) {      // dünya x, y'de normalize yükseklik (ızgara dışı: null)
      var fq = (x / kx + cx - A0) / (A1 - A0) * (N - 1), fp = (y / ky + cy - B0) / (B1 - B0) * (M - 1);
      if (fq < 0 || fp < 0 || fq > N - 1 || fp > M - 1) return null;
      var q0 = Math.min(Math.floor(fq), N - 2), p0 = Math.min(Math.floor(fp), M - 2), tq = fq - q0, tp = fp - p0;
      var h00 = Hn[p0 * N + q0], h01 = Hn[p0 * N + q0 + 1], h10 = Hn[(p0 + 1) * N + q0], h11 = Hn[(p0 + 1) * N + q0 + 1];
      return (h00 * (1 - tq) + h01 * tq) * (1 - tp) + (h10 * (1 - tq) + h11 * tq) * tp;
    }
    function pos(p, q) { return [wx(A0 + (A1 - A0) * q / (N - 1)), wy(B0 + (B1 - B0) * p / (M - 1)), ZH * Hn[p * N + q]]; }

    // perimetre (kaide için), saat yönünün tersine
    var per = [], k;
    for (k = 0; k < N - 1; k++) per.push([0, k, [0, -1, 0]]);
    for (k = 0; k < M - 1; k++) per.push([k, N - 1, [1, 0, 0]]);
    for (k = N - 1; k > 0; k--) per.push([M - 1, k, [0, 1, 0]]);
    for (k = M - 1; k > 0; k--) per.push([k, 0, [-1, 0, 0]]);

    var nv = N * M + per.length * 4;
    var data = new Float32Array(nv * 7), o = 0;
    for (p = 0; p < M; p++) for (q = 0; q < N; q++) {
      var P = pos(p, q);
      var dx = sub(pos(p, Math.min(q + 1, N - 1)), pos(p, Math.max(q - 1, 0)));
      var dy = sub(pos(Math.min(p + 1, M - 1), q), pos(Math.max(p - 1, 0), q));
      var n = norm(cross(dx, dy));
      if (n[2] < 0) n = [-n[0], -n[1], -n[2]];
      data.set([P[0], P[1], P[2], n[0], n[1], n[2], Hn[p * N + q]], o); o += 7;
    }
    // kaide: her perimetre kenarı için 4 köşe (üst-alt x 2), dışa bakan normal, h + 2 işareti
    per.forEach(function (e, idx) {
      var nxt = per[(idx + 1) % per.length];
      [e, nxt].forEach(function (pt) {
        var P = pos(pt[0], pt[1]), h = Hn[pt[0] * N + pt[1]];
        data.set([P[0], P[1], P[2], e[2][0], e[2][1], e[2][2], h + 2], o); o += 7;
        data.set([P[0], P[1], FLOOR, e[2][0], e[2][1], e[2][2], h + 2], o); o += 7;
      });
    });
    var vbo = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, vbo);
    gl.bufferData(gl.ARRAY_BUFFER, data, gl.STATIC_DRAW);

    var path = d.path.map(function (pt, i) {
      var x = wx(pt[0]), y = wy(pt[1]), h = hAt(x, y);
      if (h == null) h = (Math.log10(pt[4]) - lo) / (hi - lo);
      return { x: x, y: y, z: ZH * clamp(h, 0, 1) + 0.016, a: pt[0], b: pt[1], step: pt[2], own: pt[3], plane: pt[4], i: i };
    });
    var st = d.stats || {};
    var tps = st.steps ? st.tokens / st.steps : 1;
    return { key: key, d: d, N: N, M: M, per: per.length, vbo: vbo, lo: lo, hi: hi, hAt: hAt, path: path,
             kx: kx, ky: ky, cx: cx, cy: cy, extent: [WIDTH / 2, depth / 2], tps: tps };
  }

  function indices(N, M, nper) {
    var base = N * M, idx = new Uint16Array((N - 1) * (M - 1) * 6 + nper * 6), o = 0;
    for (var p = 0; p < M - 1; p++) for (var q = 0; q < N - 1; q++) {
      var a = p * N + q, b = a + 1, c = a + N, d = c + 1;
      idx[o++] = a; idx[o++] = b; idx[o++] = c; idx[o++] = b; idx[o++] = d; idx[o++] = c;
    }
    for (var e = 0; e < nper; e++) {
      var t0 = base + e * 4, b0 = t0 + 1, t1 = t0 + 2, b1 = t0 + 3;
      idx[o++] = t0; idx[o++] = b0; idx[o++] = t1; idx[o++] = t1; idx[o++] = b0; idx[o++] = b1;
    }
    var ibo = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, ibo);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, idx, gl.STATIC_DRAW);
    return { ibo: ibo, n: idx.length };
  }

  function gridBuffer() {
    var L = [], z = FLOOR - 0.002, R = 3.2, s = 0.2;
    for (var v = -R; v <= R + 1e-6; v += s) { L.push(v, -R, z, v, R, z, -R, v, z, R, v, z); }
    var b = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(L), gl.STATIC_DRAW);
    return { b: b, n: L.length / 3 };
  }

  // ------------------------------------------------------------------ durum
  var phases = {}, order = [], cur = null, from = null, mix = 1, morphT0 = 0, MORPH = 1200;
  var surfIdx = null, grid = null;
  var lineBuf = gl.createBuffer(), dotBuf = gl.createBuffer(), markBuf = gl.createBuffer(), lineN = 0, dotN = 0;
  var cam = { az: DEF.az, el: DEF.el, dist: DEF.dist, baseAz: DEF.az, baseEl: DEF.el };
  var vel = { az: 0, el: 0 }, dragging = false, pointers = {}, pinch0 = 0, dist0 = 0;
  var showPath = true, showGrid = true, pathAlpha = 1, lastInput = -1e9, sway = 0;
  var prog = 1, playing = false, playT0 = 0, playFrom = 0, PLAY_MS = 9000, hoverSnap = -1;
  var running = false, visible = true, raf = 0, dpr = 1, W = 1, H = 1, mvp = null, eye = [0, 0, 0], fovy = 0.5;
  var RAMP = [].concat.apply([], VIRIDIS.map(rgb));
  var TGT = [0, 0, ZH * 0.36];

  function pathBuffers(ph) {
    var P = ph.path, L = [], D = [];
    for (var i = 0; i < P.length - 1; i++) {
      var a = [P[i].x, P[i].y, P[i].z], b = [P[i + 1].x, P[i + 1].y, P[i + 1].z];
      [[a, b, 1, i], [a, b, -1, i], [b, a, -1, i + 1], [a, b, -1, i], [b, a, 1, i + 1], [b, a, -1, i + 1]].forEach(function (v) {
        L.push(v[0][0], v[0][1], v[0][2], v[1][0], v[1][1], v[1][2], v[2], v[3]);
      });
    }
    P.forEach(function (pt, i) {
      var first = i === 0, last = i === P.length - 1;
      var c = first ? [1, 1, 1] : last ? [1, 0.42, 0.17] : [1, 0.6, 0.32];
      D.push(pt.x, pt.y, pt.z, first || last ? 12 : 6.5, i, c[0], c[1], c[2]);
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(L), gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, dotBuf); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(D), gl.STATIC_DRAW);
    lineN = L.length / 8; dotN = D.length / 8;
  }

  // ilerleme (0..1) -> yol üzerinde sürekli nokta
  function pathAt(ph, t) {
    var P = ph.path, f = t * (P.length - 1), i = Math.min(Math.floor(f), P.length - 2), s = f - i;
    if (P.length < 2) return { x: P[0].x, y: P[0].y, z: P[0].z, f: 0 };
    var a = P[i], b = P[i + 1];
    var x = a.x + (b.x - a.x) * s, y = a.y + (b.y - a.y) * s, h = ph.hAt(x, y);
    var z = h == null ? a.z + (b.z - a.z) * s : ZH * h + 0.016;
    return { x: x, y: y, z: Math.max(z, a.z + (b.z - a.z) * s), f: f };
  }

  // ------------------------------------------------------------------ arayüz
  var hoverEl = $o("hover"), scrub = $o("scrub"), scrubOut = $o("scrubOut"), playBtn = $o("playBtn");
  var HINT = window.matchMedia("(pointer: coarse)").matches
    ? "Yana kaydırarak döndür · iki parmakla yakınlaştır"
    : "Sürükleyerek döndür · Ctrl/⌘ + tekerlek ile yakınlaştır · çift tık sıfırlar";

  function defaultLine() {
    if (!cur) return HINT;
    var s = cur.d.axis_share || [0, 0];
    return "Düzlem, ağırlık hareketinin <b>%" + Math.round(cur.d.plane_share * 100) + "</b>'ini yakalıyor (yön 1: %" +
      Math.round(s[0] * 100) + ", yön 2: %" + Math.round(s[1] * 100) + ") · " + HINT;
  }
  function setHover(html) { hoverEl.innerHTML = html || defaultLine(); }

  function snapIndex() { return Math.round(prog * (cur.path.length - 1)); }
  function updateScrubOut() {
    if (!cur) return;
    var i = snapIndex(), pt = cur.path[i];
    scrubOut.textContent = "adım " + fmtInt(pt.step) + " / " + fmtInt(cur.path[cur.path.length - 1].step) + " · kayıp " + fmtLoss(pt.own);
    scrub.value = prog;
    drawCurve();
  }

  function updateLegend() {
    var t = cur.d.title.split(": ");
    $o("phaseTitle").textContent = t[1] ? labelOf(cur.key) + " · " + t[1] : t[0];
    $o("scaleLo").textContent = fmtLoss(Math.pow(10, cur.lo));
    $o("scaleHi").textContent = fmtLoss(Math.pow(10, cur.hi));
    document.querySelectorAll("#phaseBtns button").forEach(function (b) { b.setAttribute("aria-pressed", b.dataset.phase === cur.key ? "true" : "false"); });
    setHover();
    // panel
    var st = cur.d.stats || {}, meta = DATA._meta || {};
    $o("panelTitle").textContent = cur.d.title;
    $o("panelLede").textContent = "Turuncu yol bu koşunun " + cur.path.length + " snapshot'ının düzleme izdüşümü. Beyaz nokta fazın başlangıcı, büyük turuncu nokta sonu.";
    var cards = [
      [fmtBig(st.n_params || meta.n_params || 0), "parametre"],
      [fmtInt(st.steps || 0), "adım"],
      [fmtBig(st.tokens || 0), "token"],
      [fmtInt(st.seq || 0), "bağlam uzunluğu"],
      [fmtDur(st.seconds || 0), "eğitim süresi"],
      [fmtLoss(cur.path[cur.path.length - 1].own), "son kayıp"],
    ];
    document.querySelectorAll(".gridN").forEach(function (el) { el.textContent = cur.d.a.length + " × " + cur.d.b.length; });
    $o("stats").innerHTML = cards.map(function (c) { return '<div class="stat"><b>' + c[0] + "</b><span>" + c[1] + "</span></div>"; }).join("");
    updateScrubOut();
  }

  function select(key) {
    var ph = phases[key];
    if (!ph || ph === cur) return;
    from = cur || ph; cur = ph;
    mix = from === cur ? 1 : 0; morphT0 = performance.now();
    pathAlpha = 0; prog = 1; playing = false; playBtn.textContent = "▶";
    pathBuffers(cur); updateLegend(); kick();
    document.dispatchEvent(new CustomEvent("hsyn:select", { detail: key }));
  }
  function reset() { cam.baseAz = DEF.az; cam.baseEl = DEF.el; cam.dist = DEF.dist; vel.az = vel.el = 0; sway = 0; lastInput = -1e9; kick(); }
  function togglePlay() {
    playing = !playing;
    if (playing) { if (prog >= 0.999) prog = 0; playFrom = prog; playT0 = performance.now(); }
    playBtn.textContent = playing ? "❚❚" : "▶";
    playBtn.setAttribute("aria-label", playing ? "Duraklat" : "Eğitimi oynat");
    kick();
  }

  $o("pathBtn").addEventListener("click", function (e) { showPath = !showPath; e.currentTarget.setAttribute("aria-pressed", String(showPath)); kick(); });
  $o("gridBtn").addEventListener("click", function (e) { showGrid = !showGrid; e.currentTarget.setAttribute("aria-pressed", String(showGrid)); kick(); });
  $o("zoomIn").addEventListener("click", function () { cam.dist = Math.max(1.5, cam.dist * 0.88); input(); kick(); });
  $o("zoomOut").addEventListener("click", function () { cam.dist = Math.min(7, cam.dist / 0.88); input(); kick(); });
  $o("resetBtn").addEventListener("click", reset);
  playBtn.addEventListener("click", togglePlay);
  scrub.addEventListener("input", function () { prog = +scrub.value; playing = false; playBtn.textContent = "▶"; updateScrubOut(); kick(); });

  // ------------------------------------------------------------------ kamera ve girdi
  function updateCamera(now) {
    var idle = now - lastInput > 4500 && !dragging && !reduce;
    if (!dragging) {
      cam.baseAz += vel.az; cam.baseEl += vel.el;
      vel.az *= 0.92; vel.el *= 0.92;
      if (Math.abs(vel.az) < 0.01) vel.az = 0;
      if (Math.abs(vel.el) < 0.01) vel.el = 0;
    }
    cam.baseEl = clamp(cam.baseEl, 8, 88);
    if (idle) sway += 1 / 60;
    cam.az = cam.baseAz + 11 * Math.sin(sway * 0.2);
    cam.el = clamp(cam.baseEl + 3 * Math.sin(sway * 0.13), 8, 88);
    var az = cam.az * Math.PI / 180, el = cam.el * Math.PI / 180;
    eye = [TGT[0] + cam.dist * Math.cos(el) * Math.cos(az), TGT[1] + cam.dist * Math.cos(el) * Math.sin(az), TGT[2] + cam.dist * Math.sin(el)];
    var asp = W / H;
    fovy = Math.max(30 * Math.PI / 180, 2 * Math.atan(Math.tan(54 * Math.PI / 360) / asp));
    mvp = mul(perspective(fovy, asp, 0.05, 60), lookAt(eye, TGT, [0, 0, 1]));
    return idle || vel.az !== 0 || vel.el !== 0;
  }
  function input() { lastInput = performance.now(); sway = 0; }

  canvas.addEventListener("pointerdown", function (e) {
    pointers[e.pointerId] = { x: e.clientX, y: e.clientY, t: performance.now() };
    var ids = Object.keys(pointers);
    if (ids.length === 2) { var p = ids.map(function (k) { return pointers[k]; }); pinch0 = Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y); dist0 = cam.dist; }
    dragging = true; vel.az = vel.el = 0; input();
    canvas.setPointerCapture(e.pointerId); stage.classList.add("grabbing"); kick();
  });
  canvas.addEventListener("pointermove", function (e) {
    var pt = pointers[e.pointerId];
    if (!pt) { pick(e); return; }
    var ids = Object.keys(pointers);
    if (ids.length === 2) {
      pt.x = e.clientX; pt.y = e.clientY;
      var p = ids.map(function (k) { return pointers[k]; }), d = Math.hypot(p[0].x - p[1].x, p[0].y - p[1].y);
      if (pinch0 > 0) cam.dist = clamp(dist0 * pinch0 / d, 1.5, 7);
    } else {
      var dx = e.clientX - pt.x, dy = e.clientY - pt.y, now = performance.now(), dt = Math.max(8, now - pt.t);
      pt.x = e.clientX; pt.y = e.clientY; pt.t = now;
      cam.baseAz -= dx * 0.3; cam.baseEl += dy * 0.22;
      vel.az = clamp(-dx * 0.3 * 16 / dt, -2.5, 2.5); vel.el = clamp(dy * 0.22 * 16 / dt, -1.5, 1.5);
    }
    input(); kick();
  });
  function up(e) {
    delete pointers[e.pointerId];
    if (!Object.keys(pointers).length) { dragging = false; stage.classList.remove("grabbing"); }
    pinch0 = 0; input(); kick();
  }
  canvas.addEventListener("pointerup", up);
  canvas.addEventListener("pointercancel", up);
  canvas.addEventListener("pointerleave", function () { if (!dragging && hoverSnap >= 0) { hoverSnap = -1; setHover(); kick(); } });
  canvas.addEventListener("dblclick", reset);
  canvas.addEventListener("wheel", function (e) {
    if (!(e.ctrlKey || e.metaKey)) return;   // düz kaydırma sayfayı kaydırmaya devam eder
    e.preventDefault();
    cam.dist = clamp(cam.dist * Math.exp(e.deltaY * 0.01), 1.5, 7); input(); kick();
  }, { passive: false });
  canvas.addEventListener("keydown", function (e) {
    var k = e.key, used = true;
    if (k === "ArrowLeft") cam.baseAz += 6;
    else if (k === "ArrowRight") cam.baseAz -= 6;
    else if (k === "ArrowUp") cam.baseEl += 4;
    else if (k === "ArrowDown") cam.baseEl -= 4;
    else if (k === "+" || k === "=") cam.dist = Math.max(1.5, cam.dist * 0.9);
    else if (k === "-") cam.dist = Math.min(7, cam.dist * 1.1);
    else if (k === " ") togglePlay();
    else if (k === "0" || k === "Home") reset();
    else used = false;
    if (used) { e.preventDefault(); input(); kick(); }
  });

  // fare altı: en yakın snapshot, yoksa yüzeye ışın yürütme
  function project(p) {
    var m = mvp, x = m[0] * p[0] + m[4] * p[1] + m[8] * p[2] + m[12], y = m[1] * p[0] + m[5] * p[1] + m[9] * p[2] + m[13];
    var w = m[3] * p[0] + m[7] * p[1] + m[11] * p[2] + m[15];
    return [(x / w * 0.5 + 0.5) * W, (1 - (y / w * 0.5 + 0.5)) * H, w];
  }
  function snapText(pt) {
    return "<b>Snapshot " + (pt.i + 1) + "</b> · adım " + fmtInt(pt.step) + " · kendi kaybı <b>" + fmtLoss(pt.own) +
      "</b> · düzlemdeki kayıp " + fmtLoss(pt.plane);
  }
  function pick(e) {
    if (!cur || mix < 1 || !mvp) return;
    var r = canvas.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, best = null, bd = 14;
    if (showPath) cur.path.forEach(function (pt) {
      var s = project([pt.x, pt.y, pt.z]), d = Math.hypot(s[0] - mx, s[1] - my);
      if (s[2] > 0 && d < bd) { bd = d; best = pt; }
    });
    if (best) { hoverSnap = best.i; setHover(snapText(best)); kick(); return; }
    if (hoverSnap >= 0) { hoverSnap = -1; kick(); }
    var f = norm(sub(TGT, eye)), rt = norm(cross(f, [0, 0, 1])), u = cross(rt, f);
    var asp = W / H, th = Math.tan(fovy / 2), nx = (mx / W) * 2 - 1, ny = 1 - (my / H) * 2;
    var dir = norm([0, 1, 2].map(function (k) { return f[k] + rt[k] * nx * th * asp + u[k] * ny * th; }));
    var hit = null;
    for (var t = 0.2; t < 14; t += 0.008) {
      var x = eye[0] + dir[0] * t, y = eye[1] + dir[1] * t, z = eye[2] + dir[2] * t, h = cur.hAt(x, y);
      if (h != null && z <= ZH * h) { hit = [x, y, h]; break; }
    }
    if (!hit) { setHover(); return; }
    var a = hit[0] / cur.kx + cur.cx, b = hit[1] / cur.ky + cur.cy, loss = Math.pow(10, cur.lo + hit[2] * (cur.hi - cur.lo));
    setHover("Kayıp <b>" + fmtLoss(loss) + "</b> · yön 1 boyunca " + a.toFixed(1) + ", yön 2 boyunca " + b.toFixed(1) +
      " (fazın başlangıcından L2 uzaklık; " + cur.d.a.length + " × " + cur.d.b.length + " ölçüm arası yumuşatılmış)");
  }

  // ------------------------------------------------------------------ çizim
  function bindSurface(ph, slot) {
    var b = slot * 3;
    gl.bindBuffer(gl.ARRAY_BUFFER, ph.vbo);
    gl.enableVertexAttribArray(b); gl.vertexAttribPointer(b, 3, gl.FLOAT, false, 28, 0);
    gl.enableVertexAttribArray(b + 1); gl.vertexAttribPointer(b + 1, 3, gl.FLOAT, false, 28, 12);
    gl.enableVertexAttribArray(b + 2); gl.vertexAttribPointer(b + 2, 1, gl.FLOAT, false, 28, 24);
  }
  function off() { for (var i = 0; i < 6; i++) gl.disableVertexAttribArray(i); }

  function draw(now) {
    var moving = updateCamera(now);
    if (mix < 1) { mix = Math.min(1, (now - morphT0) / MORPH); if (mix >= 1) from = cur; }
    if (playing) {
      prog = Math.min(1, playFrom + (now - playT0) / PLAY_MS);
      if (prog >= 1) { playing = false; playBtn.textContent = "▶"; }
      updateScrubOut();
    }
    var want = showPath && mix >= 1 ? 1 : 0;
    pathAlpha += (want - pathAlpha) * 0.12;
    if (Math.abs(want - pathAlpha) < 0.01) pathAlpha = want;

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    // zemin ızgarası
    if (showGrid) {
      off(); gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
      gl.useProgram(P_GRID.p);
      gl.bindBuffer(gl.ARRAY_BUFFER, grid.b);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 0, 0);
      gl.uniformMatrix4fv(P_GRID.u.uMVP, false, mvp);
      gl.uniform1f(P_GRID.u.uA, 0.16);
      gl.drawArrays(gl.LINES, 0, grid.n);
    }

    // yüzey + kaide
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.disable(gl.BLEND); gl.depthMask(true);
    off(); gl.useProgram(P_SURF.p);
    bindSurface(from, 0); bindSurface(cur, 1);
    gl.uniformMatrix4fv(P_SURF.u.uMVP, false, mvp);
    gl.uniform1f(P_SURF.u.uMix, smooth(mix));
    gl.uniform3fv(P_SURF.u.uEye, eye);
    gl.uniform3fv(P_SURF.u.uRamp, RAMP);
    gl.uniform1f(P_SURF.u.uFloor, FLOOR);
    gl.uniform1f(P_SURF.u.uZH, ZH);
    gl.uniform1f(P_SURF.u.uLines, 1);
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, surfIdx.ibo);
    gl.drawElements(gl.TRIANGLES, surfIdx.n, gl.UNSIGNED_SHORT, 0);

    if (pathAlpha > 0.01) {
      var cut = prog * (cur.path.length - 1);
      gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
      off(); gl.useProgram(P_LINE.p);
      gl.bindBuffer(gl.ARRAY_BUFFER, lineBuf);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
      gl.uniformMatrix4fv(P_LINE.u.uMVP, false, mvp);
      gl.uniform2f(P_LINE.u.uRes, canvas.width, canvas.height);
      gl.uniform1f(P_LINE.u.uW, 2.8 * dpr);
      gl.uniform1f(P_LINE.u.uCut, cut);
      gl.depthFunc(gl.GREATER);       // yüzeyin arkasında kalan kısım soluk
      gl.uniform4f(P_LINE.u.uC, 1, 0.42, 0.17, 0.2 * pathAlpha);
      gl.drawArrays(gl.TRIANGLES, 0, lineN);
      gl.depthFunc(gl.LEQUAL);
      gl.uniform4f(P_LINE.u.uC, 1, 0.42, 0.17, 0.95 * pathAlpha);
      gl.drawArrays(gl.TRIANGLES, 0, lineN);

      off(); gl.useProgram(P_DOT.p);
      gl.bindBuffer(gl.ARRAY_BUFFER, dotBuf);
      gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.enableVertexAttribArray(1); gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 32, 12);
      gl.enableVertexAttribArray(2); gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 32, 20);
      gl.uniformMatrix4fv(P_DOT.u.uMVP, false, mvp);
      gl.uniform1f(P_DOT.u.uDpr, dpr);
      gl.uniform1f(P_DOT.u.uCut, cut);
      gl.uniform1f(P_DOT.u.uGlow, 0);
      gl.depthFunc(gl.GREATER); gl.uniform1f(P_DOT.u.uA, 0.25 * pathAlpha); gl.drawArrays(gl.POINTS, 0, dotN);
      gl.depthFunc(gl.LEQUAL); gl.uniform1f(P_DOT.u.uA, pathAlpha); gl.drawArrays(gl.POINTS, 0, dotN);

      // etkin nokta: oynatma/kaydırma konumu ya da fare altındaki snapshot (parlayan top)
      var m = hoverSnap >= 0 ? cur.path[hoverSnap] : pathAt(cur, prog);
      var pulse = 1 + 0.12 * Math.sin(now / 260);
      gl.bindBuffer(gl.ARRAY_BUFFER, markBuf);
      gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([m.x, m.y, m.z + 0.01, 46 * pulse, 0, 1, 0.55, 0.25, m.x, m.y, m.z + 0.01, 13, 0, 1, 0.9, 0.75]), gl.DYNAMIC_DRAW);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.vertexAttribPointer(1, 2, gl.FLOAT, false, 32, 12);
      gl.vertexAttribPointer(2, 3, gl.FLOAT, false, 32, 20);
      gl.uniform1f(P_DOT.u.uCut, 1e9);
      gl.disable(gl.DEPTH_TEST);
      gl.uniform1f(P_DOT.u.uGlow, 1); gl.uniform1f(P_DOT.u.uA, 0.55 * pathAlpha); gl.drawArrays(gl.POINTS, 0, 1);
      gl.uniform1f(P_DOT.u.uGlow, 0); gl.uniform1f(P_DOT.u.uA, pathAlpha); gl.drawArrays(gl.POINTS, 1, 1);
      gl.enable(gl.DEPTH_TEST); gl.depthMask(true);
    }
    return moving || mix < 1 || dragging || playing || pathAlpha !== want || pathAlpha > 0.01;
  }

  function frame(now) { raf = 0; var again = draw(now); if (again && running) raf = requestAnimationFrame(frame); }
  function kick() { if (running && !raf) raf = requestAnimationFrame(frame); }
  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    var r = canvas.getBoundingClientRect();
    W = Math.max(1, r.width); H = Math.max(1, r.height);
    canvas.width = Math.round(W * dpr); canvas.height = Math.round(H * dpr);
    kick();
  }
  function setRunning() {
    var r = visible && !document.hidden;
    if (r === running) return;
    running = r;
    if (r) kick(); else if (raf) { cancelAnimationFrame(raf); raf = 0; }
  }

  // ------------------------------------------------------------------ eğitim eğrisi (2D canvas)
  var curveCv = $o("curve"), curveHover = -1;
  function drawCurve() {
    if (!cur || curveCv === NOOP) return;
    var ctx = curveCv.getContext("2d"), r = curveCv.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    curveCv.width = Math.round(r.width * d); curveCv.height = Math.round(r.height * d);
    ctx.setTransform(d, 0, 0, d, 0, 0);
    var w = r.width, h = r.height, padL = 44, padR = 12, padT = 10, padB = 26;
    ctx.clearRect(0, 0, w, h);
    var curve = cur.d.curve || [], P = cur.path, tps = cur.tps;
    var xs = curve.map(function (c) { return c[0]; }).concat(P.map(function (p) { return p.step * tps; }));
    var ys = curve.map(function (c) { return c[1]; }).concat(P.map(function (p) { return p.own; }));
    var x0 = Math.min.apply(null, xs), x1 = Math.max.apply(null, xs) || 1;
    var y0 = Math.log(Math.min.apply(null, ys) * 0.97), y1 = Math.log(Math.max.apply(null, ys) * 1.03);
    function X(v) { return padL + (v - x0) / (x1 - x0 || 1) * (w - padL - padR); }
    function Y(v) { return padT + (1 - (Math.log(v) - y0) / (y1 - y0 || 1)) * (h - padT - padB); }
    ctx.font = "11px 'IBM Plex Mono', monospace"; ctx.fillStyle = "rgba(243,239,230,.55)"; ctx.strokeStyle = "rgba(243,239,230,.08)";
    ctx.lineWidth = 1;
    for (var k = 0; k <= 4; k++) {
      var v = Math.exp(y0 + (y1 - y0) * k / 4), yy = Y(v);
      ctx.beginPath(); ctx.moveTo(padL, yy); ctx.lineTo(w - padR, yy); ctx.stroke();
      ctx.textAlign = "right"; ctx.fillText(v.toFixed(2), padL - 8, yy + 4);
    }
    ctx.textAlign = "center";
    var nt = w < 520 ? 2 : 4; for (k = 0; k <= nt; k++) { var xv = x0 + (x1 - x0) * k / nt; ctx.textAlign = k === 0 ? "left" : k === nt ? "right" : "center"; ctx.fillText(fmtBig(Math.round(xv)) + " tok", X(xv), h - 6); }
    ctx.strokeStyle = "rgba(243,239,230,.45)"; ctx.lineWidth = 1.4; ctx.beginPath();
    curve.forEach(function (c, i) { var px = X(c[0]), py = Y(c[1]); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
    ctx.stroke();
    var active = curveHover >= 0 ? curveHover : hoverSnap >= 0 ? hoverSnap : snapIndex();
    var ax = X(P[active].step * tps);
    ctx.strokeStyle = "rgba(255,106,43,.5)"; ctx.setLineDash([3, 4]); ctx.beginPath(); ctx.moveTo(ax, padT); ctx.lineTo(ax, h - padB); ctx.stroke(); ctx.setLineDash([]);
    P.forEach(function (p, i) {
      ctx.beginPath(); ctx.arc(X(p.step * tps), Y(p.own), i === active ? 5.5 : 3, 0, Math.PI * 2);
      ctx.fillStyle = i === active ? "#fff" : "#ff6a2b"; ctx.fill();
    });
  }
  curveCv.addEventListener("pointermove", function (e) {
    if (!cur) return;
    var r = curveCv.getBoundingClientRect(), mx = e.clientX - r.left, P = cur.path, best = 0, bd = Infinity;
    var x0 = 44, x1 = r.width - 12, s0 = (cur.d.curve && cur.d.curve.length ? Math.min(cur.d.curve[0][0], 0) : 0);
    var last = Math.max(P[P.length - 1].step * cur.tps, cur.d.curve && cur.d.curve.length ? cur.d.curve[cur.d.curve.length - 1][0] : 0);
    P.forEach(function (p, i) { var px = x0 + (p.step * cur.tps - s0) / (last - s0 || 1) * (x1 - x0), dd = Math.abs(px - mx); if (dd < bd) { bd = dd; best = i; } });
    curveHover = best; hoverSnap = best; setHover(snapText(P[best])); drawCurve(); kick();
  });
  curveCv.addEventListener("pointerleave", function () { curveHover = -1; hoverSnap = -1; setHover(); drawCurve(); kick(); });
  window.addEventListener("resize", drawCurve);

  // ------------------------------------------------------------------ başlat
  var DATA = null;
  function boot(all) {
    DATA = all;
    order = (all._meta && all._meta.order) || Object.keys(all).filter(function (k) { return k[0] !== "_"; });
    order.forEach(function (k) { if (all[k]) phases[k] = build(k, all[k]); });
    var first = phases[order[0]];
    if (!first) { fail(); return; }
    if (order.some(function (k) { return phases[k].N !== first.N || phases[k].M !== first.M; })) { console.warn("Fazların ızgara boyutu farklı"); }
    surfIdx = indices(first.N, first.M, first.per);
    grid = gridBuffer();
    $o("phaseBtns").innerHTML = order.map(function (k) { return '<button type="button" data-phase="' + k + '">' + shortOf(k) + "</button>"; }).join("");
    document.querySelectorAll("#phaseBtns button").forEach(function (b) { b.addEventListener("click", function () { select(b.dataset.phase); }); });
    var want = new URLSearchParams(location.search).get("faz");
    select(phases[want] ? want : order[0]);
    canvas.setAttribute("role", "img");
    canvas.setAttribute("aria-label", "hsyn.ai kayıp yüzeyi; ok tuşları döndürür, artı/eksi yakınlaştırır, boşluk oynatır, 0 sıfırlar.");
    resize();
    if ("ResizeObserver" in window) new ResizeObserver(resize).observe(canvas); else window.addEventListener("resize", resize);
    if ("IntersectionObserver" in window) new IntersectionObserver(function (es) { visible = es[0].isIntersecting; setRunning(); }).observe(stage);
    document.addEventListener("visibilitychange", setRunning);
    running = true;
    requestAnimationFrame(function (now) { draw(now); stage.classList.add("ready"); kick(); });
  }
  // dışarıdan seçim: window.hsynSelect("nope")
  window.hsynSelect = function (k) { select(k); };
  if (window[DATA_VAR]) boot(window[DATA_VAR]);
  else fetch(DATA_JSON).then(function (r) { if (!r.ok) throw new Error(r.status); return r.json(); }).then(boot).catch(fail);
})();
