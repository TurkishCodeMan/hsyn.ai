// hsyn.ai teknik bölümler: mimari, veri, eğitim kurulumu, WSD, fazlar, bağlam uzatma.
// Tüm sayılar data/landscapes.js içindeki _meta'dan (train.py ve landscape.py'nin yazdığı gerçek ayarlar) hesaplanır.
(function () {
  "use strict";
  function $(id) { return document.getElementById(id); }
  function nf(x, d) { return Number(x).toLocaleString("tr-TR", { maximumFractionDigits: d == null ? 0 : d, minimumFractionDigits: d || 0 }); }
  function big(x) { return x >= 1e9 ? nf(x / 1e9, 2) + " B" : x >= 1e6 ? nf(x / 1e6, 1) + " M" : x >= 1e3 ? nf(x / 1e3, 0) + " K" : nf(x); }
  function sci(x) { var e = Math.floor(Math.log10(x)), m = x / Math.pow(10, e); return (Math.abs(m - 1) < 1e-9 ? "" : nf(m, m % 1 ? 1 : 0) + "×") + "10<sup>" + e + "</sup>"; }
  function lrTxt(x) { var e = Math.floor(Math.log10(x)), m = x / Math.pow(10, e); return nf(m, m % 1 ? 1 : 0) + "e" + e; }
  function dur(s) { return s >= 3600 ? nf(s / 3600, 1) + " sa" : s >= 60 ? nf(s / 60, 1) + " dk" : nf(s) + " sn"; }
  function pct(x) { return "%" + nf(x * 100, x < 0.001 ? 2 : x < 0.1 ? 1 : 0); }
  function rows(el, list) { el.innerHTML = list.map(function (r) { return "<tr><th>" + r[0] + "</th><td>" + r[1] + "</td></tr>"; }).join(""); }
  function fill(key, html) { document.querySelectorAll('[data-fill="' + key + '"]').forEach(function (e) { e.innerHTML = html; }); }
  function hiDPI(cv) {
    var r = cv.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
    var c = cv.getContext("2d"); c.setTransform(d, 0, 0, d, 0, 0);
    return { c: c, w: r.width, h: r.height };
  }
  var INK = "rgba(243,239,230,", ACC = "#ff6a2b", ACC2 = "#ffb25c", MONO = "11px 'IBM Plex Mono', monospace";
  var LABEL = { base: "Base", long: "Long", instruct: "Instruct" };
  var DATA_LABEL = { stories: "TinyStories", instruct: "TinyStoriesInstruct" };

  function boot(D) {
    var M = D._meta || {};
    if (!M.config || !M.phases_cfg) return;
    var C = M.config, P = M.phases_cfg, O = M.opt || {}, order = M.order || ["base", "long", "instruct"];
    var hd = C.dim / C.heads, L = C.layers, d = C.dim;

    // ---------------------------------------------------------------- parametre sayımı
    var emb = C.vocab * d, attn = 4 * d * d, ffn = 3 * d * C.ffn, norms = 2 * d;
    var perLayer = attn + ffn + norms, total = emb + L * perLayer + d;
    var parts = [
      ["Embedding (paylaşımlı)", emb, "#31688e", C.vocab + " × " + d],
      ["Dikkat (QKV + O)", L * attn, "#35b779", L + " × 4·" + d + "²"],
      ["SwiGLU FFN", L * ffn, "#fde725", L + " × 3·" + d + "·" + C.ffn],
      ["RMSNorm", L * norms + d, "#b5de2b", (2 * L + 1) + " × " + d],
    ];

    // ---------------------------------------------------------------- mimari diyagramı (SVG)
    var bx = 92, bw = 216, cx = bx + bw / 2;
    function box(y, h, title, sub, cls) {
      return '<rect class="b ' + (cls || "") + '" x="' + bx + '" y="' + y + '" width="' + bw + '" height="' + h + '" rx="9"/>' +
        '<text class="t" x="' + cx + '" y="' + (y + (sub ? h / 2 - 3 : h / 2 + 4)) + '">' + title + "</text>" +
        (sub ? '<text class="s" x="' + cx + '" y="' + (y + h / 2 + 13) + '">' + sub + "</text>" : "");
    }
    function arrow(y1, y2) { return '<line class="a" x1="' + cx + '" y1="' + y1 + '" x2="' + cx + '" y2="' + (y2 - 4) + '" marker-end="url(#ah)"/>'; }
    function add(cy) { return '<circle class="add" cx="' + cx + '" cy="' + cy + '" r="11"/><text class="plus" x="' + cx + '" y="' + (cy + 5) + '">+</text>'; }
    function side(y, txt) { return '<text class="p" x="' + (bx + bw + 10) + '" y="' + y + '">' + txt + "</text>"; }
    function rail(yTop, yAdd) {
      return '<path class="r" d="M' + cx + " " + yTop + " H54 V" + yAdd + " H" + (cx - 15) + '" marker-end="url(#ah)"/>';
    }
    var svg = '<svg viewBox="0 0 400 560" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="hsyn.ai mimarisi">' +
      '<defs><marker id="ah" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse"><path d="M0 0 L10 5 L0 10 z" class="ahp"/></marker></defs>' +
      '<text class="s" x="' + cx + '" y="16">token kimlikleri · B × T</text>' + arrow(22, 34) +
      box(34, 40, "Embedding", nf(C.vocab) + " × " + d) + side(58, big(emb)) +
      arrow(74, 108) +
      '<rect class="grp" x="30" y="90" width="340" height="300" rx="14"/><text class="gl" x="358" y="110">× ' + L + "</text>" +
      box(108, 30, "RMSNorm") + arrow(138, 152) +
      box(152, 46, "Nedensel dikkat", C.heads + " baş × " + hd + " · RoPE") + side(179, big(attn)) +
      arrow(198, 214) + add(225) + rail(98, 225) +
      arrow(236, 252) + box(252, 30, "RMSNorm") + arrow(282, 296) +
      box(296, 46, "SwiGLU FFN", d + " → " + nf(C.ffn) + " → " + d) + side(323, big(ffn)) +
      arrow(342, 358) + add(369) + rail(244, 369) +
      arrow(380, 408) + box(408, 30, "RMSNorm") + arrow(438, 452) +
      box(452, 46, "Çıkış katmanı", "embedding ile ortak ağırlık", "tied") + side(479, "0 (ortak)") +
      arrow(498, 520) + '<text class="s" x="' + cx + '" y="540">softmax · ' + nf(C.vocab) + " token</text>" +
      '<text class="rl" x="40" y="320" transform="rotate(-90 40 320)">artık yol</text></svg>';
    $("archFig").innerHTML = svg;

    rows($("cfgTable"), [
      ["Katman", L],
      ["Gizli boyut (d)", d],
      ["Dikkat başı", C.heads + " × " + hd + " boyut"],
      ["FFN ara boyutu", nf(C.ffn) + " (SwiGLU, 3 matris)"],
      ["Sözlük", nf(C.vocab)],
      ["RoPE θ", nf(P.base.theta) + " → " + nf(P.long.theta) + " (Long)"],
      ["En uzun bağlam", nf(Math.max.apply(null, order.map(function (k) { return P[k].seq; }))) + " token"],
      ["Toplam parametre", "<b>" + nf(total) + "</b>" + (M.n_params && M.n_params !== total ? " (ölçülen " + nf(M.n_params) + ")" : "")],
    ]);
    $("paramBar").innerHTML = parts.map(function (p) {
      return '<span style="flex:' + p[1] + ";background:" + p[2] + '" title="' + p[0] + '"></span>';
    }).join("");
    rows($("paramTable"), parts.map(function (p) {
      return ['<i class="sw" style="background:' + p[2] + '"></i>' + p[0], nf(p[1]) + ' <small>' + pct(p[1] / total) + " · " + p[3] + "</small>"];
    }).concat([["Katman başına", nf(perLayer)]]));
    fill("ffnRule", d + " × 8/3 ≈ " + nf(Math.round(d * 8 / 3)) + " → " + nf(C.ffn));
    fill("tiedSave", big(emb) + " parametre, yani toplamın " + pct(emb / total) + "'si kadar");
    fill("initScaled", "0.02/√(2·" + L + ") ≈ " + nf(0.02 / Math.sqrt(2 * L), 4));

    // ---------------------------------------------------------------- veri ve tokenizer
    var Dm = M.data || {};
    var dtab = $("dataTable");
    dtab.innerHTML = "<thead><tr><th>Bölüm</th><th>Kaynak</th><th>Token</th></tr></thead><tbody>" + [
      ["Ön eğitim", "TinyStories · 420.000 hikâye", Dm.stories_train],
      ["Ön eğitim doğrulama", "TinyStories validation · 4.000", Dm.stories_val],
      ["Talimat", "TinyStoriesInstruct · 90.000", Dm.instruct_train],
      ["Talimat doğrulama", "TinyStoriesInstruct · 2.000", Dm.instruct_val],
    ].map(function (r) { return "<tr><td>" + r[0] + "</td><td>" + r[1] + "</td><td class='n'>" + (r[2] ? nf(r[2]) : "—") + "</td></tr>"; }).join("") + "</tbody>";
    rows($("tokTable"), [
      ["Tür", "Byte-level BPE (kendi eğittiğimiz)"],
      ["Sözlük", nf(Dm.vocab || C.vocab)],
      ["Özel token", "<code>&lt;|endoftext|&gt;</code> (id " + (Dm.eot != null ? Dm.eot : 0) + "), belge ayırıcı"],
      ["Eğitim verisi", "120.000 hikâye + 30.000 talimat örneği"],
      ["Saklama", "uint16 dizi, token başına 2 bayt, memmap ile okunur"],
    ]);
    var baseTok = D.base && D.base.stats ? D.base.stats.tokens : P.base.steps * P.base.seq * P.base.batch;
    if (Dm.stories_train) fill("epochFrac", pct(baseTok / Dm.stories_train) + " (" + big(baseTok) + " / " + big(Dm.stories_train) + ")");
    fill("gpt2Emb", big(50257 * d));

    // ---------------------------------------------------------------- optimizasyon
    var b = O.betas || [0.9, 0.95];
    rows($("optTable"), [
      ["Optimizer", (O.optimizer || "AdamW") + " (fused)"],
      ["β₁ / β₂", b[0] + " / " + b[1] + " <small>β₂ = 0.95: ani gradyan sıçramalarına daha hızlı uyum</small>"],
      ["Weight decay", O.weight_decay + " <small>yalnızca 2D matrisler (embedding dahil), norm ağırlıkları hariç</small>"],
      ["Gradyan kırpma", "toplam norm ≤ " + O.grad_clip],
      ["LR zamanlaması", (O.schedule || "WSD") + " <small>son LR = tepe × " + O.final_lr_frac + "</small>"],
      ["Hassasiyet", (O.precision || "bf16") + " <small>bf16'nın üs aralığı fp32 ile aynı, loss scaling gerekmez</small>"],
      ["Derleme", O.compile ? "torch.compile (statik şekiller)" : "kapalı"],
      ["Kayıp", "cross-entropy, logitler float32'de"],
      ["Adım başına token", nf(P.base.seq * P.base.batch) + " (her fazda aynı)"],
      ["Tohum", O.seed != null ? O.seed : 0],
    ]);
    fill("wd", "λ = " + O.weight_decay);
    fill("finalFrac", "%" + nf(O.final_lr_frac * 100));

    // ---------------------------------------------------------------- WSD grafikleri
    function lrAt(s, p) {
      var d0 = Math.floor(p.steps * (1 - p.decay));
      if (s < p.warmup) return p.lr * (s + 1) / p.warmup;
      if (s < d0) return p.lr;
      return p.lr * (1 - (1 - O.final_lr_frac) * (s - d0) / Math.max(1, p.steps - d0));
    }
    function cosAt(s, p) {
      if (s < p.warmup) return p.lr * (s + 1) / p.warmup;
      var t = (s - p.warmup) / Math.max(1, p.steps - p.warmup), f = O.final_lr_frac;
      return p.lr * (f + (1 - f) * 0.5 * (1 + Math.cos(Math.PI * t)));
    }
    var grid = $("wsdGrid");
    grid.innerHTML = order.map(function (k) {
      return '<figure class="chart sm"><figcaption class="cap"><b>' + LABEL[k] + "</b> tepe LR " + lrTxt(P[k].lr) +
        " · " + nf(P[k].steps) + ' adım</figcaption><canvas data-phase="' + k + '" height="190"></canvas></figure>';
    }).join("");
    function drawWSD() {
      grid.querySelectorAll("canvas").forEach(function (cv) {
        var k = cv.dataset.phase, p = P[k], g = hiDPI(cv), c = g.c, w = g.w, h = g.h;
        var l = 40, r = 40, t = 22, bt = 22, S = p.steps, d0 = Math.floor(S * (1 - p.decay));
        function X(s) { return l + s / S * (w - l - r); }
        function Y(v) { return t + (1 - v / (p.lr * 1.08)) * (h - t - bt); }
        c.clearRect(0, 0, w, h);
        // bölgeler
        [[0, p.warmup, "warmup"], [p.warmup, d0, "sabit"], [d0, S, "decay"]].forEach(function (z, i) {
          c.fillStyle = i === 2 ? "rgba(255,106,43,.08)" : i === 0 ? "rgba(255,178,92,.06)" : "rgba(255,255,255,.015)";
          c.fillRect(X(z[0]), t, X(z[1]) - X(z[0]), h - t - bt);
          c.fillStyle = INK + ".5)"; c.font = MONO; c.textAlign = "center";
          if (X(z[1]) - X(z[0]) > 34) c.fillText(z[2], (X(z[0]) + X(z[1])) / 2, t - 7);
        });
        c.strokeStyle = INK + ".1)"; c.lineWidth = 1;
        c.beginPath(); c.moveTo(l, h - bt); c.lineTo(w - r, h - bt); c.stroke();
        c.fillStyle = INK + ".5)"; c.textAlign = "right"; c.fillText(lrTxt(p.lr), l - 5, Y(p.lr) + 4); c.fillText("0", l - 5, h - bt + 4);
        c.textAlign = "center"; c.fillText("0", X(0), h - 6); c.fillText(nf(S), X(S) - 10, h - 6);
        // cosine (kesikli) ve WSD (turuncu)
        function line(fn, style, dash, wd) {
          c.strokeStyle = style; c.lineWidth = wd; c.setLineDash(dash); c.beginPath();
          for (var s = 0; s <= S; s += Math.max(1, Math.floor(S / 300))) { var x = X(s), y = Y(fn(s, p)); s ? c.lineTo(x, y) : c.moveTo(x, y); }
          c.stroke(); c.setLineDash([]);
        }
        line(cosAt, INK + ".35)", [4, 4], 1.2);
        line(lrAt, ACC, [], 2);
        // doğrulama kaybı (sağ eksen)
        var path = D[k] && D[k].path;
        if (path) {
          var ls = path.map(function (q) { return q[3]; }), lo = Math.min.apply(null, ls), hi = Math.max.apply(null, ls);
          var lo2 = Math.log(lo * 0.97), hi2 = Math.log(hi * 1.03);
          function Y2(v) { return t + (1 - (Math.log(v) - lo2) / (hi2 - lo2)) * (h - t - bt); }
          c.fillStyle = INK + ".85)";
          path.forEach(function (q) { c.beginPath(); c.arc(X(q[2]), Y2(q[3]), 2.4, 0, 6.29); c.fill(); });
          c.fillStyle = INK + ".5)"; c.textAlign = "left";
          c.fillText(nf(hi, 2), w - r + 5, Y2(hi) + 4); c.fillText(nf(lo, 2), w - r + 5, Y2(lo) + 4);
        }
      });
    }
    drawWSD();
    window.addEventListener("resize", drawWSD);
    if (D.base && D.base.path) {
      var bp = D.base.path, d0b = Math.floor(P.base.steps * (1 - P.base.decay));
      var atD = bp.reduce(function (a, q) { return Math.abs(q[2] - d0b) < Math.abs(a[2] - d0b) ? q : a; });
      var end = bp[bp.length - 1];
      fill("decayGain", "Base'de kayıp decay başında (adım " + nf(atD[2]) + ") <b>" + nf(atD[3], 3) + "</b> iken sonunda <b>" + nf(end[3], 3) +
        "</b>; son %" + nf(P.base.decay * 100) + "'lik dilim kaybın " + nf(atD[3] - end[3], 3) + " düşmesini sağladı.");
    }

    // ---------------------------------------------------------------- faz tablosu
    var tokTotal = order.reduce(function (a, k) { return a + (D[k] && D[k].stats ? D[k].stats.tokens : 0); }, 0);
    $("phaseStrip").innerHTML = order.map(function (k, i) {
      var tk = D[k] && D[k].stats ? D[k].stats.tokens : 0;
      return '<span style="flex:' + tk + '" class="ph' + i + '"><b>' + LABEL[k] + "</b>" + big(tk) + " token</span>";
    }).join("");
    var starts = { base: "Rastgele başlangıç", long: "Base'in son ağırlıkları", instruct: "Long'un son ağırlıkları" };
    var defs = [
      ["Başlangıç", function (k) { return starts[k] || "—"; }],
      ["Veri", function (k) { return DATA_LABEL[P[k].data] || P[k].data; }],
      ["Bağlam × batch", function (k) { return nf(P[k].seq) + " × " + P[k].batch; }],
      ["Adım başına token", function (k) { return nf(P[k].seq * P[k].batch); }],
      ["Adım", function (k) { return nf(P[k].steps); }],
      ["Toplam token", function (k) { return D[k] ? big(D[k].stats.tokens) : "—"; }],
      ["Tepe LR", function (k) { return lrTxt(P[k].lr); }],
      ["Warmup", function (k) { return nf(P[k].warmup) + " adım"; }],
      ["Decay başlangıcı", function (k) { return "adım " + nf(Math.floor(P[k].steps * (1 - P[k].decay))) + " (son %" + nf(P[k].decay * 100) + ")"; }],
      ["Son LR", function (k) { return lrTxt(P[k].lr * O.final_lr_frac); }],
      ["RoPE θ", function (k) { return nf(P[k].theta); }],
      ["Snapshot", function (k) { return nf(P[k].snaps + 1) + " (her " + nf(P[k].steps / P[k].snaps) + " adımda)"; }],
      ["Süre", function (k) { return D[k] ? dur(D[k].stats.seconds) : "—"; }],
      ["Hız", function (k) { return D[k] ? big(D[k].stats.tokens / D[k].stats.seconds) + " tok/sn" : "—"; }],
      ["Doğrulama kaybı", function (k) { var p = D[k] && D[k].path; return p ? nf(p[0][3], 3) + " → <b>" + nf(p[p.length - 1][3], 3) + "</b>" : "—"; }],
      ["Düzlem payı (PCA)", function (k) { return D[k] ? pct(D[k].plane_share) : "—"; }],
    ];
    $("phaseTable").innerHTML = "<thead><tr><th></th>" + order.map(function (k) { return "<th>" + LABEL[k] + "</th>"; }).join("") + "</tr></thead><tbody>" +
      defs.map(function (r) { return "<tr><th>" + r[0] + "</th>" + order.map(function (k) { return "<td>" + r[1](k) + "</td>"; }).join("") + "</tr>"; }).join("") +
      "</tbody><tfoot><tr><th>Toplam</th><td colspan='" + order.length + "'>" + big(tokTotal) + " token · " +
      dur(order.reduce(function (a, k) { return a + (D[k] ? D[k].stats.seconds : 0); }, 0)) + "</td></tr></tfoot>";

    // ---------------------------------------------------------------- bağlam uzatma + RoPE grafiği
    var T0 = P.base.seq, T1 = P.long.seq, th0 = P.base.theta, th1 = P.long.theta, pairs = hd / 2;
    fill("ctxFrom", nf(T0)); fill("ctxTo", nf(T1)); fill("thetaFrom", nf(th0)); fill("thetaTo", nf(th1));
    fill("hd", hd); fill("pairs", pairs);
    fill("longSteps", nf(P.long.steps)); fill("longLr", lrTxt(P.long.lr));
    if (D.long) {
      fill("longTok", big(D.long.stats.tokens));
      var lp = D.long.path; fill("longStart", nf(lp[0][3], 3)); fill("longEnd", nf(lp[lp.length - 1][3], 3));
    }
    function ang(i, th, T) { return (T - 1) * Math.pow(th, -2 * i / hd); }
    var series = [
      ["eğitim", th0, T0, INK + ".55)"],
      ["θ sabit", th0, T1, "#e5484d"],
      ["θ büyük", th1, T1, ACC],
    ];
    function outOfRange(th, T) {
      var n = 0;
      for (var i = 0; i < pairs; i++) { var a0 = ang(i, th0, T0); if (a0 < 2 * Math.PI && ang(i, th, T) > a0 * 1.0001) n++; }
      return n;
    }
    var nNaive = outOfRange(th0, T1), nOurs = outOfRange(th1, T1);
    fill("ropeCount", "θ değiştirilmeseydi " + nNaive + " çift eğitimde hiç görmediği açılara çıkacaktı; θ=" + nf(th1) + " ile bu sayı " + nOurs +
      ". Ama frekanslar değiştiği için aynı mesafe artık farklı bir açıya denk geliyor; kısa ince ayar modeli buna alıştırıyor.");
    function drawRope() {
      var cv = $("ropeChart"), g = hiDPI(cv), c = g.c, w = g.w, h = g.h, l = 46, r = 12, t = 14, bt = 30;
      var ys = []; series.forEach(function (s) { for (var i = 0; i < pairs; i++) ys.push(ang(i, s[1], s[2])); });
      var lo = Math.log10(Math.min.apply(null, ys)) - 0.2, hi = Math.log10(Math.max.apply(null, ys)) + 0.2;
      function X(i) { return l + i / (pairs - 1) * (w - l - r); }
      function Y(v) { return t + (1 - (Math.log10(v) - lo) / (hi - lo)) * (h - t - bt); }
      c.clearRect(0, 0, w, h); c.font = MONO;
      for (var e = Math.ceil(lo); e <= Math.floor(hi); e++) {
        c.strokeStyle = INK + ".07)"; c.beginPath(); c.moveTo(l, Y(Math.pow(10, e))); c.lineTo(w - r, Y(Math.pow(10, e))); c.stroke();
        c.fillStyle = INK + ".5)"; c.textAlign = "right"; c.fillText("1e" + e, l - 6, Y(Math.pow(10, e)) + 4);
      }
      c.strokeStyle = INK + ".45)"; c.setLineDash([5, 4]); c.beginPath(); c.moveTo(l, Y(2 * Math.PI)); c.lineTo(w - r, Y(2 * Math.PI)); c.stroke(); c.setLineDash([]);
      c.fillStyle = INK + ".6)"; c.textAlign = "left"; c.fillText("2π (tam tur)", l + 4, Y(2 * Math.PI) - 6);
      c.textAlign = "center"; c.fillStyle = INK + ".5)";
      [0, 8, 16, 24, pairs - 1].forEach(function (i) { c.fillText(i, X(i), h - 12); });
      c.fillText("boyut çifti i  (hızlı → yavaş)", (l + w - r) / 2, h - 0);
      series.forEach(function (s) {
        c.strokeStyle = s[3]; c.lineWidth = s[0] === "eğitim" ? 3 : 1.8; c.beginPath();
        for (var i = 0; i < pairs; i++) { var x = X(i), y = Y(ang(i, s[1], s[2])); i ? c.lineTo(x, y) : c.moveTo(x, y); }
        c.stroke();
      });
      var lx = w - r - 150, ly = t + 8;
      series.forEach(function (s, j) {
        c.fillStyle = s[3]; c.fillRect(lx, ly + j * 16 - 4, 14, 3);
        c.fillStyle = INK + ".75)"; c.textAlign = "left";
        c.fillText("θ=" + big(s[1]) + ", " + nf(s[2]) + " tok", lx + 20, ly + j * 16);
      });
    }
    drawRope();
    window.addEventListener("resize", drawRope);
  }

  if (window.HSYN_LANDSCAPES) boot(window.HSYN_LANDSCAPES);
  else fetch("data/landscapes.json").then(function (r) { return r.json(); }).then(boot).catch(function () {});
})();
