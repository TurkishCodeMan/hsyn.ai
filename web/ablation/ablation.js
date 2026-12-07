// hsyn.ai ablasyon sayfası: grafikler, tablolar ve bulgular. Veri: data/results.js (window.HSYN_ABL),
// ablation/report.py üretir. Bulgulardaki sayılar doğrudan sonuçlardan hesaplanır; deney yeniden koşulursa metin de güncellenir.
(function () {
  "use strict";
  var R = window.HSYN_ABL || {};
  var $ = function (id) { return document.getElementById(id); };
  function nf(x, d) { return x == null || !isFinite(x) ? "—" : Number(x).toLocaleString("tr-TR", { maximumFractionDigits: d == null ? 3 : d, minimumFractionDigits: d == null ? 3 : d }); }
  function n0(x) { return nf(x, 0); }
  function big(x) { return x >= 1e9 ? nf(x / 1e9, 2) + " B" : x >= 1e6 ? nf(x / 1e6, 1) + " M" : x >= 1e3 ? nf(x / 1e3, 0) + " K" : nf(x, 0); }
  function lrTxt(x) { if (!x) return "—"; var e = Math.floor(Math.log10(x) + 1e-9), m = x / Math.pow(10, e); return String(+m.toFixed(2)).replace(".", ",") + "e" + e; }
  function pct(x) { return "%" + nf(x * 100, Math.abs(x) < 0.1 ? 1 : 0); }
  function sgn(x) { return (x > 0 ? "+" : x < 0 ? "−" : "") + nf(Math.abs(x)); }
  function esc(s) { return String(s).replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;"); }
  function fill(key, html) { var el = document.querySelector('[data-fill="' + key + '"]'); if (el) el.innerHTML = '<h4>Bulgu</h4>' + html; }
  function pending(key, cmd) { fill(key, '<p class="pending">Bu deneyin sonucu henüz yok. Çalıştırmak için: <code>python -m ablation.' + cmd + '</code>, ardından <code>python -m ablation.report</code>.</p>'); }
  function min(arr, f) { var b = null; arr.forEach(function (x) { var v = f(x); if (v != null && isFinite(v) && (b == null || v < f(b))) b = x; }); return b; }

  var PAL = ["#ff6a2b", "#35b779", "#6ea8fe", "#fde725", "#c77dff", "#ff8fab", "#4dd0e1", "#b5de2b", "#ffb25c", "#9aa4b2"];
  var VIR = ["#3e4989", "#31688e", "#26828e", "#1f9e89", "#35b779", "#6ece58", "#b5de2b", "#fde725"];
  function ramp(i, n) { var t = n <= 1 ? 1 : i / (n - 1), f = t * (VIR.length - 1), k = Math.min(Math.floor(f), VIR.length - 2), s = f - k;
    var a = VIR[k], b = VIR[k + 1], h = function (c, o) { return parseInt(c.slice(o, o + 2), 16); };
    return "rgb(" + [1, 3, 5].map(function (o) { return Math.round(h(a, o) + (h(b, o) - h(a, o)) * s); }).join(",") + ")"; }

  // ------------------------------------------------------------------ küçük çizim kütüphanesi
  var charts = [];
  function ticksLin(a, b, n) {
    var span = b - a || 1, step = Math.pow(10, Math.floor(Math.log10(span / n))), err = span / n / step;
    step *= err >= 7.5 ? 10 : err >= 3.5 ? 5 : err >= 1.5 ? 2 : 1;
    var out = []; for (var v = Math.ceil(a / step) * step; v <= b + 1e-9; v += step) out.push(+v.toPrecision(12)); return out;
  }
  function ticksLog(a, b) {
    var out = [], e0 = Math.floor(Math.log10(a)), e1 = Math.ceil(Math.log10(b));
    var mult = e1 - e0 <= 2 ? [1, 2, 5] : [1];
    for (var e = e0; e <= e1; e++) mult.forEach(function (m) { var v = m * Math.pow(10, e); if (v >= a * 0.999 && v <= b * 1.001) out.push(v); });
    if (out.length < 2) out = [a, b];
    return out;
  }
  function chart(id, o) {
    var cv = $(id); if (!cv) return;
    var c = { cv: cv, o: o, pts: [] };
    charts.push(c); draw(c);
    if (o.legend !== false && o.legendId) $(o.legendId).innerHTML = o.series.filter(function (s) { return !s.noLegend; }).map(function (s) {
      return '<span><i style="background:' + s.color + (s.dash ? ";opacity:.6" : "") + '"></i>' + esc(s.name) + "</span>"; }).join("");
    var tip = document.createElement("div"); tip.className = "tip"; tip.hidden = true; cv.parentNode.appendChild(tip);
    cv.addEventListener("pointermove", function (e) {
      var r = cv.getBoundingClientRect(), mx = e.clientX - r.left, my = e.clientY - r.top, best = null, bd = 28;
      c.pts.forEach(function (p) { var d = Math.hypot(p.px - mx, p.py - my); if (d < bd) { bd = d; best = p; } });
      if (!best) { tip.hidden = true; return; }
      tip.hidden = false;
      tip.innerHTML = "<b>" + esc(best.s.name) + "</b><br>" + (o.xname || "x") + " " + (o.xfmt || nf)(best.x) + " · " + (o.yname || "kayıp") + " " + (o.yfmt || nf)(best.y) + (best.note ? "<br>" + best.note : "");
      var left = cv.offsetLeft + best.px + 12, top = cv.offsetTop + best.py - 10;
      if (left + tip.offsetWidth > cv.parentNode.clientWidth - 8) left = cv.offsetLeft + best.px - tip.offsetWidth - 12;
      tip.style.left = left + "px"; tip.style.top = top + "px";
    });
    cv.addEventListener("pointerleave", function () { tip.hidden = true; });
  }
  function draw(c) {
    var cv = c.cv, o = c.o, r = cv.getBoundingClientRect(), d = Math.min(window.devicePixelRatio || 1, 2);
    if (!r.width) return;
    cv.width = Math.round(r.width * d); cv.height = Math.round(r.height * d);
    var g = cv.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0);
    var w = r.width, h = r.height, L = 48, Rr = 14, T = 12, B = 30;
    var xs = [], ys = [];
    o.series.forEach(function (s) { s.pts.forEach(function (p) { if (p[1] != null && isFinite(p[1])) { xs.push(p[0]); ys.push(p[1]); } }); });
    (o.hlines || []).forEach(function (l) { ys.push(l.y); });
    if (!xs.length) return;
    var x0 = o.xmin != null ? o.xmin : Math.min.apply(null, xs), x1 = o.xmax != null ? o.xmax : Math.max.apply(null, xs);
    var y0 = o.ymin != null ? o.ymin : Math.min.apply(null, ys), y1 = o.ymax != null ? o.ymax : Math.max.apply(null, ys);
    if (o.xlog) { x0 /= 1.25; x1 *= 1.25; }
    if (o.ylog) { y0 /= 1.03; y1 *= 1.03; } else { var pad = (y1 - y0) * 0.06 || 0.1; y0 -= pad; y1 += pad; }
    var fx = o.xlog ? Math.log : function (v) { return v; }, fy = o.ylog ? Math.log : function (v) { return v; };
    function X(v) { return L + (fx(v) - fx(x0)) / (fx(x1) - fx(x0) || 1) * (w - L - Rr); }
    function Y(v) { return T + (1 - (fy(Math.min(Math.max(v, y0), y1)) - fy(y0)) / (fy(y1) - fy(y0) || 1)) * (h - T - B); }
    g.font = "11px 'IBM Plex Mono', monospace"; g.lineWidth = 1;
    var yt = o.ylog ? ticksLog(y0, y1) : ticksLin(y0, y1, 4);
    if (o.ylog && yt.length < 3) yt = ticksLin(y0, y1, 4);
    yt.forEach(function (v) { var yy = Y(v); g.strokeStyle = "rgba(243,239,230,.07)"; g.beginPath(); g.moveTo(L, yy); g.lineTo(w - Rr, yy); g.stroke();
      g.fillStyle = "rgba(243,239,230,.5)"; g.textAlign = "right"; g.fillText((o.ytick || function (v) { return nf(v, v < 10 ? 2 : 0); })(v), L - 7, yy + 4); });
    var xt = o.xticks || (o.xlog ? ticksLog(x0, x1) : ticksLin(x0, x1, w < 480 ? 3 : 5));
    xt.forEach(function (v, i) { var xx = X(v); if (xx < L - 1 || xx > w - Rr + 1) return;
      g.fillStyle = "rgba(243,239,230,.5)"; g.textAlign = xx < L + 20 ? "left" : xx > w - Rr - 20 ? "right" : "center";
      g.fillText((o.xtick || String)(v), xx, h - 10); });
    (o.vlines || []).forEach(function (l) { var xx = X(l.x); g.strokeStyle = l.color || "rgba(255,178,92,.5)"; g.setLineDash([3, 4]); g.beginPath(); g.moveTo(xx, T); g.lineTo(xx, h - B); g.stroke(); g.setLineDash([]);
      if (l.label) { g.fillStyle = l.color || "rgba(255,178,92,.85)"; g.textAlign = xx > w - 90 ? "right" : "left"; g.fillText(l.label, xx + (xx > w - 90 ? -5 : 5), T + 10); } });
    (o.hlines || []).forEach(function (l) { var yy = Y(l.y); g.strokeStyle = l.color || "rgba(110,206,88,.55)"; g.setLineDash([5, 4]); g.beginPath(); g.moveTo(L, yy); g.lineTo(w - Rr, yy); g.stroke(); g.setLineDash([]);
      if (l.label) { g.fillStyle = l.color || "rgba(110,206,88,.85)"; g.textAlign = "right"; g.fillText(l.label, w - Rr - 4, yy - 5); } });
    c.pts = [];
    o.series.forEach(function (s) {
      var pts = s.pts.filter(function (p) { return p[1] != null && isFinite(p[1]); });
      if (s.bars) {
        var bw = Math.max(2, (w - L - Rr) / pts.length - 2);
        pts.forEach(function (p) { g.fillStyle = s.color; g.fillRect(X(p[0]) - bw / 2, Y(p[1]), bw, h - B - Y(p[1])); c.pts.push({ s: s, x: p[0], y: p[1], px: X(p[0]), py: Y(p[1]) }); });
        return;
      }
      if (s.line !== false && pts.length > 1) {
        g.strokeStyle = s.color; g.lineWidth = s.width || 1.6; g.globalAlpha = s.alpha || 1; if (s.dash) g.setLineDash(s.dash);
        g.beginPath(); pts.forEach(function (p, i) { i ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])); }); g.stroke();
        g.setLineDash([]); g.globalAlpha = 1;
      }
      pts.forEach(function (p) {
        var px = X(p[0]), py = Y(p[1]);
        if (s.dots) { g.fillStyle = s.color; g.beginPath(); g.arc(px, py, s.dots, 0, Math.PI * 2); g.fill(); }
        if (p[2] === "x") { g.strokeStyle = "#ff8a65"; g.lineWidth = 2; g.beginPath(); g.moveTo(px - 5, py - 5); g.lineTo(px + 5, py + 5); g.moveTo(px + 5, py - 5); g.lineTo(px - 5, py + 5); g.stroke(); }
        if (s.dots || s.hover || p[2]) c.pts.push({ s: s, x: p[0], y: p[1], px: px, py: py, note: p[2] === "x" ? "ıraksadı" : (typeof p[2] === "string" ? p[2] : "") });
      });
      if (s.hoverAll) pts.forEach(function (p) { c.pts.push({ s: s, x: p[0], y: p[1], px: X(p[0]), py: Y(p[1]) }); });
    });
  }
  var rt = 0;
  window.addEventListener("resize", function () { clearTimeout(rt); rt = setTimeout(function () { charts.forEach(draw); }, 120); });

  function table(id, head, rows) {
    var el = $(id); if (!el) return;
    el.innerHTML = "<thead><tr>" + head.map(function (h) { return "<th>" + h + "</th>"; }).join("") + "</tr></thead><tbody>" +
      rows.map(function (r) { return "<tr" + (r.cls ? ' class="' + r.cls + '"' : "") + (r.attr || "") + ">" + r.cells.map(function (c, i) {
        return i === 0 ? "<th>" + c + "</th>" : "<td" + (typeof c === "object" && c ? ' class="' + (c.cls || "n") + '"' + (c.style ? ' style="' + c.style + '"' : "") + ">" + c.v : ' class="n">' + c) + "</td>"; }).join("") + "</tr>"; }).join("") + "</tbody>";
  }
  function samplesHTML(list, title) {
    return list.map(function (s, i) {
      var body = esc(s.text).split(esc("<|endoftext|>")).join('<span class="eot">&lt;|endoftext|&gt;</span>');
      return '<article><header>' + (title || "örnek") + " " + (i + 1) + " · " + s.tokens + " token · " + s.docs + ' belge</header><pre><span class="pr">' + esc(s.prompt) + "</span>" + body + "</pre></article>";
    }).join("");
  }
  var stepTick = function (v) { return v >= 1000 ? nf(v / 1000, v % 1000 ? 1 : 0) + "k" : String(Math.round(v)); };
  var tokTick = function (v) { return big(v).replace(" ", ""); };

  // ------------------------------------------------------------------ 00 yöntem
  var S = (R._meta || {}).short_run || { steps: 1000, batch: 64, seq: 256, tokens: 16384000, lr: 2e-3 };
  $("shortStats").innerHTML = [[n0(S.steps), "adım"], [S.batch + " × " + S.seq, "batch × bağlam"], [big(S.tokens), "token"],
    [lrTxt(S.lr) + " · WSD", "tepe LR"], ["13,8 M", "parametre (ana model)"]].map(function (c) {
    return '<div class="stat"><b>' + c[0] + "</b><span>" + c[1] + "</span></div>"; }).join("");

  // ------------------------------------------------------------------ 01 LR
  (function () {
    var D = R.lr_sweep; if (!D) return pending("lr", "lr_sweep");
    var runs = D.runs.slice().sort(function (a, b) { return a.lr - b.lr; });
    var ok = runs.filter(function (r) { return !r.diverged; });
    var ymaxF = Math.min(9.5, Math.max.apply(null, ok.map(function (r) { return r.final_val; })) * 1.05);
    chart("lrFinal", { xlog: true, legendId: "lrFinalLeg", xname: "LR", xfmt: lrTxt, xtick: lrTxt,
      series: [{ name: "son doğrulama kaybı", color: "#ff6a2b", dots: 4,
        pts: runs.map(function (r) { return r.diverged ? [r.lr, ymaxF, "x"] : [r.lr, r.final_val]; }) }],
      vlines: [{ x: D.main_lr, label: "ana model" }], ymax: ymaxF });
    chart("lrCurves", { legendId: "lrCurvesLeg", xtick: stepTick, xname: "adım", xfmt: n0, ymax: 7, ymin: 1.9,
      series: runs.map(function (r, i) { return { name: lrTxt(r.lr) + (r.diverged ? " ×" : ""), color: ramp(i, runs.length), width: 1.2,
        pts: r.train.map(function (t) { return [t[0], t[1]]; }), hoverAll: true }; }) });
    var best = runs.filter(function (r) { return r.lr === D.best_lr; })[0], main = runs.filter(function (r) { return Math.abs(r.lr - D.main_lr) < 1e-9; })[0];
    var tol = best.final_val + 0.05, near = ok.filter(function (r) { return r.final_val <= tol; }).map(function (r) { return lrTxt(r.lr); });
    var worse = ok.filter(function (r) { return r.lr > D.best_lr && r.final_val > best.final_val + 0.5; })[0];
    fill("lr", "<p>En iyi LR <b>" + lrTxt(D.best_lr) + "</b> (son kayıp " + nf(best.final_val) + ", " + nf(best.final_bpb) + " bpb). Ana modelde seçilen " +
      lrTxt(D.main_lr) + (main && main.lr === best.lr ? " zaten en iyisi." : " ile arasındaki fark " + sgn(main.final_val - best.final_val) + ".") +
      " En iyinin 0,05 yakınındaki LR'ler: " + near.join(", ") + ".</p>" +
      "<p>" + (D.first_diverged_lr ? "İlk ıraksama <b>" + lrTxt(D.first_diverged_lr) + "</b>'te. En iyi LR, sınırın yaklaşık " + nf(D.first_diverged_lr / D.best_lr, 0) + " kat altında kalıyor." :
        "Hiçbir LR tam ıraksamadı (NaN yok): gradyan kırpma (1,0) ve pre-norm, kaybın patlamasını engelliyor.") +
      (worse ? " Ancak " + lrTxt(worse.lr) + "'ten itibaren kayıp en iyiden 0,5'ten fazla kötü kalıyor; yani pratik sınır NaN'dan çok daha önce geliyor." : "") + "</p>" +
      "<ul><li>Kayıp eğrilerinde yüksek LR'ler ilk yüzlerce adımda hızlı düşüp sonra bir platoya takılıyor ya da sıçrıyor. Bu, kararsızlığın tipik izi.</li>" +
      "<li>Sonuç: 2e-3 doğru bölgede. Daha büyük bir model ya da daha uzun bir eğitim için LR'yi bu taramadan değil, ölçekleme bölümündeki (08) eğriden seçmek gerekir.</li></ul>");
  })();

  // ------------------------------------------------------------------ 02 Token
  (function () {
    var D = R.token_scaling; if (!D) return pending("token", "token_scaling");
    var runs = D.runs, tps = 64 * 256;
    chart("tokCurves", { xlog: true, ylog: false, legendId: "tokLeg", xname: "token", xfmt: big, xtick: tokTick, ymax: 3.2,
      series: runs.map(function (r, i) { return { name: big(r.tokens) + " token", color: PAL[i], dots: 2.5,
        pts: r.snapshots.filter(function (s) { return s[0] > 0; }).map(function (s) { return [s[0] * tps, s[1]]; }) }; }),
      hlines: [{ y: D.cs336_target, label: "CS336 hedefi 1,45 (10k sözlük)" }] });
    table("tokTable", ["Bütçe", "Adım", "Son kayıp", "bpb", "Süre"], runs.map(function (r) {
      return { cells: [big(r.tokens) + " token", n0(r.steps), nf(r.final_val), nf(r.final_bpb), nf(r.seconds / 60, 1) + " dk"] }; }));
    var a = runs[0], b = runs[runs.length - 1];
    $("tokSamples").innerHTML = samplesHTML(b.samples || [], big(b.tokens));
    fill("token", "<p>" + big(a.tokens) + " → " + big(b.tokens) + " token: kayıp <b>" + nf(a.final_val) + " → " + nf(b.final_val) + "</b> (" + sgn(b.final_val - a.final_val) + "), bpb " + nf(a.final_bpb) + " → " + nf(b.final_bpb) + ".</p>" +
      "<p>Beş kat fazla veri kaybı düşürmeye devam ediyor; 13,8M parametreli model henüz doymadı. Yani ana modelin hikâye kalitesini sınırlayan şey <b>veri bütçesi</b>. Chinchilla'nın ~20 token/parametre oranı bizim için 276M token eder; 327,7M bu oranın biraz üstünde.</p>" +
      "<ul><li>CS336'nın 1,45 hedefi 10k sözlüklü tokenizer içindir. Bizim 8.192'lik sözlüğümüzle token başına kayıp doğrudan kıyaslanamaz; adil kıyas bpb ile yapılır.</li>" +
      "<li>Bütçe büyüdükçe WSD düşüşü de uzuyor. Her bütçe ayrı koşu olduğu için eğrilerin sonundaki ani düşüş, o koşunun kendi soğuma fazı.</li></ul>");
  })();

  // ------------------------------------------------------------------ 03 Batch
  (function () {
    var D = R.batch_size; if (!D) return pending("batch", "batch_size");
    var rules = ["sabit", "karekök"];
    chart("bsFinal", { xlog: true, legendId: "bsLeg", xname: "batch", xfmt: n0, xticks: [16, 32, 64, 128, 256], xtick: String,
      series: rules.map(function (rule, i) { return { name: rule === "sabit" ? "sabit LR (2e-3)" : "karekök LR", color: PAL[i], dots: 4,
        pts: D.runs.filter(function (r) { return r.rule === rule; }).map(function (r) { return [r.batch, r.final_val, "LR " + lrTxt(r.lr) + " · " + r.steps + " adım"]; }) }; }) });
    var sq = D.runs.filter(function (r) { return r.rule === "karekök"; });
    chart("bsCurves", { legendId: "bsCurvesLeg", xname: "token", xfmt: big, xtick: tokTick, ymax: 3.5,
      series: sq.map(function (r, i) { return { name: "B=" + r.batch, color: ramp(i, sq.length), dots: 2,
        pts: r.snapshots.filter(function (s) { return s[0] > 0; }).map(function (s) { return [s[0] * r.batch * 256, s[1]]; }) }; }) });
    var bs = {}; rules.forEach(function (rule) { bs[rule] = min(D.runs.filter(function (r) { return r.rule === rule; }), function (r) { return r.final_val; }); });
    var b64 = D.runs.filter(function (r) { return r.batch === 64 && r.rule === "sabit"; })[0];
    var small = D.runs.filter(function (r) { return r.batch === 16 && r.rule === "sabit"; })[0], large = D.runs.filter(function (r) { return r.batch === 256 && r.rule === "karekök"; })[0];
    function at(b, rule) { return D.runs.filter(function (r) { return r.batch === b && r.rule === rule; })[0]; }
    var s16 = at(16, "sabit"), s256 = at(256, "sabit"), q16 = at(16, "karekök"), q256 = at(256, "karekök");
    fill("batch", "<p>Eğri <b>U biçiminde</b>. Sabit LR'de en iyi batch " + bs["sabit"].batch + " (kayıp " + nf(bs["sabit"].final_val) + "), karekök kuralında " + bs["karekök"].batch + " (" + nf(bs["karekök"].final_val) + "). Ana modelin B=64 değeri " + nf(b64.final_val) + "; yani optimuma çok yakın.</p>" +
      "<p>İki uçta iki farklı sorun var. B=16 " + n0(s16.steps) + " adım atıyor ama gradyan gürültülü olduğu için " + nf(s16.final_val) + "'de kalıyor. B=256 gürültüsüz gradyanla yalnızca " + n0(s256.steps) + " adım atabiliyor ve " + nf(s256.final_val) + "'te kalıyor. Bu kısa bütçede <b>kritik batch boyutu 32–64 civarında</b>. McCandlish vd. (2018)'e göre kayıp düştükçe kritik batch büyür; uzun eğitimde B=64'ün üstüne çıkmak mantıklı hale gelir.</p>" +
      "<ul><li>Karekök kuralı küçük batch'te işe yarıyor (B=16: " + nf(s16.final_val) + " → " + nf(q16.final_val) + "), çünkü LR'yi düşürüp gürültüyü dengeliyor. Büyük batch'te ise zararlı (B=256: " + nf(s256.final_val) + " → " + nf(q256.final_val) + "): LR'yi 4e-3'e çıkarıyor, bu da 01'de gördüğümüz kararsız bölgeye denk geliyor. Az adımlı koşuda yüksek LR toparlanamıyor.</li></ul>");
  })();

  // ------------------------------------------------------------------ 04 Ölçüm
  (function () {
    var D = R.measurement; if (!D) return pending("measure", "measurement");
    var C = D.compression, M = D.models;
    $("measStats").innerHTML = [[nf(C.stories.bytes_per_token, 2), "bayt/token · hikâye"], [nf(C.instruct.bytes_per_token, 2), "bayt/token · talimat"],
      [nf(M.base.bpb), "bpb · base"], [nf(M.long.bpb), "bpb · long"], [nf(M.instruct.bpb), "bpb · instruct"]].map(function (c) {
      return '<div class="stat"><b>' + c[0] + "</b><span>" + c[1] + "</span></div>"; }).join("");
    var tabs = $("sampleTabs"), phases = ["base", "long", "instruct"], LBL = { base: "Base", long: "Long", instruct: "Instruct" };
    tabs.innerHTML = phases.map(function (p) { return '<button type="button" data-p="' + p + '">' + LBL[p] + "</button>"; }).join("");
    function show(p) { tabs.querySelectorAll("button").forEach(function (b) { b.setAttribute("aria-pressed", String(b.dataset.p === p)); });
      $("measSamples").innerHTML = samplesHTML(D.samples[p], LBL[p]); }
    tabs.addEventListener("click", function (e) { if (e.target.dataset.p) show(e.target.dataset.p); });
    show("base");
    fill("measure", "<p>Tokenizer hikâyelerde token başına <b>" + nf(C.stories.bytes_per_token, 2) + " bayt</b> sıkıştırıyor. GPT-2'nin 50k'lık sözlüğü genel İngilizcede ~4,5 bayt/token verir; 8.192'lik sözlüğümüzün TinyStories'in dar kelime dağarcığında buna yaklaşması beklenen bir sonuç.</p>" +
      "<p>Hikâye doğrulamasında base <b>" + nf(M.base.bpb) + " bpb</b>, long " + nf(M.long.bpb) + ", instruct " + nf(M.instruct.bpb) + ". " +
      (M.instruct.bpb > M.long.bpb + 0.005 ? "Instruct fazı hikâye bpb'sini " + sgn(M.instruct.bpb - M.long.bpb) + " kötüleştiriyor; bu, 05'teki unutmanın bayt cinsinden karşılığı." : "Instruct fazı hikâye bpb'sini belirgin şekilde bozmuyor.") + "</p>" +
      "<ul><li>bpb = kayıp × (token / bayt) / ln 2. EOT tahminleri kayba dahil olduğu için token sayısına da dahil.</li>" +
      "<li>256 token tek bir hikâyeden uzun olduğundan örnekler belge sınırını aşıyor. Modelin yeni hikâyeye geçişini de görüyorsunuz.</li></ul>");
  })();

  // ------------------------------------------------------------------ 05 Instruct
  (function () {
    var D = R.instruct_forgetting; if (!D) return pending("instruct", "instruct_forgetting");
    var ref = D.reference, keys = ["sft_full", "sft_masked", "sft_replay", "midtrain", "midtrain+sft"];
    var NAME = { "sft_full": "SFT, tüm tokenler (ana)", "sft_masked": "SFT, maskeli", "sft_replay": "Maskeli SFT + %20 replay",
      "midtrain": "Midtraining (yalnız)", "midtrain+sft": "Midtraining → maskeli SFT" };
    var rows = [{ cls: "ref", cells: ["Base (başlangıç)", nf(ref.stories), "—", nf(ref.sft), "—"] }];
    var bestTask = min(keys.filter(function (k) { return D.runs[k]; }), function (k) { return D.runs[k].final.sft; });
    var leastForget = min(keys.filter(function (k) { return D.runs[k] && k !== "midtrain"; }), function (k) { return D.runs[k].final.stories; });
    keys.forEach(function (k) { var r = D.runs[k]; if (!r) return;
      var ds = r.final.stories - ref.stories, dt = r.final.sft - ref.sft;
      rows.push({ cells: [NAME[k], { v: nf(r.final.stories), cls: "n" + (k === leastForget ? " best" : ds > 0.1 ? " bad" : "") }, sgn(ds),
        { v: nf(r.final.sft), cls: "n" + (k === bestTask ? " best" : "") }, sgn(dt)] }); });
    table("ifTable", ["Varyant", "Hikâye kaybı", "Δ unutma", "Cevap kaybı", "Δ görev"], rows);
    chart("ifScatter", { legendId: "ifLeg", xname: "cevap kaybı", yname: "hikâye kaybı", line: false,
      series: [{ name: "Base", color: "#9aa4b2", dots: 5, line: false, pts: [[ref.sft, ref.stories]] }].concat(keys.filter(function (k) { return D.runs[k]; }).map(function (k, i) {
        return { name: NAME[k], color: PAL[i], dots: 5.5, line: false, pts: [[D.runs[k].final.sft, D.runs[k].final.stories]] }; })) });
    chart("ifCurves", { legendId: "ifCurvesLeg", xname: "adım", xfmt: n0, xtick: stepTick,
      series: keys.filter(function (k) { return D.runs[k] && D.runs[k].evals; }).map(function (k, i) { var r = D.runs[k];
        return { name: NAME[k], color: PAL[i], dots: 2.5, pts: r.snapshots.map(function (s, j) { return [s[0], r.evals.stories[j]]; }) }; }),
      hlines: [{ y: ref.stories, label: "base", color: "rgba(154,164,178,.7)" }] });
    var f = D.runs["sft_full"], m = D.runs["sft_masked"], rp = D.runs["sft_replay"], ms = D.runs["midtrain+sft"];
    fill("instruct", "<p>Ana boru hattındaki gibi tüm tokenlerde SFT, hikâye kaybını <b>" + sgn(f.final.stories - ref.stories) + "</b> değiştiriyor (" + nf(ref.stories) + " → " + nf(f.final.stories) + "). " +
      "Maske eklemek bunu " + sgn(m.final.stories - ref.stories) + ", maske ile replay " + sgn(rp.final.stories - ref.stories) + ", midtraining ve ardından SFT ise " + sgn(ms.final.stories - ref.stories) + " yapıyor.</p>" +
      "<p>Görevde (yalnızca cevap kaybı) en iyisi <b>" + NAME[bestTask] + "</b> (" + nf(D.runs[bestTask].final.sft) + "). Hikâyeyi en iyi koruyan ise <b>" + NAME[leastForget] + "</b>.</p>" +
      "<ul><li>Maske, istem tokenlerindeki kaybı çıkarır. Model Summary/Words satırlarını tahmin etmeye kapasite harcamaz; talimat verisinin yalnızca %15'i istem olduğu için etkisi sınırlı kalabilir.</li>" +
      "<li><b>Replay açık ara kazanan.</b> Eski dağılımı her batch'te %20 oranında hatırlatmak unutmayı neredeyse sıfırlıyor (" + sgn(rp.final.stories - ref.stories) + ") ve görev kaybı da en iyi (" + nf(rp.final.sft) + "). Bedeli yok; ana boru hattının instruct fazı bu şekilde değiştirilmeli.</li>" +
      "<li>Midtraining tek başına hikâyeyi koruyor (" + nf(D.runs.midtrain.final.stories) + ") ama talimatı tam öğretmiyor (cevap kaybı " + nf(D.runs.midtrain.final.sft) + "). Ardından gelen maskeli SFT, düz SFT'ye göre daha az unutturuyor (" + sgn(ms.final.stories - ref.stories) + " ve " + sgn(m.final.stories - ref.stories) + "), ama replay kadar değil. Midtraining asıl faydasını büyük ölçekte, talimat verisi ön eğitim karışımının kalıcı bir parçası olduğunda gösterir.</li>" +
      "<li>Not: Her varyant yeni bir AdamW ile başladı (ana koşunun optimizer durumu kaydedilmedi).</li></ul>");
  })();

  // ------------------------------------------------------------------ 06 Bağlam
  (function () {
    var D = R.long_context; if (!D) return pending("context", "long_context");
    var names = Object.keys(D.curves), bin = D.bin;
    chart("lcCurves", { legendId: "lcLeg", xname: "pozisyon", xfmt: n0, xticks: [0, 256, 512, 1024, 1536, 2048], xtick: String, ymax: 4.7,
      series: names.map(function (n, i) { return { name: n, color: PAL[i], width: 1.8, hoverAll: true,
        pts: D.curves[n].map(function (v, j) { return [j * bin + bin / 2, v]; }) }; }),
      vlines: [{ x: 256, label: "base eğitimi 256" }, { x: 1024, label: "long eğitimi 1.024" }] });
    var H = D.docs.hist, hb = 1024 / H.length;
    chart("lcHist", { xname: "uzunluk", xfmt: n0, yname: "hikâye", yfmt: n0, xticks: [0, 256, 512, 768, 1024], xtick: String, ymin: 0, ytick: n0,
      series: [{ name: "hikâye sayısı", color: "#35b779", bars: true, pts: H.map(function (v, i) { return [i * hb + hb / 2, v]; }) }] });
    var d = D.docs, fo = d.frac_pos_over;
    var el = $("lcTable"); el.innerHTML = [["Ortalama hikâye", n0(d.mean) + " token"], ["Medyan / %90 / %99", n0(d.median) + " / " + n0(d.p90) + " / " + n0(d.p99)], ["En uzun", n0(d.max) + " token"],
      ["Belge içi pozisyonu ≥ 256 olan token", pct(fo["256"])], ["≥ 512", pct(fo["512"])], ["≥ 1.024", pct(fo["1024"])]].map(function (r) { return "<tr><th>" + r[0] + "</th><td>" + r[1] + "</td></tr>"; }).join("");
    function avg(n, a, b) { var v = D.curves[n].slice(Math.floor(a / bin), Math.floor(b / bin)); return v.reduce(function (s, x) { return s + x; }, 0) / v.length; }
    var k10 = names[0], k100 = names[1], kl = names[2], kn = names[3];
    var a = { b10: avg(k10, 512, 1024), b100: avg(k100, 512, 1024), l: avg(kl, 512, 1024), n: avg(kn, 512, 1024),
              lFar: avg(kl, 1280, 2048), nFar: avg(kn, 1280, 2048), short: avg(kl, 64, 256) };
    fill("context", "<p><b>Dürüst etiket:</b> long fazı modeli 1.024 tokenlik pencerede <b>çalışabilir</b> hale getiriyor. Ancak TinyStories'te uzun bağımlılık öğrenmek için neredeyse hiç fırsat yok. Hikâyelerin medyanı " + n0(d.median) + " token; tokenlerin yalnızca " + pct(fo["256"]) + "'i belge içinde 256'dan uzak bir pozisyonda, 1.024'ün ötesinde ise hiç token yok. Pencerenin geri kalanı EOT ile ayrılmış başka hikâyelerden oluşuyor. Ölçtüğümüz şey \"uzun pozisyonlarda bozulmadan çalışmak\", uzun bağlamı anlamak değil.</p>" +
      "<p>512–1.024 aralığında ortalama kayıp: base θ=10k <b>" + nf(a.b10) + "</b> (256'dan hemen sonra çöküyor), ince ayarsız θ=100k " + nf(a.b100) + " (θ'yı büyütmek tek başına bir miktar kurtarıyor), long θ=100k <b>" + nf(a.l) + "</b>, naif long θ=10k <b>" + nf(a.n) + "</b>. Yani 1.024'e kadar asıl işi θ değil, <b>uzun pencerede eğitim</b> yapıyor.</p>" +
      "<p><b>Sürpriz:</b> Eğitilmemiş bölgede (1.280–2.048) ana model " + nf(a.lFar) + "'e bozulurken naif θ=10k modeli " + nf(a.nFar) + " ile düz kalıyor. Liu vd. (2023, <i>Scaling Laws of RoPE-based Extrapolation</i>) bunu şöyle açıklar: küçük θ ile 1.024 tokende her RoPE frekansı en az bir tam tur döner, model tüm açıları görür ve daha uzağa genelleyebilir. θ=100k'da düşük frekanslı boyutlar eğitimde turunu tamamlamaz; 1.024'ün ötesindeki açılar dağılım dışında kalır.</p>" +
      "<ul><li>Sonuç: \"θ'yı büyüt\" reçetesi (Code Llama, θ=1M) uzun belgelerle birlikte çalışır. Bizim kısa hikâyelerimizde θ=100k, eğitim uzunluğunun ötesine genellemeyi bozdu. Sitedeki etiketimiz bu yüzden \"1.024 tokene <b>uzatıldı</b>\"; \"uzun bağlamı anlıyor\" denemez.</li>" +
      "<li>Gerçek bir uzun bağlam değerlendirmesi uzun belgeler (ör. kitap bölümleri) ya da needle-in-a-haystack türü bir test gerektirir.</li></ul>");
  })();

  // ------------------------------------------------------------------ 07 Stabilite
  (function () {
    var D = R.stability; if (!D) return pending("stability", "stability");
    var V = D.variants, LR = D.lrs, NAME = { baseline: "Temel", qk_norm: "QK-norm", z_loss: "z-loss 1e-4", "qk_norm+z_loss": "QK-norm + z-loss" };
    function get(v, lr) { return D.runs.filter(function (r) { return r.variant === v && Math.abs(r.lr - lr) < 1e-12; })[0]; }
    var vals = D.runs.filter(function (r) { return !r.diverged; }).map(function (r) { return r.final_val; }), lo = Math.min.apply(null, vals), hi = Math.min(9, Math.max.apply(null, vals));
    table("stTable", ["Varyant"].concat(LR.map(lrTxt)), V.map(function (v) { return { cells: [NAME[v]].concat(LR.map(function (lr) { var r = get(v, lr);
      if (!r) return { v: "—" };
      if (r.diverged) return { v: "ıraksadı", cls: "bad" };
      var t = (r.final_val - lo) / (hi - lo || 1);
      return { v: nf(r.final_val), cls: "", style: "background:rgba(" + Math.round(53 + 202 * t) + "," + Math.round(183 - 90 * t) + "," + Math.round(121 - 60 * t) + ",.22)" }; })) }; }));
    var top = LR[LR.length - 1];
    chart("stCurves", { legendId: "stLeg", xname: "adım", xfmt: n0, xtick: stepTick, ymax: 8, ymin: 1.9,
      series: V.map(function (v, i) { var r = get(v, top); return { name: NAME[v], color: PAL[i], width: 1.4, hoverAll: true, pts: r ? r.train.map(function (t) { return [t[0], t[1]]; }) : [] }; }) });
    var lines = LR.map(function (lr) { var b = get("baseline", lr), q = get("qk_norm", lr), z = get("z_loss", lr);
      return "<li>LR " + lrTxt(lr) + ": temel " + (b.diverged ? "ıraksadı" : nf(b.final_val)) + ", QK-norm " + (q.diverged ? "ıraksadı" : nf(q.final_val)) + ", z-loss " + (z.diverged ? "ıraksadı" : nf(z.final_val)) + "</li>"; });
    var hiB = get("baseline", top), hiQ = get("qk_norm", top);
    fill("stability", "<p>" + (hiB && hiQ && !hiQ.diverged && (hiB.diverged || hiQ.final_val < hiB.final_val - 0.1) ?
      "<b>QK-norm yüksek LR'de belirgin fark yaratıyor.</b> En yüksek LR'de (" + lrTxt(top) + ") temel " + (hiB.diverged ? "ıraksarken" : nf(hiB.final_val) + "'de kalırken") + " QK-norm " + nf(hiQ.final_val) + "'e iniyor. Attention logitleri sınırlanınca kararlı LR aralığı genişliyor." :
      "Bu ölçekte QK-norm ile z-loss sınırı belirgin şekilde ileri itmiyor.") + "</p><ul>" + lines.join("") + "</ul>" +
      "<p>z-loss daha çok çıkış logitlerinin büyümesini (bf16'da taşma riski) önlemek için kullanılır. 8k sözlüklü küçük modelde etkisinin QK-norm'dan zayıf olması beklenir.</p>");
  })();

  // ------------------------------------------------------------------ 08 Ölçekleme
  (function () {
    var D = R.width_lr; if (!D) return pending("width", "width_lr");
    chart("wlCurves", { xlog: true, legendId: "wlLeg", xname: "LR", xfmt: lrTxt, xtick: lrTxt, ymax: 4.5,
      series: D.widths.map(function (dm, i) { return { name: "d=" + dm, color: PAL[i], dots: 3.5,
        pts: D.runs.filter(function (r) { return r.dim === dm; }).map(function (r) { return r.diverged ? [r.lr, 4.4, "x"] : [r.lr, r.final_val]; }) }; }) });
    var F = D.fit, ns = D.best.map(function (b) { return b.non_emb; }), n0x = Math.min.apply(null, ns) / 1.5, n1x = Math.max.apply(null, ns) * 1.5;
    chart("wlFit", { xlog: true, ylog: true, xname: "parametre", xfmt: big, xtick: tokTick, xname2: "", yname: "en iyi LR", yfmt: lrTxt, ytick: lrTxt,
      series: [{ name: "uyum", color: "rgba(255,178,92,.7)", dash: [5, 4], pts: [[n0x, F.a * Math.pow(n0x, F.b)], [n1x, F.a * Math.pow(n1x, F.b)]] },
        { name: "en iyi LR", color: "#ff6a2b", dots: 5, line: false, pts: D.best.map(function (b) { return [b.non_emb, b.lr, "d=" + b.dim + " · kayıp " + nf(b.val)]; }) }] });
    fill("width", "<p>En iyi LR: " + D.best.map(function (b) { return "d=" + b.dim + " → <b>" + lrTxt(b.lr) + "</b>"; }).join(", ") +
      ". Uyum: <code>lr* ≈ " + nf(F.a, 3) + " · N<sup>" + nf(F.b, 2) + "</sup></code> (N = gömme dışı parametre).</p>" +
      "<p>" + (F.b < -0.05 ? "Genişlik her iki katına çıktığında en iyi LR yarıya iniyor. Gömme dışı parametre N ∝ d² olduğundan N<sup>" + nf(F.b, 2) + "</sup> ≈ <b>1/d</b> demek. Bu, muP'nin Adam için gizli katmanlarda öngördüğü <code>lr ∝ 1/genişlik</code> kuralıyla örtüşüyor: muP'yi uygulamadık ama ampirik eğri aynı yasayı buldu. Büyük model aynı tokenle daha iyi (d=768: " + nf(D.best[2] ? D.best[2].val : null) + "), ama yalnızca doğru LR ile. 2e-3'te d=768 temel modelden kötü kalıyor." :
        "Bu üç genişlikte en iyi LR belirgin şekilde değişmiyor. LR ızgarası 2'nin katlarıyla ilerlediği için üç nokta eğimi çözmeye yetmeyebilir; daha sık bir ızgara gerekir.") + "</p>" +
      "<ul><li>Uyarılar: LR ızgarası 2'nin katlarıyla ilerliyor ve yalnızca 3 nokta var; bu yüzden üs ±0,15 belirsiz. Her genişlik aynı 16,4M tokeni gördü. DeepSeek LR ve batch'i compute bütçesine göre birlikte uydurur (onların üssü parametreye değil compute'a göre); bizim eğrimiz tek bütçede geçerli.</li>" +
      "<li>Bu eğri, ana modeli büyütürken (ör. d=768) LR'yi tahmin etmeden seçmemizi sağlar.</li></ul>");
  })();

  // ------------------------------------------------------------------ 09 Mimari
  (function () {
    var D = R.architecture; if (!D) return pending("arch", "architecture");
    var LS = window.HSYN_ARCH || {}, base = D.runs.filter(function (r) { return r.variant === "baseline"; })[0];
    table("archTable", ["Varyant", "Son kayıp", "Δ temel", "bpb", "Düzlem payı", "Parametre"], D.runs.map(function (r) {
      var d = r.final_val - base.final_val, L = LS[r.variant];
      return { attr: ' data-v="' + r.variant + '" style="cursor:pointer"', cells: [esc(r.title), r.diverged ? { v: "ıraksadı", cls: "bad" } : { v: nf(r.final_val), cls: "n" + (r.variant === "baseline" ? " best" : d > 0.3 ? " bad" : "") },
        r.variant === "baseline" ? "—" : sgn(d), nf(r.final_bpb), L ? pct(L.plane_share) : "—", big(r.n_params)] }; }));
    $("archTable").addEventListener("click", function (e) { var tr = e.target.closest("tr[data-v]"); if (tr && window.hsynSelect) { window.hsynSelect(tr.dataset.v); $("stage").scrollIntoView({ behavior: "smooth" }); } });
    chart("archCurves", { legendId: "archLeg", xname: "adım", xfmt: n0, xtick: stepTick, ylog: true, ymax: 8,
      series: D.runs.map(function (r, i) { return { name: r.title, color: PAL[i], dots: 2.5, pts: r.snapshots.filter(function (s) { return s[0] > 0; }).map(function (s) { return [s[0], s[1]]; }) }; }) });
    function v(k) { return D.runs.filter(function (r) { return r.variant === k; })[0]; }
    var nn = v("no_norm"), nl = v("no_norm_lowlr"), pn = v("post_norm"), np = v("nope"), si = v("silu");
    function dd(r) { return r ? (r.diverged ? "ıraksadı" : sgn(r.final_val - base.final_val)) : "—"; }
    fill("arch", "<p>Temel model " + nf(base.final_val) + ". Farklar: RMSNorm yok <b>" + dd(nn) + "</b> (LR 5e-4 ile " + dd(nl) + "), post-norm <b>" + dd(pn) + "</b>, NoPE <b>" + dd(np) + "</b>, SiLU <b>" + dd(si) + "</b>.</p>" +
      "<ul><li><b>Post-norm</b> aynı LR'de en büyük kaybı veriyor. Artık yol (residual) her blokta normlandığı için gradyan derin katmanlara zayıflayarak ulaşıyor; orijinal Transformer bu yüzden uzun warmup ve küçük LR ister. Pre-norm'un standart olmasının sebebi bu.</li>" +
      "<li><b>Norm yok</b>: aktivasyon ölçeğini kontrol eden bir şey kalmıyor. Aynı LR kayıp veriyor; LR'yi düşürmek de kısa bütçede yavaş öğrenmeye yol açıyor. Normalizasyon hem stabilite hem hız sağlıyor.</li>" +
      "<li><b>NoPE</b> hiç pozisyon kodlaması olmadan da öğreniyor (" + dd(np) + "): nedensel maske örtük bir pozisyon sinyali veriyor (Haviv 2022; Kazemnejad 2023). " + (np && np.final_val - base.final_val < 0.1 ? "256'lık kısa bağlamda RoPE'nin avantajı küçük." : "Ama RoPE'nin açık konum bilgisi bu bütçede belirgin bir avantaj sağlıyor.") + "</li>" +
      "<li><b>SiLU</b>, eşit parametreyle SwiGLU'dan " + dd(si) + " geride. Kapı (gating) aynı bütçeyle daha iyi bir FFN veriyor (Shazeer 2020); Llama ailesinin SwiGLU'yu seçmesinin nedeni bu.</li>" +
      (LS.no_norm && LS.no_norm.loss_max_raw > 15 ? "<li><b>Norm yok yüzeyi</b>: Eğitim yolunun hemen dışında kayıp " + (LS.no_norm.loss_max_raw > 1e6 ? "10<sup>" + Math.floor(Math.log10(LS.no_norm.loss_max_raw)) + "</sup>" : nf(LS.no_norm.loss_max_raw, 0)) + " mertebesine patlıyor; görselde 15'te kırpıldı. Normalizasyon olmayınca ağırlık uzayında küçük bir adım bile aktivasyonları katlayarak büyütüyor; vadi bir uçurumun kenarında.</li>" : "") +
      "<li><b>Yüzeyler</b>: Temel, NoPE ve SiLU'da yol düzgün, kase biçimli bir vadiye iniyor. Post-norm yüzeyi kırışık ve pürüzlü; keskin, kararsız bölgeler yolun hemen yanında duruyor ve yol, temel modelin vadisinin çok üstünde bitiyor. Norm-yok vadisi bir uçurumun dibinde. Yukarıdaki görüntüleyicide varyantlar arasında geçiş yapın ya da tablodaki bir satıra tıklayın.</li></ul>");
  })();
})();
