"use strict";
/* CartPole-v1 dynamics (Euler, tau 0.02) and the same best-sequence search as surv.c:
   the first 10 steps try both pushes, then a linear controller; cap 200 steps. */
const TAU = 0.02, THR = 12 * 2 * Math.PI / 360, XTHR = 2.4, CAP = 200;
function step(s, a) {
  const [x, v, t, w] = s, f = a ? 10 : -10, c = Math.cos(t), sn = Math.sin(t);
  const tmp = (f + 0.05 * w * w * sn) / 1.1;
  const ta = (9.8 * sn - c * tmp) / (0.5 * (4 / 3 - 0.1 * c * c / 1.1));
  const xa = tmp - 0.05 * ta * c / 1.1;
  return [x + TAU * v, v + TAU * xa, t + TAU * w, w + TAU * ta];
}
const term = s => s[0] < -XTHR || s[0] > XTHR || s[2] < -THR || s[2] > THR;
const ctrl = s => (0.5 * s[1] + 5 * s[2] + s[3]) > 0 ? 1 : 0;
function rollout(s, rem) { const p = []; while (p.length < rem) { const a = ctrl(s); s = step(s, a); p.push(a); if (term(s)) break; } return p; }
function rec(s, depth, rem) {
  if (rem <= 0) return [];
  if (depth === 10) return rollout(s, rem);
  const first = ctrl(s); let best = null;
  for (const a of [first, 1 - first]) {
    const n = step(s, a), p = term(n) ? [a] : [a].concat(rec(n, depth + 1, rem - 1));
    if (!best || p.length > best.length) best = p;
    if (best.length >= rem) break;
  }
  return best;
}
/* first: -1 = best of the two, 0 = left, 1 = right. Returns the pushes; its length is the steps survived. */
function plan(s, first) {
  let best = null;
  for (const a of (first < 0 ? [0, 1] : [first])) {
    const n = step(s, a), p = term(n) ? [a] : [a].concat(rec(n, 0, CAP - 1));
    if (!best || p.length > best.length) best = p;
  }
  return best;
}
const val = n => (1 - Math.pow(0.99, n)) / 0.01;
const f2 = (x, d = 3) => (Math.abs(x) < 5e-13 ? 0 : x).toFixed(d);

/* ---------- grid data ---------- */
const CFG = [
  { id: "16_final", name: "每層 16 個，30,000 步" }, { id: "64_final", name: "每層 64 個，30,000 步" },
  { id: "256_final", name: "每層 256 個，30,000 步" }, { id: "16_1000", name: "每層 16 個，1,000 步" },
  { id: "64_1000", name: "每層 64 個，1,000 步" }, { id: "64_5000", name: "每層 64 個，5,000 步" }];
let G = null;
async function loadGrid() {
  const meta = await (await fetch("grid.json")).json();
  const b = new Uint8Array(await (await fetch("grid.bin")).arrayBuffer());
  const N = meta.nth * meta.nom, at = k => b.subarray(k * N, (k + 1) * N);
  const g = { ...meta, N, TL: at(0), TR: at(1), V: CFG.map((_, k) => at(2 + k)), act: at(8) };
  g.th = i => g.th0 + (g.th1 - g.th0) * i / (g.nth - 1);
  g.om = j => g.om0 + (g.om1 - g.om0) * j / (g.nom - 1);
  g.vstar = new Float32Array(N); g.crit = new Uint8Array(N); g.saved = new Uint8Array(N);
  for (let k = 0; k < N; k++) {
    const l = g.TL[k], r = g.TR[k];
    g.vstar[k] = val(Math.max(l, r)); g.saved[k] = Math.max(l, r) >= 100 ? 1 : 0;
    g.crit[k] = Math.abs(val(l) - val(r)) > 50 ? 1 : 0;
  }
  g.vnet = (c, k) => g.V[c][k] / 2 - 10;
  g.anet = (c, k) => (g.act[k] >> c) & 1;
  g.regret = (c, k) => { const l = val(g.TL[k]), r = val(g.TR[k]); return Math.max(l, r) - (g.anet(c, k) ? r : l); };
  /* border of the saved interval in every theta column, and distance to it */
  /* borders come from the full grid (omega up to +-2.5), as in figs.py */
  g.lo = Float32Array.from(meta.lo); g.hi = Float32Array.from(meta.hi);
  g.near = new Uint8Array(N);
  for (let j = 0; j < g.nom; j++) for (let i = 0; i < g.nth; i++) {
    const w = g.om(j), d = Math.min(Math.abs(w - g.lo[i]), Math.abs(w - g.hi[i]));
    g.near[j * g.nth + i] = d < 0.1 ? 1 : 0;
  }
  return g;
}

/* ---------- colour scales ---------- */
const lerp = (a, b, t) => a + (b - a) * t;
function ramp(stops) {
  return t => { t = Math.max(0, Math.min(1, t)); const n = stops.length - 1, i = Math.min(n - 1, Math.floor(t * n)), u = t * n - i;
    return stops[i].map((c, k) => Math.round(lerp(c, stops[i + 1][k], u))); };
}
const VALUE = ramp([[232, 150, 74], [244, 226, 196], [214, 226, 238], [47, 95, 138]]);
const ERR = ramp([[255, 253, 249], [232, 165, 90], [181, 101, 29], [31, 42, 55]]);

/* ---------- 1. animation ---------- */
function Sim(root) {
  const lanes = [...root.querySelectorAll(".lane")].map(el => ({
    el, cv: el.querySelector("canvas"), th: el.querySelector("[data-k=th]"), om: el.querySelector("[data-k=om]"),
    first: el.querySelector("[data-k=first]"), out: el.querySelector(".out"), path: null, k: 0, s: null }));
  let timer = null, target = 0;
  const pick = root.querySelectorAll("[name=simtarget]");
  function draw(L) {
    const cv = L.cv, dpr = window.devicePixelRatio || 1, W = cv.clientWidth, H = cv.clientHeight;
    cv.width = W * dpr; cv.height = H * dpr; const c = cv.getContext("2d"); c.scale(dpr, dpr);
    c.fillStyle = "#ffffff"; c.fillRect(0, 0, W, H);
    const sc = W / 5.6, cx = W / 2, gy = H - 18, s = L.s || [0, 0, +L.th.value, +L.om.value];
    c.strokeStyle = "#c5cbd4"; c.lineWidth = 2; c.beginPath(); c.moveTo(cx - 2.6 * sc, gy); c.lineTo(cx + 2.6 * sc, gy); c.stroke();
    c.fillStyle = "#d1495b"; [-2.4, 2.4].forEach(x => c.fillRect(cx + x * sc - 1, gy - 10, 2, 14));
    const ch = 22, x = cx + s[0] * sc, py = gy - ch, Lp = Math.min(1.0 * sc, py - 12);
    c.setLineDash([4, 4]); c.strokeStyle = "#d1495b"; c.lineWidth = 1.2;
    [-THR, THR].forEach(a => { c.beginPath(); c.moveTo(x, py); c.lineTo(x + Lp * Math.sin(a), py - Lp * Math.cos(a)); c.stroke(); });
    c.setLineDash([]);
    const done = L.path && L.k >= L.path.length && L.s && term(L.s);
    c.fillStyle = "#141c28"; c.fillRect(x - 0.25 * sc, py, 0.5 * sc, ch - 4);
    c.strokeStyle = done ? "#d1495b" : "#2456a6"; c.lineWidth = 7; c.lineCap = "round";
    c.beginPath(); c.moveTo(x, py); c.lineTo(x + Lp * Math.sin(s[2]), py - Lp * Math.cos(s[2])); c.stroke();
    c.fillStyle = "#141c28"; c.beginPath(); c.arc(x, py, 4, 0, 7); c.fill();
    c.font = "14px 'IBM Plex Sans', 'Noto Sans TC', sans-serif"; c.fillStyle = "#141c28";
    c.fillText(`第 ${L.k} 步　θ = ${f2(s[2])}　ω = ${f2(s[3])}`, 10, 20);
    if (L.path && L.k > 0) { const a = L.path[L.k - 1]; c.fillText(a ? "推右 →" : "← 推左", W - 70, 20); }
    if (done) { c.fillStyle = "#d1495b"; c.font = "700 16px 'Noto Sans TC', sans-serif"; c.fillText(`第 ${L.k} 步倒下`, 10, 42); }
    else if (L.path && L.k >= L.path.length) { c.fillStyle = "#2456a6"; c.font = "700 16px 'Noto Sans TC', sans-serif"; c.fillText(`撐滿 ${CAP} 步`, 10, 42); }
  }
  function prepare(L) {
    const s0 = [0, 0, +L.th.value, +L.om.value];
    if (term(s0)) { L.out.textContent = "這個狀態已經超出門檻。"; L.path = []; L.s = s0; L.k = 0; return; }
    const both = [0, 1].map(a => plan(s0, a).length);
    const f = +L.first.value; L.path = plan(s0, f); L.s = s0; L.k = 0;
    L.out.innerHTML = `下一步角度 θ + 0.02ω = <b>${f2(s0[2] + 0.02 * s0[3], 4)}</b>${Math.abs(s0[2] + 0.02 * s0[3]) > THR ? "（超過 0.2094，怎麼推都會倒）" : ""}。` +
      `最多撐：推左 <b>${both[0]}</b> 步、推右 <b>${both[1]}</b> 步，價值 <b>${f2(val(Math.max(...both)), 1)}</b>。`;
  }
  function tick() {
    let moving = false;
    for (const L of lanes) if (L.path && L.k < L.path.length) { L.s = step(L.s, L.path[L.k]); L.k++; moving = true; draw(L); }
    if (!moving) { clearInterval(timer); timer = null; }
  }
  function play() { lanes.forEach(L => { prepare(L); draw(L); }); clearInterval(timer); timer = setInterval(tick, 1000 * TAU * 1.5); }
  root.querySelector("[data-act=play]").onclick = play;
  root.querySelectorAll("[data-preset]").forEach(b => b.onclick = () => {
    const p = JSON.parse(b.dataset.preset); p.forEach((q, i) => { lanes[i].th.value = q[0]; lanes[i].om.value = q[1]; lanes[i].first.value = q[2]; }); play();
  });
  lanes.forEach(L => { [L.th, L.om, L.first].forEach(e => e.onchange = () => { prepare(L); draw(L); }); prepare(L); draw(L); });
  window.addEventListener("resize", () => lanes.forEach(draw));
  return { set(th, om) {
    const i = [...pick].findIndex(r => r.checked), L = lanes[i < 0 ? 0 : i];
    L.th.value = th.toFixed(4); L.om.value = om.toFixed(4); L.first.value = "-1"; play();
  } };
}

/* ---------- 2. the plane ---------- */
function PlaneMap(root, g, sim) {
  const cv = root.querySelector("canvas"), layer = root.querySelector("[data-k=layer]"), net = root.querySelector("[data-k=net]");
  const info = root.querySelector(".info"), stats = root.querySelector(".stats"), key = root.querySelector(".key");
  const M = { l: 52, r: 10, t: 10, b: 42 }; let pin = null;
  const off = document.createElement("canvas"); off.width = g.nth; off.height = g.nom;
  function paint() {
    const c = net.value | 0, L = layer.value, img = off.getContext("2d").createImageData(g.nth, g.nom);
    for (let j = 0; j < g.nom; j++) for (let i = 0; i < g.nth; i++) {
      const k = j * g.nth + i, p = ((g.nom - 1 - j) * g.nth + i) * 4; let col;
      if (L === "true") col = VALUE(g.vstar[k] / 86.6);
      else if (L === "net") col = VALUE(g.vnet(c, k) / 86.6);
      else if (L === "err") col = ERR(Math.abs(g.vnet(c, k) - g.vstar[k]) / 60);
      else col = g.crit[k] ? (g.regret(c, k) > 10 ? [192, 57, 43] : [205, 214, 224]) : [250, 247, 241];
      img.data.set([...col, 255], p);
    }
    off.getContext("2d").putImageData(img, 0, 0);
    key.innerHTML = L === "err" ? '<i style="background:linear-gradient(90deg,#ffffff,#e8a55a,#b5651d,#1f2a37)"></i><span>誤差 0</span><span>60 以上</span>'
      : L === "wrong" ? '<i style="background:#cdd6e0;width:22px"></i><span>關鍵狀態，選對了</span><i style="background:#d1495b;width:22px"></i><span>關鍵狀態，選錯且損失超過 10</span>'
      : '<i style="background:linear-gradient(90deg,#e8964a,#f4e2c4,#d6e2ee,#2f5f8a)"></i><span>價值 0</span><span>86.6（撐滿 200 步）</span>';
    root.querySelector("[data-k=net]").disabled = L === "true";
    computeStats(); draw();
  }
  function computeStats() {
    const c = net.value | 0; let en = 0, nn = 0, ef = 0, nf = 0, big = 0, bigNear = 0, cr = 0, wr = 0;
    for (let k = 0; k < g.N; k++) {
      const e = Math.abs(g.vnet(c, k) - g.vstar[k]);
      if (g.near[k]) { en += e; nn++; } else { ef += e; nf++; }
      if (e > 20) { big++; if (g.near[k]) bigNear++; }
      if (g.crit[k]) { cr++; if (g.regret(c, k) > 10) wr++; }
    }
    stats.innerHTML = `<span><b>${f2(en / nn, 1)}</b> 懸崖附近平均誤差</span><span><b>${f2(ef / nf, 1)}</b> 其他地方平均誤差</span>` +
      `<span><b>${f2(100 * bigNear / Math.max(1, big), 0)}%</b> 誤差 &gt; 20 的點落在懸崖附近</span><span><b>${f2(100 * wr / cr, 1)}%</b> 關鍵狀態選錯</span>`;
  }
  function geo() { const W = cv.clientWidth, H = cv.clientHeight; return { W, H, x0: M.l, y0: M.t, w: W - M.l - M.r, h: H - M.t - M.b }; }
  const X = (q, th) => q.x0 + q.w * (th - g.th0) / (g.th1 - g.th0), Y = (q, om) => q.y0 + q.h * (1 - (om - g.om0) / (g.om1 - g.om0));
  function draw() {
    const dpr = window.devicePixelRatio || 1, q = geo(); cv.width = q.W * dpr; cv.height = q.H * dpr;
    const c = cv.getContext("2d"); c.scale(dpr, dpr); c.fillStyle = "#ffffff"; c.fillRect(0, 0, q.W, q.H);
    c.imageSmoothingEnabled = false; c.drawImage(off, q.x0, q.y0, q.w, q.h);
    c.save(); c.beginPath(); c.rect(q.x0, q.y0, q.w, q.h); c.clip();
    c.setLineDash([5, 4]); c.strokeStyle = "#5a6472"; c.lineWidth = 1.2;
    for (const sgn of [1, -1]) { c.beginPath(); c.moveTo(X(q, g.th0), Y(q, (sgn * THR - g.th0) / TAU)); c.lineTo(X(q, g.th1), Y(q, (sgn * THR - g.th1) / TAU)); c.stroke(); }
    c.setLineDash([]); c.restore();
    c.fillStyle = "#5a6472"; c.font = "12px 'IBM Plex Mono', monospace"; c.textAlign = "center";
    for (const t of [-0.2, -0.1, 0, 0.1, 0.2]) { const x = X(q, t); c.fillRect(x, q.y0 + q.h, 1, 5); c.fillText(t.toFixed(1), x, q.y0 + q.h + 18); }
    c.textAlign = "right"; for (const w of [-2, -1, 0, 1, 2]) { const y = Y(q, w); c.fillRect(q.x0 - 5, y, 5, 1); c.fillText(w, q.x0 - 8, y + 4); }
    c.textAlign = "center"; c.fillStyle = "#141c28"; c.font = "13px 'Noto Sans TC', sans-serif";
    c.fillText("桿子角度 θ（rad）", q.x0 + q.w / 2, q.H - 6);
    c.save(); c.translate(14, q.y0 + q.h / 2); c.rotate(-Math.PI / 2); c.fillText("角速度 ω（rad/s）", 0, 0); c.restore();
    if (pin) { const x = X(q, g.th(pin.i)), y = Y(q, g.om(pin.j)); c.lineWidth = 2.5; c.strokeStyle = "#fff"; c.beginPath(); c.arc(x, y, 7, 0, 7); c.stroke(); c.strokeStyle = "#1f2a37"; c.lineWidth = 1.5; c.beginPath(); c.arc(x, y, 7, 0, 7); c.stroke(); }
  }
  function cellAt(ev) {
    const r = cv.getBoundingClientRect(), q = geo(), px = ev.clientX - r.left, py = ev.clientY - r.top;
    if (px < q.x0 || px > q.x0 + q.w || py < q.y0 || py > q.y0 + q.h) return null;
    return { i: Math.round((px - q.x0) / q.w * (g.nth - 1)), j: Math.round((1 - (py - q.y0) / q.h) * (g.nom - 1)) };
  }
  function show(p) {
    if (!p) return; const k = p.j * g.nth + p.i, c = net.value | 0, th = g.th(p.i), om = g.om(p.j), nx = th + TAU * om;
    const vn = g.vnet(c, k), a = g.anet(c, k), best = g.TR[k] > g.TL[k] ? 1 : g.TR[k] < g.TL[k] ? 0 : -1;
    info.innerHTML = `<b>θ = ${f2(th)}，ω = ${f2(om)}</b><br>下一步角度 ${f2(nx, 4)}${Math.abs(nx) > THR ? "（怎麼推都會倒）" : ""}<br>` +
      `最多撐：推左 ${g.TL[k]} 步、推右 ${g.TR[k]} 步<br>真正的價值 ${f2(g.vstar[k], 1)}<br>` +
      `${CFG[c].name}：估 ${f2(vn, 1)}，誤差 ${f2(Math.abs(vn - g.vstar[k]), 1)}<br>網路選 ${a ? "推右" : "推左"}` +
      (best < 0 ? "（兩邊一樣）" : a === best ? "（選對）" : `（選錯，少 ${f2(g.regret(c, k), 1)}）`);
  }
  cv.addEventListener("mousemove", ev => { const p = cellAt(ev); if (p) show(p); });
  cv.addEventListener("mouseleave", () => show(pin));
  cv.addEventListener("click", ev => { const p = cellAt(ev); if (!p) return; pin = p; show(p); draw(); sim.set(g.th(p.i), g.om(p.j)); });
  layer.onchange = paint; net.onchange = () => { paint(); show(pin); };
  window.addEventListener("resize", draw);
  pin = { i: Math.round((0.19 - g.th0) / (g.th1 - g.th0) * (g.nth - 1)), j: Math.round((1.128 - g.om0) / (g.om1 - g.om0) * (g.nom - 1)) };
  paint(); show(pin);
}

/* ---------- 3. the cut ---------- */
function Cut(root, g) {
  const sl = root.querySelector("[type=range]"), lab = root.querySelector(".thv"), svg = root.querySelector("svg"), out = root.querySelector(".out");
  const boxes = [...root.querySelectorAll("[data-cfg]")];
  const COL = ["#e8a55a", "#b5651d", "#2f6fb0", "#e8a55a", "#b5651d", "#7a9a7e"], DASH = ["", "", "", "6 4", "6 4", "2 3"];
  sl.max = g.nth - 1;
  const W = 720, H = 360, m = { l: 46, r: 12, t: 12, b: 40 }, X = w => m.l + (W - m.l - m.r) * (w - g.om0) / (g.om1 - g.om0), Y = v => m.t + (H - m.t - m.b) * (1 - (v + 5) / 100);
  /* as in figs.py: a, b = medians of the network's value 0.3 to 0.8 rad/s inside and outside the border b;
     the width is the span of omega within 0.6 of b where the value is between b + 10% and a - 10% of the drop */
  const med = xs => { xs = xs.slice().sort((p, q) => p - q); const n = xs.length; return n ? (n % 2 ? xs[(n - 1) / 2] : (xs[n / 2 - 1] + xs[n / 2]) / 2) : NaN; };
  function width(c, i, bd, dir) { /* dir = +1 if the saved side is below bd */
    const ins = [], out = [], pts = [];
    for (let j = 0; j < g.nom; j++) { const w = g.om(j), v = g.vnet(c, j * g.nth + i), u = dir * (w - bd);
      if (u < -0.3 && u > -0.8) ins.push(v); if (u > 0.3 && u < 0.8) out.push(v); if (Math.abs(u) < 0.6) pts.push([w, v]); }
    if (ins.length < 3 || out.length < 3) return null;
    const a = med(ins), b = med(out), J = a - b, mid = pts.filter(([w, v]) => v < a - 0.1 * J && v > b + 0.1 * J).map(p => p[0]);
    return mid.length ? Math.max(...mid) - Math.min(...mid) : 0;
  }
  function render() {
    const i = sl.value | 0, th = g.th(i); lab.textContent = f2(th);
    let s = `<rect x="0" y="0" width="${W}" height="${H}" fill="#ffffff"/>`;
    for (const v of [0, 20, 40, 60, 80]) s += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="#eceff3"/><text x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-size="12" fill="#5a6472">${v}</text>`;
    for (const w of [-2, -1, 0, 1, 2]) s += `<text x="${X(w)}" y="${H - m.b + 18}" text-anchor="middle" font-size="12" fill="#5a6472">${w}</text>`;
    s += `<text x="${(m.l + W - m.r) / 2}" y="${H - 6}" text-anchor="middle" font-size="13" fill="#141c28">角速度 ω（rad/s）</text>`;
    const bs = [[g.lo[i], -1], [g.hi[i], 1]].filter(([b]) => !isNaN(b) && b > g.om0 + 0.05 && b < g.om1 - 0.05);
    for (const [b] of bs) s += `<line x1="${X(b)}" x2="${X(b)}" y1="${m.t}" y2="${H - m.b}" stroke="#5a6472" stroke-dasharray="4 4"/>`;
    let d = ""; for (let j = 0; j < g.nom; j++) { const k = j * g.nth + i; d += (j ? "L" : "M") + X(g.om(j)).toFixed(1) + "," + Y(g.vstar[k]).toFixed(1); if (j < g.nom - 1) d += "H" + X(g.om(j + 1)).toFixed(1); }
    s += `<path d="${d}" fill="none" stroke="#1f2a37" stroke-width="3.2"/>`;
    const rows = [];
    boxes.forEach(bx => { if (!bx.checked) return; const c = +bx.dataset.cfg; let p = "";
      for (let j = 0; j < g.nom; j++) p += (j ? "L" : "M") + X(g.om(j)).toFixed(1) + "," + Y(g.vnet(c, j * g.nth + i)).toFixed(1);
      s += `<path d="${p}" fill="none" stroke="${COL[c]}" stroke-width="2.2" stroke-dasharray="${DASH[c]}"/>`;
      const ws = bs.map(([b, dir]) => width(c, i, b, dir)).filter(x => x !== null);
      rows.push(`<tr><td><i style="background:${COL[c]}"></i>${CFG[c].name}</td><td>${ws.length ? ws.map(x => f2(x, 2)).join("、") : "—"}</td></tr>`);
    });
    svg.innerHTML = s;
    out.innerHTML = `<p>${bs.length ? "虛線是懸崖：" + bs.map(([b]) => "ω = " + f2(b, 2)).join("、") + "。" : "這個角度在 |ω| ≤ 2 內沒有懸崖。"}</p>` +
      (rows.length ? `<table><tr><th>網路</th><th>斜坡寬度（rad/s）</th></tr>${rows.join("")}</table>` : "");
  }
  sl.oninput = render; boxes.forEach(b => b.onchange = render);
  root.querySelectorAll("[data-th]").forEach(b => b.onclick = () => { sl.value = Math.round((+b.dataset.th - g.th0) / (g.th1 - g.th0) * (g.nth - 1)); render(); });
  sl.value = Math.round((0.15 - g.th0) / (g.th1 - g.th0) * (g.nth - 1)); render();
}

/* ---------- start ---------- */
if (typeof document !== "undefined") {
  const sim = Sim(document.getElementById("sim"));
  loadGrid().then(g => { PlaneMap(document.getElementById("map"), g, sim); Cut(document.getElementById("cut"), g); document.body.classList.add("ready"); })
    .catch(e => { document.querySelectorAll(".needsdata").forEach(el => el.innerHTML = "<p>資料載入失敗，請看下面的靜態圖。</p>"); console.error(e); });
}
if (typeof module !== "undefined") module.exports = { step, plan, val };
