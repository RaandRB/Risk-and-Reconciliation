const $q = (s, r = document) => r.querySelector(s);
const el = (tag, attrs = {}, html) => { const e = document.createElement(tag); for (const [k, v] of Object.entries(attrs)) { if (v != null) e.setAttribute(k, v); } if (html != null) e.innerHTML = html; return e; };
const NS = 'http://www.w3.org/2000/svg';
const MINUS = '−';
const sgn = (v, d) => (v > 0 ? '+' : v < 0 ? MINUS : '') + Math.abs(v).toFixed(d);
const num = (v, d) => (v < 0 ? MINUS : '') + Math.abs(v).toLocaleString('en-GB', { minimumFractionDigits: d, maximumFractionDigits: d });
const MON = ['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'];
const dOf = s => Math.round(Date.parse(s + 'T00:00Z') / 864e5);
const fmtDay = (n, yr = true) => { const d = new Date(n * 864e5); return d.getUTCDate() + ' ' + MON[d.getUTCMonth()] + (yr ? ' ' + d.getUTCFullYear() : ''); };
const fmtDate = s => fmtDay(dOf(s));
const esc = s => String(s).replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
const SLOT = ['var(--s1)', 'var(--s2)', 'var(--s3)', 'var(--s4)', 'var(--s5)'];
const ASOF = dOf(DATA.asof);

// decode time series
for (const c of Object.values(DATA.charts)) if (c.kind === 'time') for (const s of c.series) { let a = 0; s.x = s.dx.map(d => (a += d)); delete s.dx; }
const series = (id, name) => DATA.charts[id].series.find(s => s.name === name);

// ---------- formats ----------
function fmtMove(c) {
  if (c.unit === '%') return sgn(c.move, 2) + '%';
  if (c.unit === 'bp') return sgn(c.move, 1) + ' bp';
  if (c.unit === 'vol pts') return sgn(c.move, 2) + ' pt';
  return sgn(c.move, 3);
}
function fmtLevel(c, v = c.value) {
  if (c.desk === 'Equities') return num(v, 2);
  if (c.desk === 'FX') return num(v, 4);
  if (c.desk === 'Rates') return c.levelUnit === 'bp' ? num(v, 1) + ' bp' : num(v, 3) + '%';
  if (c.desk === 'Vol') return num(v, 2);
  return num(v, 3);
}
const words = z => { const a = Math.abs(z); return a < 1 ? 'calm' : a < 2 ? 'a normal-sized move' : a < 3 ? 'unusual' : 'rare'; };

// ---------- verdict ----------
const cells = DATA.cells;
for (const c of cells) if (DATA.flags[c.key]) c.flag = DATA.flags[c.key].word;
const markets = cells.filter(c => !c.stale);
const moved = markets.filter(c => Math.abs(c.z) >= 2).sort((a, b) => Math.abs(b.z) - Math.abs(a.z));
const onTime = DATA.arrivals.filter(a => a.status === 'on time').length;
const nArr = DATA.arrivals.length;
const flagCount = Object.keys(DATA.flags).length;
const flagNote = Object.values(DATA.flags).map(f => f.note).filter(Boolean).join(' · ') || 'none';
const recentN = Object.values(DATA.recent).reduce((a, b) => a + b, 0);
const staleVol = DATA.issues30.filter(i => i[2] === 'vol' && i[3] === 'Stale print').length;
{
  const top = moved[0];
  const twoDay = top && top.gap > 1 ? ' over two sessions' : '';
  const dataOk = onTime === nArr ? 'complete and usable' : 'incomplete';
  const dayName = new Date(ASOF * 864e5).toLocaleDateString('en-GB', { weekday: 'short', timeZone: 'UTC' });
  $q('#verdict').innerHTML = 'Data for ' + dayName + ' ' + fmtDay(ASOF) + ' is ' + dataOk + '. ' +
    (top ? esc(top.name) + ' ' + (top.move < 0 ? 'fell ' : 'rose ') + fmtMove({ ...top, move: Math.abs(top.move) }).replace(/^\+/, '') + twoDay + ' (' + sgn(top.z, 1) + 'σ); ' + (moved.length === 1 ? 'every other market moved less than 2σ.' : (moved.length - 1) + ' more moved 2σ or more.') : 'No market moved 2σ or more.');
  $q('#stats').innerHTML = [
    ['Feeds on time', '<span class="ok-ic" aria-hidden="true">✓</span> ' + onTime + '<small>of ' + nArr + '</small>'],
    ['Flags', flagCount + '<small>' + esc(flagNote) + '</small>'],
    ['Moves of 2σ or more', moved.length + '<small>of ' + markets.length + ' markets</small>'],
    ['Issues, last 30 days', recentN + '<small>' + staleVol + ' are stale vol prints</small>'],
  ].map(([l, v]) => '<div class="stat"><div class="l">' + l + '</div><div class="v">' + v + '</div></div>').join('');
  $q('#asof').textContent = 'As of ' + dayName + ' ' + fmtDay(ASOF) + ' · built ' + fmtDate(DATA.generated.slice(0, 10)).replace(/ \d{4}$/, '') + ' ' + DATA.generated.slice(11) + (DATA.age > 1 ? ', data ' + DATA.age + ' business days old' : DATA.age === 1 ? ', data 1 business day old' : '');
}

// ---------- the map ----------
function cellBtn(c) {
  const b = el('button', { type: 'button', class: 'cell ' + (c.tint || '') + (c.flag ? ' flagged' : ''), 'data-key': c.key });
  const tag = c.flag ? '<span class="flag">' + c.flag + '</span>' : c.gap > 1 ? '<span class="tag" title="Move since ' + fmtDate(c.prev) + ': the market was closed in between">2-day</span>' : '';
  b.innerHTML = '<span class="nm">' + esc(c.short) + tag + '</span><span class="mv">' + (c.stale ? fmtMove(c) : fmtMove(c)) + '</span><span class="sg">' + (c.z == null ? 'n/a' : sgn(c.z, 1) + 'σ') + '</span>';
  b.setAttribute('aria-label', c.name + ': ' + (c.stale ? 'stale print, repeats ' + c.value : fmtMove(c) + ', ' + sgn(c.z, 1) + ' sigma, ' + words(c.z)) + (c.flag ? ', flag: ' + c.flag : '') + '. Open history.');
  b.addEventListener('click', () => openCell(c));
  return b;
}
function deskBlock(title, unitNote, list, subs) {
  const d = el('div', { class: 'desk' });
  d.innerHTML = '<h3>' + title + '<span>' + unitNote + '</span></h3>';
  if (subs) for (const [h, l] of subs) { const s = el('div', { class: 'sub' }); s.innerHTML = '<h3><span>' + h + '</span></h3>'; const g = el('div', { class: 'cells' }); l.forEach(c => g.append(cellBtn(c))); s.append(g); d.append(s); }
  else { const g = el('div', { class: 'cells' }); list.forEach(c => g.append(cellBtn(c))); d.append(g); }
  return d;
}
const by = desk => cells.filter(c => c.desk === desk);
{
  const map = $q('#map');
  const col1 = el('div');
  col1.append(deskBlock('Equities', 'index, %', by('Equities')));
  const fx = deskBlock('FX', 'spot, %', by('FX')); fx.style.marginTop = '14px'; col1.append(fx);
  const ck = el('div', { class: 'desk' }); ck.style.marginTop = '14px';
  ck.innerHTML = '<h3>FX sanity checks<span>levels, not moves</span></h3>';
  const g = el('div', { class: 'cells' });
  for (const c of DATA.checks) g.append(checkBtn(c));
  ck.append(g);
  col1.append(ck);
  const bonds = by('Bonds'), groups = [...new Set(bonds.map(c => c.group))];
  map.append(col1, deskBlock('Vol', 'vol points', by('Vol')),
    deskBlock('Rates', 'change in bp', by('Rates')),
    deskBlock('Bonds', 'clean price, pts', null, groups.map(g => [g, bonds.filter(c => c.group === g)])));
  map.querySelector('.desk .sub').style.marginTop = '0';
}
function checkBtn(c) {
  const b = el('button', { type: 'button', class: 'chk', 'data-key': c.key });
  const hi = c.absPct >= 90;
  const lo = Math.min(c.min, c.value), hiV = Math.max(c.max, c.value), W = 64, sx = v => 3 + (v - lo) / (hiV - lo) * (W - 6);
  const svg = '<svg width="64" height="12" viewBox="0 0 64 12" aria-hidden="true"><line x1="' + sx(c.min) + '" x2="' + sx(c.max) + '" y1="6" y2="6" style="stroke:var(--rule-2)"/><rect x="' + sx(c.p5) + '" y="3" width="' + (sx(c.p95) - sx(c.p5)) + '" height="6" rx="2" style="fill:var(--band)"/><circle cx="' + sx(c.value) + '" cy="6" r="3.5" style="fill:var(--ink);stroke:var(--surface);stroke-width:1.5"/></svg>';
  b.innerHTML = '<span class="nm">' + esc(c.short) + '</span><span class="mv">' + num(c.value, 1) + ' ' + c.unit + '</span>' + svg + '<span class="st' + (hi ? ' hi' : '') + '">' + (hi ? 'high' : 'usual') + '</span>';
  b.title = 'Today ' + num(c.value, 1) + ' ' + c.unit + '; past-year 5–95% range ' + num(c.p5, 1) + ' to ' + num(c.p95, 1) + '; larger in size than ' + c.absPct + '% of past-year days';
  b.setAttribute('aria-label', c.name + ': ' + num(c.value, 1) + ' ' + c.unit + ', ' + (hi ? 'high' : 'usual') + ' against the past year. Open history.');
  b.addEventListener('click', () => openCheck(c));
  return b;
}

// ---------- generic charts ----------
function niceTicks(lo, hi, n = 4) {
  const span = hi - lo || Math.abs(hi) || 1, step0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map(m => m * mag).find(s => s >= step0);
  const t = []; for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-9; v += step) t.push(+v.toFixed(10));
  return { t, step };
}
const tfmt = (v, step) => { const d = step >= 1 ? 0 : step >= 0.1 ? 1 : step >= 0.01 ? 2 : 3; return num(v, d); };
function sv(tag, attrs, parent) { const e = document.createElementNS(NS, tag); for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v); if (parent) parent.append(e); return e; }

/* lineChart: series [{name, x, y, color, dash, shape}], xType 'time' | 'cat' | 'num' */
function lineChart(host, o) {
  host.innerHTML = '';
  host.classList.add('chart');
  const multi = o.series.length > 1;
  if (multi && o.legend !== false) {
    const l = el('div', { class: 'lgd' });
    l.innerHTML = o.series.map(s => '<span><i class="' + (s.dash ? 'dash' : '') + '" style="background:' + s.color + ';color:' + s.color + '"></i>' + esc(s.name) + '</span>').join('');
    host.append(l);
  }
  const W = Math.max(220, host.clientWidth), H = o.height || 190, m = { l: 46, r: 12, t: 8, b: 22 };
  const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, role: 'img', 'aria-label': o.label || '' });
  host.append(svg);
  // visible data
  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  const xv = o.xType === 'cat' ? null : null;
  const vis = o.series.map(s => {
    const idx = [];
    s.x.forEach((x, i) => { const xx = o.xType === 'cat' ? i : x; if (s.y[i] == null) return; if (o.xmin != null && xx < o.xmin) return; idx.push(i); });
    return idx;
  });
  o.series.forEach((s, k) => vis[k].forEach(i => { const xx = o.xType === 'cat' ? i : s.x[i]; xmin = Math.min(xmin, xx); xmax = Math.max(xmax, xx); ymin = Math.min(ymin, s.y[i]); ymax = Math.max(ymax, s.y[i]); }));
  for (const h of (o.hlines || [])) { ymin = Math.min(ymin, h.y); ymax = Math.max(ymax, h.y); }
  if (o.xmin != null && o.xType === 'time') xmin = o.xmin;
  if (!isFinite(ymin)) return;
  const pad = (ymax - ymin) * 0.06 || Math.abs(ymax) * 0.05 || 1;
  const yt = niceTicks(ymin - pad, ymax + pad, H > 160 ? 4 : 3);
  const y0 = Math.min(ymin - pad, yt.t[0]), y1 = Math.max(ymax + pad, yt.t[yt.t.length - 1]);
  const lx = v => o.logx ? Math.log(v) : v;
  const X = v => m.l + (lx(v) - lx(xmin)) / ((lx(xmax) - lx(xmin)) || 1) * (W - m.l - m.r);
  const Y = v => H - m.b - (v - y0) / (y1 - y0) * (H - m.t - m.b);
  const g = sv('g', { class: 'grid' }, svg);
  for (const t of yt.t) { sv('line', { x1: m.l, x2: W - m.r, y1: Y(t), y2: Y(t) }, g); const tx = sv('text', { x: m.l - 6, y: Y(t) + 3.5, 'text-anchor': 'end' }, svg); tx.textContent = tfmt(t, yt.step) + (o.unitTick || ''); }
  if (y0 < 0 && y1 > 0) sv('line', { x1: m.l, x2: W - m.r, y1: Y(0), y2: Y(0), style: 'stroke:var(--rule-2)' }, svg);
  // x ticks
  const xticks = [];
  if (o.xType === 'time') {
    const span = xmax - xmin, d0 = new Date(xmin * 864e5);
    const stepM = span > 1200 ? 12 : span > 500 ? 6 : span > 200 ? 3 : 1;
    let y = d0.getUTCFullYear(), mo = d0.getUTCMonth() + 1;
    while (true) { if (mo > 11) { y++; mo -= 12; } if (mo % stepM === 0 || stepM === 1) { const n = Date.UTC(y, mo, 1) / 864e5; if (n > xmax) break; xticks.push([n, mo === 0 ? String(y) : MON[mo] + (stepM >= 3 ? '' : '')]); } mo++; if (xticks.length > 30) break; }
  } else if (o.xType === 'cat') {
    const labs = o.series[0].x, every = Math.ceil(labs.length / Math.max(2, Math.floor((W - m.l - m.r) / 34)));
    labs.forEach((l, i) => { if (i % every === 0) xticks.push([i, l]); });
  } else {
    const s0 = o.series[0];
    if (s0.text) s0.x.forEach((x, i) => xticks.push([x, s0.text[i]]));
    else { const nt = niceTicks(xmin, xmax, 5); nt.t.forEach(t => xticks.push([t, tfmt(t, nt.step) + (o.xUnit || '')])); }
  }
  let lastR = -1e9;
  for (const [v, l] of xticks) { const x = X(v); if (x < m.l - 1 || x > W - m.r + 1) continue; const wl = l.length * 6; if (x - wl / 2 < lastR + 6) continue; lastR = x + wl / 2; const t = sv('text', { x, y: H - 6, 'text-anchor': 'middle' }, svg); t.textContent = l; sv('line', { x1: x, x2: x, y1: H - m.b, y2: H - m.b + 3, style: 'stroke:var(--rule-2)' }, svg); }
  sv('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, style: 'stroke:var(--rule-2)' }, svg);
  for (const h of (o.hlines || [])) { sv('line', { x1: m.l, x2: W - m.r, y1: Y(h.y), y2: Y(h.y), style: 'stroke:var(--ink-3);stroke-dasharray:3 3' }, svg); if (h.label) { const t = sv('text', { x: W - m.r, y: Y(h.y) - 3, 'text-anchor': 'end' }, svg); t.textContent = h.label; } }
  // lines
  o.series.forEach((s, k) => {
    const pts = vis[k].map(i => [X(o.xType === 'cat' ? i : s.x[i]), Y(s.y[i])]);
    if (!pts.length) return;
    let d = '';
    pts.forEach((p, j) => { if (j === 0) d += 'M' + p[0].toFixed(1) + ' ' + p[1].toFixed(1); else if (s.shape === 'hv') d += 'H' + p[0].toFixed(1) + 'V' + p[1].toFixed(1); else d += 'L' + p[0].toFixed(1) + ' ' + p[1].toFixed(1); });
    sv('path', { d, fill: 'none', style: 'stroke:' + s.color + ';stroke-width:' + (o.thin ? 1.5 : 2) + ';stroke-linejoin:round;stroke-linecap:round' + (s.dash ? ';stroke-dasharray:2 4' : '') }, svg);
    if (o.xType !== 'time' && pts.length < 25) pts.forEach(p => sv('circle', { cx: p[0], cy: p[1], r: 3, style: 'fill:' + s.color + ';stroke:var(--surface);stroke-width:1.5' }, svg));
    else { const p = pts[pts.length - 1]; sv('circle', { cx: p[0], cy: p[1], r: 3.5, style: 'fill:' + s.color + ';stroke:var(--surface);stroke-width:2' }, svg); }
  });
  // hover
  const tip = el('div', { class: 'tip' }); host.append(tip);
  const cross = sv('line', { y1: m.t, y2: H - m.b, style: 'stroke:var(--ink-3);display:none' }, svg);
  const dots = o.series.map(s => sv('circle', { r: 4, style: 'fill:' + s.color + ';stroke:var(--surface);stroke-width:2;display:none' }, svg));
  const ov = sv('rect', { x: m.l, y: 0, width: W - m.l - m.r, height: H, fill: 'transparent' }, svg);
  const valFmt = o.fmt || (v => num(v, 2));
  ov.addEventListener('pointermove', ev => {
    const r = svg.getBoundingClientRect(), px = (ev.clientX - r.left) * W / r.width;
    let rows = [], hx = null, lbl = '';
    o.series.forEach((s, k) => {
      let best = -1, bd = Infinity;
      for (const i of vis[k]) { const d = Math.abs(X(o.xType === 'cat' ? i : s.x[i]) - px); if (d < bd) { bd = d; best = i; } }
      if (best < 0 || bd > 30) { dots[k].style.display = 'none'; return; }
      const xx = o.xType === 'cat' ? best : s.x[best];
      if (hx == null) { hx = X(xx); lbl = o.xType === 'time' ? fmtDay(s.x[best]) : o.xType === 'cat' ? s.x[best] : (s.text ? s.text[best] : num(s.x[best], 0) + (o.xUnit || '')); }
      dots[k].setAttribute('cx', X(xx)); dots[k].setAttribute('cy', Y(s.y[best])); dots[k].style.display = '';
      rows.push('<div>' + (multi ? '<i class="k" style="background:' + s.color + '"></i>' + esc(s.name) + ' ' : '') + '<b>' + valFmt(s.y[best]) + '</b></div>');
    });
    if (hx == null) return;
    cross.setAttribute('x1', hx); cross.setAttribute('x2', hx); cross.style.display = '';
    tip.innerHTML = '<div>' + esc(lbl) + '</div>' + rows.join('');
    tip.style.display = 'block';
    const hw = host.clientWidth, tw = tip.offsetWidth, left = hx * hw / W;
    tip.style.left = Math.max(0, Math.min(hw - tw, left + 12 + tw > hw ? left - tw - 12 : left + 12)) + 'px';
    tip.style.top = (host.querySelector('.lgd') ? host.querySelector('.lgd').offsetHeight : 0) + 4 + 'px';
  });
  ov.addEventListener('pointerleave', () => { tip.style.display = 'none'; cross.style.display = 'none'; dots.forEach(d => d.style.display = 'none'); });
}

function histChart(host, moves, today, sd, fmtV, label) {
  host.innerHTML = ''; host.classList.add('chart');
  const W = Math.max(240, host.clientWidth), H = 150, m = { l: 12, r: 12, t: 18, b: 22 };
  const lim = Math.max(...moves.map(Math.abs), Math.abs(today)) * 1.05;
  const nb = 31, bw = 2 * lim / nb, counts = new Array(nb).fill(0);
  moves.forEach(v => counts[Math.min(nb - 1, Math.floor((v + lim) / bw))]++);
  const X = v => m.l + (v + lim) / (2 * lim) * (W - m.l - m.r), cmax = Math.max(...counts);
  const Y = c => H - m.b - c / cmax * (H - m.t - m.b);
  const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, role: 'img', 'aria-label': label }); host.append(svg);
  const pw = (W - m.l - m.r) / nb;
  counts.forEach((c, i) => { if (!c) return; const x = m.l + i * pw + 1, w = Math.min(24, pw - 2), h = H - m.b - Y(c); sv('rect', { x, y: Y(c), width: Math.max(1, w), height: h, rx: Math.min(2, w / 2), style: 'fill:var(--band)' }, svg); });
  for (const k of [-2, -1, 1, 2]) { const x = X(k * sd); if (x < m.l || x > W - m.r) continue; sv('line', { x1: x, x2: x, y1: m.t, y2: H - m.b, style: 'stroke:var(--rule-2);stroke-dasharray:2 3' }, svg); const t = sv('text', { x, y: H - 6, 'text-anchor': 'middle' }, svg); t.textContent = (k > 0 ? '+' : MINUS) + Math.abs(k) + 'σ'; }
  sv('line', { x1: X(0), x2: X(0), y1: H - m.b, y2: H - m.b + 3, style: 'stroke:var(--rule-2)' }, svg);
  const t0 = sv('text', { x: X(0), y: H - 6, 'text-anchor': 'middle' }, svg); t0.textContent = '0';
  sv('line', { x1: m.l, x2: W - m.r, y1: H - m.b, y2: H - m.b, style: 'stroke:var(--rule-2)' }, svg);
  const xt = X(today), col = today < 0 ? 'var(--fall)' : 'var(--rise)';
  sv('line', { x1: xt, x2: xt, y1: m.t - 2, y2: H - m.b, style: 'stroke:' + col + ';stroke-width:2.5;stroke-linecap:round' }, svg);
  const tt = sv('text', { x: xt, y: m.t - 6, 'text-anchor': xt > W * .75 ? 'end' : xt < W * .25 ? 'start' : 'middle', style: 'fill:var(--ink);font-weight:600' }, svg); tt.textContent = 'Today ' + fmtV(today);
}

// ---------- dialog ----------
const dlg = $q('#dlg');
let dlgState = null;
$q('#dlg-x').addEventListener('click', () => dlg.close());
dlg.addEventListener('click', e => { if (e.target === dlg) dlg.close(); });
function rangeSeg(cur, on) {
  const s = el('span', { class: 'seg', role: 'group', 'aria-label': 'History range' });
  for (const [k, l] of [[365, '1Y'], [99999, '5Y']]) { const b = el('button', { type: 'button', 'aria-pressed': String(cur === k) }, l); b.onclick = () => on(k); s.append(b); }
  return s;
}
function openDlg(title, sub, build) {
  $q('#dlg-t').textContent = title; $q('#dlg-s').textContent = sub;
  dlg.showModal();
  dlgState = build; build();
}
function openCell(c) {
  if (c.stale) return openStale(c);
  const s = series(c.hist.id, c.hist.s);
  const f = c.factor || 1;
  const ys = s.y.map(v => v * f);
  const mv = []; for (let i = 1; i < s.y.length; i++) mv.push(c.mode === 'pct' ? (s.y[i] / s.y[i - 1] - 1) * 100 : (s.y[i] - s.y[i - 1]) * (c.unit === 'bp' && c.levelUnit !== 'bp' ? 100 : 1));
  const past = mv.slice(-251, -1);
  let range = 365;
  const sub = c.desk + ' · value date ' + fmtDate(c.date) + ', move since ' + fmtDate(c.prev) + (c.gap > 1 ? ' (market closed in between)' : '');
  openDlg(c.name, sub, () => {
    const b = $q('#dlg-b'); b.innerHTML = '';
    const fl = c.flag && DATA.flags[c.key] ? '<p class="cap" style="margin:0 0 10px"><span class="flag" style="margin:0 6px 0 0">' + c.flag + '</span>' + esc(DATA.flags[c.key].detail) + '</p>' : '';
    b.insertAdjacentHTML('beforeend', fl + '<div class="facts"><div>Latest<b>' + fmtLevel(c, c.value) + '</b></div><div>Today\'s move<b>' + fmtMove(c) + '</b></div><div>In σ<b>' + sgn(c.z, 2) + 'σ</b></div><div>1σ, past year<b>' + (c.unit === '%' ? c.sd.toFixed(2) + '%' : c.unit === 'bp' ? c.sd.toFixed(1) + ' bp' : c.sd.toFixed(c.unit === 'pts' ? 3 : 2)) + '</b></div><div>Reading<b style="font-weight:500">' + words(c.z) + '</b></div></div>');
    const h1 = el('h3', {}, 'History'); h1.append(rangeSeg(range, k => { range = k; dlgState(); })); b.append(h1);
    const c1 = el('div'); b.append(c1);
    lineChart(c1, { series: [{ name: c.short, x: s.x, y: ys, color: 'var(--s1)', shape: s.shape }], xType: 'time', xmin: range < 9999 ? ASOF - range : null, height: 200, fmt: v => fmtLevel(c, v), label: c.name + ' history' });
    b.append(el('h3', {}, 'Today\'s move against the past year\'s daily moves'));
    const c2 = el('div'); b.append(c2);
    histChart(c2, past, mv[mv.length - 1], c.sd, v => (c.unit === '%' ? sgn(v, 2) + '%' : c.unit === 'bp' ? sgn(v, 1) + ' bp' : sgn(v, 2)), 'Distribution of daily moves');
    b.append(el('p', { class: 'cap', style: 'margin-top:6px' }, 'Grey bars count the past 250 daily moves; σ is their root-mean-square size.'));
  });
}
function openCheck(c) {
  const s = series(c.hist.id, c.hist.s);
  let range = 365;
  openDlg(c.name, 'FX sanity check · a level compared with its past year, not a daily move', () => {
    const b = $q('#dlg-b'); b.innerHTML = '';
    b.insertAdjacentHTML('beforeend', '<div class="facts"><div>Today<b>' + num(c.value, 1) + ' ' + c.unit + '</b></div><div>Past-year 5–95% range<b>' + num(c.p5, 1) + ' to ' + num(c.p95, 1) + '</b></div><div>Larger in size than<b>' + c.absPct + '% of days</b></div><div>Reading<b style="font-weight:500">' + (c.absPct >= 90 ? 'high, worth a look' : 'usual') + '</b></div></div>');
    const h1 = el('h3', {}, 'History'); h1.append(rangeSeg(range, k => { range = k; dlgState(); })); b.append(h1);
    const c1 = el('div'); b.append(c1);
    lineChart(c1, { series: [{ name: c.short, x: s.x, y: s.y, color: 'var(--s1)' }], xType: 'time', xmin: range < 9999 ? ASOF - range : null, height: 220, fmt: v => num(v, 1) + ' ' + c.unit, hlines: [{ y: c.p5, label: '5th pct' }, { y: c.p95, label: '95th pct' }], thin: true, label: c.name });
    b.append(el('p', { class: 'cap', style: 'margin-top:6px' }, esc(DATA.charts[c.hist.id].sub)));
  });
}
function openStale(c) {
  const rows = DATA.issues30.filter(i => i[2] === 'vol');
  openDlg(c.name + ': stale print', 'Vol · ' + fmtDate(c.date) + ' · volfeed equity vol surface', () => {
    const b = $q('#dlg-b');
    b.innerHTML = '<div class="facts"><div>Printed<b>' + num(c.value, 2) + '</b></div><div>Change<b>' + fmtMove(c) + '</b></div><div>Stale vol prints, 30 days<b>' + staleVol + '</b></div></div><p class="cap">' + esc(DATA.flags[c.key].detail) + '</p><h3>Vol issues in the last 30 days</h3>' + issueTable(rows);
  });
}
function issueTable(rows) {
  return '<table class="issues"><thead><tr><th>Value date</th><th>Kind</th><th>Series</th><th class="hide-s">Detail</th></tr></thead><tbody>' + rows.map(i => '<tr><td class="num">' + fmtDay(dOf(i[0]), false) + '</td><td>' + esc(i[3]) + '</td><td>' + esc(i[4].length > 28 ? i[4].slice(0, 26) + '…' : i[4]) + '</td><td class="m hide-s">' + esc(i[5]) + '</td></tr>').join('') + '</tbody></table>';
}

// ---------- feed arrivals ----------
const SRC = { nasdaqnordic: 'Nasdaq', ustreasury: 'US Treasury', swedbankers: 'SwedBankers', rateslink: 'Rateslink', bondfeed: 'Bondfeed', volfeed: 'Volfeed', fxfeed: 'FXfeed', riksbank: 'Riksbank', nyfed: 'NY Fed', ecb: 'ECB', emmi: 'EMMI', stoxx: 'Stoxx', spdji: 'S&P DJI', cboe: 'Cboe', cme: 'CME', eurex: 'Eurex' };
const DS = { derivatives_settlement: 'settlement', par_yield_curve: 'par curve', equity_vol_surface: 'vol surface', implied_dividends: 'implied divs', index_dividends: 'dividends', aaa_yield_curve: 'AAA curve', fed_funds_target: 'FF target', govt_bond_prices: 'bond prices', bond_reference: 'bond ref.', daily_settlement: 'settlement', eod_settlement: 'settlement', spx_settlement: 'SPX settle', spot_snapshot: 'spot', fx_reference: 'FX fix', policy_rates: 'policy rate', policy_rate: 'policy rate', govt_yields: 'govt yields', ibor_swaps: 'IBOR swaps', ois_swaps: 'OIS swaps', index_close: 'close', estr: '€STR', sofr: 'SOFR', swestr: 'SWESTR', stibor: 'STIBOR', euribor: 'EURIBOR' };
const shortFeed = tag => { const [s, d] = tag.split('/'); return (SRC[s] || s) + ' ' + (DS[d] || d.replace(/_/g, ' ')); };
const hh = h => { const H = Math.floor(h), M = Math.round((h - H) * 60); const hh2 = H % 24; return String(hh2).padStart(2, '0') + ':' + String(M).padStart(2, '0') + (H >= 24 ? ' +1' : ''); };
function arrivals() {
  const host = $q('#arr'); host.innerHTML = ''; host.classList.add('chart');
  const A = [...DATA.arrivals].sort((a, b) => a.p50_h - b.p50_h);
  const W = Math.max(300, host.clientWidth), rh = 15, H0 = 4 + 22 + A.length * rh;
  const probe = sv('svg', { width: 10, height: 10, style: 'position:absolute;visibility:hidden' }); host.append(probe); const pt = sv('text', {}, probe); let lw = 0; for (const a of A) { pt.textContent = shortFeed(a.tag); lw = Math.max(lw, pt.getComputedTextLength()); } probe.remove();
  const m = { l: Math.ceil(lw) + 12, r: 14, t: 4, b: 22 }, H = H0;
  const x0 = 7, x1 = 25.5, X = h => m.l + (h - x0) / (x1 - x0) * (W - m.l - m.r);
  const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, role: 'img', 'aria-label': 'Feed arrival times today against their usual window' }); host.append(svg);
  const step = W < 500 ? 4 : 2;
  for (let h = 8; h <= 25; h += step) { sv('line', { x1: X(h), x2: X(h), y1: m.t, y2: H - m.b, style: 'stroke:var(--rule)' }, svg); const t = sv('text', { x: X(h), y: H - 6, 'text-anchor': 'middle' }, svg); t.textContent = String(h % 24).padStart(2, '0') + ':00'; }
  A.forEach((a, i) => {
    const y = m.t + i * rh + rh / 2;
    const t = sv('text', { x: m.l - 8, y: y + 3.5, 'text-anchor': 'end' }, svg); t.textContent = shortFeed(a.tag);
    sv('rect', { x: X(a.p10_h), y: y - 3.5, width: Math.max(3, X(a.p90_h) - X(a.p10_h)), height: 7, rx: 3.5, style: 'fill:var(--band)' }, svg);
    const late = a.status !== 'on time';
    sv('circle', { cx: X(a.today_h), cy: y, r: 4, style: 'fill:' + (late ? 'var(--crit)' : 'var(--ink)') + ';stroke:var(--surface);stroke-width:2' }, svg);
  });
  const tip = el('div', { class: 'tip' }); host.append(tip);
  const ov = sv('rect', { x: 0, y: m.t, width: W, height: H - m.t - m.b, fill: 'transparent' }, svg);
  const hl = sv('rect', { x: 0, width: W, height: rh, style: 'fill:var(--ink);opacity:0;pointer-events:none' }, svg); svg.insertBefore(hl, svg.firstChild);
  ov.addEventListener('pointermove', e => {
    const r = svg.getBoundingClientRect(), py = (e.clientY - r.top) * H / r.height, i = Math.floor((py - m.t) / rh), a = A[i]; if (!a) return;
    hl.setAttribute('y', m.t + i * rh); hl.style.opacity = .05;
    tip.innerHTML = '<b>' + esc(a.label) + '</b><div>' + (a.status === 'on time' ? '✓ on time' : a.status) + ', first file ' + hh(a.today_h) + '</div><div>Usual ' + hh(a.p10_h) + '–' + hh(a.p90_h) + ' · publishes ' + a.publish + '</div>';
    tip.style.display = 'block'; tip.style.left = Math.min(host.clientWidth - tip.offsetWidth, Math.max(0, X(a.today_h) * host.clientWidth / W + 12)) + 'px'; tip.style.top = (m.t + i * rh + 16) * r.height / H + 'px';
  });
  ov.addEventListener('pointerleave', () => { tip.style.display = 'none'; hl.style.opacity = 0; });
}

// ---------- issues ----------
const KINDS = ['Stale print', 'Holiday republication', 'Late correction', 'Missing delivery', 'Suspected outlier'];
function issuesChart() {
  const host = $q('#iss'); host.innerHTML = ''; host.classList.add('chart');
  const secs = Object.entries(DATA.recent).sort((a, b) => b[1] - a[1]).map(([s]) => s);
  const SEC = { vol: 'Vol', rates: 'Rates', equity: 'Equities', bonds: 'Bonds', fx: 'FX' };
  const present = KINDS.filter(k => DATA.issues30.some(i => i[3] === k));
  const l = el('div', { class: 'lgd' }); l.innerHTML = present.map((k, j) => '<span><i class="box" style="background:' + SLOT[j] + '"></i>' + k + '</span>').join(''); host.append(l);
  const W = Math.max(260, host.clientWidth), rh = 26, m = { l: 70, r: 34, t: 2, b: 4 }, H = m.t + m.b + secs.length * rh;
  const max = Math.max(...secs.map(s => DATA.recent[s])), X = v => v / max * (W - m.l - m.r);
  const svg = sv('svg', { viewBox: '0 0 ' + W + ' ' + H, height: H, role: 'img', 'aria-label': 'Issues in the last 30 days by section and kind' }); host.append(svg);
  const tip = el('div', { class: 'tip' }); host.append(tip);
  secs.forEach((s, i) => {
    const y = m.t + i * rh + 5, h = 16;
    const t = sv('text', { x: m.l - 8, y: y + 12, 'text-anchor': 'end', style: 'fill:var(--ink)' }, svg); t.textContent = SEC[s] || s;
    let x = m.l;
    present.forEach((k, j) => {
      const n = DATA.issues30.filter(r => r[2] === s && r[3] === k).length; if (!n) return;
      const w = X(n);
      const r = sv('rect', { x: x, y, width: Math.max(1, w - 2), height: h, rx: 2, style: 'fill:' + SLOT[j] }, svg);
      r.addEventListener('pointerenter', () => { tip.innerHTML = '<b>' + (SEC[s] || s) + '</b><div>' + k + ': ' + n + '</div>'; tip.style.display = 'block'; tip.style.left = Math.min(host.clientWidth - 150, (x + w / 2) * host.clientWidth / W) + 'px'; tip.style.top = (l.offsetHeight + y + 20) + 'px'; });
      r.addEventListener('pointerleave', () => tip.style.display = 'none');
      x += w;
    });
    const v = sv('text', { x: x + 4, y: y + 12, style: 'fill:var(--ink);font-weight:600' }, svg); v.textContent = DATA.recent[s];
  });
}

// ---------- detail tabs ----------
let RANGE = 365;
const cs = (id, opts = {}) => ({ id, ...opts });
const TABS = {
  rates: { label: 'Rates', table: ratesTable, charts: [cs('pol-SEK'), cs('pol-EUR'), cs('pol-USD'), cs('govt10'), cs('govt', { logx: true }), cs('slope'), cs('basis'), cs('ois-SEK'), cs('ois-EUR'), cs('ois-USD')] },
  bonds: { label: 'Bonds', table: bondsTable, charts: [] },
  equity: { label: 'Equities', table: () => snapTable(DATA.snap.equity), charts: [cs('eq-level'), cs('eq-dd'), cs('eq-corr'), cs('ivrv-SX5E'), cs('ivrv-SPX'), cs('ivrv-OMXS30'), cs('idiv-SX5E'), cs('idiv-SPX'), cs('idiv-OMXS30')] },
  vol: { label: 'Vol', table: null, charts: ['SX5E', 'SPX', 'OMXS30'].flatMap(g => [{ head: g }, cs('term-' + g), cs('smile-' + g, { xUnit: '%' }), cs('atmh-' + g), cs('skew-' + g)]) },
  fx: { label: 'FX', table: () => snapTable(DATA.snap.fx), charts: [cs('fx-EURSEK'), cs('fx-EURUSD'), cs('fx-USDSEK'), cs('fx-rv'), cs('fx-tri'), cs('fx-ecb')] },
  dq: { label: 'Data quality', table: dqTable, charts: [] },
};
function chg(v, kind) { if (v == null) return '–'; return kind === 'rate' ? sgn(v, 1) : kind === 'vol' ? sgn(v, 2) : sgn(v, 2) + '%'; }
function snapTable(rows) {
  const unit = k => k === 'rate' ? 'bp' : k === 'vol' ? 'pts' : '%';
  return '<table><thead><tr><th>Market</th><th class="n">Latest</th><th class="n">1 day</th><th class="n">1 week</th><th class="n hide-s">1 month</th><th class="hide-s">Value date</th><th class="hide-s">Source</th></tr></thead><tbody>' +
    rows.map(r => '<tr><td>' + esc(r.label) + (r.behind ? '<span class="flag">' + r.behind + ' day behind</span>' : '') + '</td><td class="n">' + (r.kind === 'rate' ? num(r.value, 3) + '%' : r.kind === 'fx' ? num(r.value, 4) : num(r.value, 2)) + '</td>' +
      r.chg.map((v, i) => '<td class="n' + (i === 2 ? ' hide-s' : '') + '">' + chg(v, r.kind) + (r.kind === 'rate' ? ' bp' : r.kind === 'vol' ? ' pt' : '') + '</td>').join('') + '<td class="m hide-s">' + fmtDay(dOf(r.date), false) + '</td><td class="m hide-s">' + esc(r.source) + '</td></tr>').join('') + '</tbody></table>';
}
function ratesTable() { return snapTable(DATA.snap.rates); }
function bondsTable() {
  return '<table><thead><tr><th>Bond</th><th class="n hide-s">Coupon</th><th class="n">Maturity</th><th class="n">Clean</th><th class="n">1 day</th><th class="n">Yield</th><th>Past year</th></tr></thead><tbody>' +
    DATA.snap.bonds.map(b => '<tr><td>' + esc(b.bond) + '</td><td class="n hide-s">' + b.coupon.toFixed(2) + '%</td><td class="n">' + MON[+b.maturity.slice(5, 7) - 1] + ' ' + b.maturity.slice(0, 4) + '</td><td class="n">' + num(b.clean, 3) + '</td><td class="n">' + sgn(b.chg, 3) + '</td><td class="n">' + num(b.ytm, 3) + '%</td><td class="spark" data-bond="' + esc(b.bond) + '" data-ccy="' + b.ccy + '" style="width:30%"></td></tr>').join('') + '</tbody></table>';
}
function dqTable() {
  return '<div class="sec-h"><h2>Issues in the last 30 days</h2><p class="cap">Newest first.</p></div>' + issueTable(DATA.issues30) +
    '<div class="sec-h" style="margin-top:18px"><h2>Datasets</h2><p class="cap">Five years of vendor files per dataset, with issues logged over the whole history.</p></div>' +
    '<table><thead><tr><th>Dataset</th><th class="n hide-s">Records</th><th class="hide-s">First</th><th>Last</th><th class="n">Missing</th><th class="n hide-s">Corrections</th><th class="n hide-s">Outliers</th><th class="n">Stale</th><th class="n hide-s">Holiday</th></tr></thead><tbody>' +
    DATA.inventory.map(r => '<tr><td>' + esc(shortFeed(r.tag)) + '</td><td class="n hide-s">' + r.records.toLocaleString('en-GB') + '</td><td class="m hide-s">' + r.first + '</td><td class="m">' + fmtDay(dOf(r.last), false) + '</td><td class="n">' + r.missing + '</td><td class="n hide-s">' + r.corrections + '</td><td class="n hide-s">' + r.outliers + '</td><td class="n">' + r.stale + '</td><td class="n hide-s">' + r.holiday + '</td></tr>').join('') + '</tbody></table>';
}
function sparks(panel) {
  for (const td of panel.querySelectorAll('td.spark')) {
    const s = series('bonds-' + td.dataset.ccy, td.dataset.bond); td.innerHTML = '';
    const d = el('div'); td.append(d);
    lineChart(d, { series: [{ name: td.dataset.bond, x: s.x, y: s.y, color: 'var(--s1)' }], xType: 'time', xmin: ASOF - 365, height: 54, thin: true, fmt: v => num(v, 3), label: td.dataset.bond + ' clean price, past year' });
    d.querySelector('svg').querySelectorAll('text').forEach(t => t.remove());
  }
}
function renderTab(key) {
  const T = TABS[key], p = $q('#tp-' + key);
  p.innerHTML = '';
  if (T.table) p.append(el('div', { class: 'tbl-wrap' }, T.table()));
  if (T.charts.length) {
    const g = el('div', { class: 'charts' }); p.append(g);
    for (const c of T.charts) {
      if (c.head) { g.append(el('div', { class: 'grp-h' }, c.head)); continue; }
      const ch = DATA.charts[c.id]; if (!ch) continue;
      const box = el('div', { class: 'ch' });
      box.innerHTML = '<h3>' + esc(ch.title) + (ch.unit ? ' <span style="font-weight:400;color:var(--ink-2)">(' + esc(ch.unit.trim()) + ')</span>' : '') + '</h3><p class="cap">' + esc(ch.sub || '') + '</p>';
      const host = el('div'); box.append(host); g.append(box);
      const isNum = ch.kind === 'curve' && typeof ch.series[0].x[0] === 'number';
      lineChart(host, { series: ch.series.map(s => ({ name: s.name, x: s.x, y: s.y, color: SLOT[s.slot % 5], dash: s.dash, shape: s.shape, text: s.text })), xType: ch.kind === 'time' ? 'time' : isNum ? 'num' : 'cat', xmin: ch.kind === 'time' && RANGE < 9999 ? ASOF - RANGE : null, logx: c.logx, xUnit: c.xUnit, height: 180, fmt: v => num(v, Math.abs(v) >= 100 ? 1 : 2) + (ch.unit === '%' ? '%' : ch.unit ? ' ' + ch.unit : ''), label: ch.title });
    }
  }
  sparks(p);
}
let current = 'rates';
{
  const tabs = $q('#tabs'), panels = $q('#panels');
  Object.entries(TABS).forEach(([k, T]) => {
    const b = el('button', { type: 'button', class: 'tab', role: 'tab', id: 'tab-' + k, 'aria-controls': 'tp-' + k, 'aria-selected': String(k === current), tabindex: k === current ? '0' : '-1' }, T.label);
    b.onclick = () => select(k);
    b.onkeydown = e => { const ks = Object.keys(TABS), i = ks.indexOf(k); if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { const n = ks[(i + (e.key === 'ArrowRight' ? 1 : ks.length - 1)) % ks.length]; select(n); $q('#tab-' + n).focus(); } };
    tabs.insertBefore(b, $q('#rng'));
    panels.append(el('div', { class: 'tabpanel', role: 'tabpanel', id: 'tp-' + k, 'aria-labelledby': 'tab-' + k, hidden: k === current ? null : '' }));
  });
  for (const b of $q('#rng').querySelectorAll('button')) b.onclick = () => { RANGE = +b.dataset.r; $q('#rng').querySelectorAll('button').forEach(x => x.setAttribute('aria-pressed', String(x === b))); renderTab(current); };
}
function select(k) {
  current = k;
  for (const b of document.querySelectorAll('.tab')) { const on = b.id === 'tab-' + k; b.setAttribute('aria-selected', String(on)); b.tabIndex = on ? 0 : -1; }
  for (const p of document.querySelectorAll('.tabpanel')) p.hidden = p.id !== 'tp-' + k;
  renderTab(k);
}
function renderAll() { arrivals(); issuesChart(); renderTab(current); if (dlg.open && dlgState) dlgState(); }
renderAll();
let rt; addEventListener('resize', () => { clearTimeout(rt); rt = setTimeout(renderAll, 150); });
$q('#arr-cap').textContent = (onTime === nArr ? 'All ' + nArr + ' feeds arrived on time.' : onTime + ' of ' + nArr + ' feeds on time.') + ' Dot: today\'s first file; grey bar: the usual window (10th to 90th percentile), Stockholm time.';
$q('#iss-h').textContent = recentN + ' issues in the last 30 days';
{
  const miss = DATA.issues30.filter(i => i[3] === 'Missing delivery');
  const n = ['No', 'One', 'Two', 'Three', 'Four'][miss.length] || String(miss.length);
  $q('#iss-cap').textContent = (staleVol ? staleVol + ' are stale vol prints, each a single surface point. ' : '') +
    n + ' missing deliver' + (miss.length === 1 ? 'y' : 'ies') + (miss.length ? ', ' + miss.slice(0, 3).map(i => shortFeed(i[1]) + ' on ' + fmtDay(dOf(i[0]), false)).join('; ') : '') + '.';
}
$q('#iss-list').innerHTML = issueTable(DATA.issues30.slice(0, 6));


(() => {
  const meta = document.querySelector('meta[name="color-scheme"]');
  const apply = v => { meta.content = v || "light"; };
  document.getElementById("theme").addEventListener("click", () => {
    const next = meta.content === "dark" ? null : "dark";   // only dark is stored
    try { next ? localStorage.setItem("color-scheme", next) : localStorage.removeItem("color-scheme"); } catch (e) {}
    apply(next);
  });
  addEventListener("storage", e => { if (e.key === "color-scheme") apply(e.newValue); });
})();
