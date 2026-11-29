"use strict";
/* Market data monitor. All numbers come from DATA (built from data/raw). */
const PAL = {
  light: ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"],
  dark:  ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"],
};
const SEQ = {
  light: ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"],
  dark:  ["#0f2c52", "#0f4a96", "#1b64be", "#257de0", "#519ced", "#84b9f3", "#cce3fd"],
};
const INK = {
  light: { ink: "#14212A", ink2: "#55646C", grid: "#E2E7E5", axis: "#BAC4C1", paper: "#EEF1F0", surface: "#FFFFFF" },
  dark:  { ink: "#E1E7E4", ink2: "#97A4AA", grid: "#243037", axis: "#46535B", paper: "#131A1F", surface: "#1A2329" },
};
const FONT = '"Schibsted Grotesk", system-ui, -apple-system, "Segoe UI", sans-serif';
const SECTIONS = [
  { id: "check", title: "Morning check" },
  { id: "rates", title: "Rates", intro: "Policy rates, overnight fixings, IBOR, OIS and government curves for SEK, EUR and USD. Levels in percent, changes in basis points." },
  { id: "bonds", title: "Bonds", intro: "Swedish and German government bonds from bondfeed. Yield is solved here from the vendor's clean price and accrued interest, with annual coupons and continuous compounding." },
  { id: "equity", title: "Equities", intro: "Closes, dividends and option-implied dividends for the Euro Stoxx 50, S&P 500 and OMX Stockholm 30. Index changes in percent, vol changes in vol points." },
  { id: "vol", title: "Vol surfaces", intro: "End-of-day implied vol from volfeed: nine expiries from one week to two years, strikes from 60% to 140% of spot." },
  { id: "fx", title: "FX", intro: "The fxfeed 15:00 Stockholm snapshot and the ECB reference rates. Changes in percent." },
  { id: "quality", title: "Data quality", intro: "Every issue the checks found in the raw layer, newest first. Charts hide suspected outliers; this log keeps them." },
];
const KIND_ORDER = ["Missing delivery", "Late correction", "Suspected outlier", "Stale print", "Holiday republication"];
const RANGES = [["3M", 3], ["1Y", 12], ["3Y", 36], ["All", 0]];

/* ---------------- color scheme ---------------- */
const meta = document.querySelector('meta[name="color-scheme"]');
const mq = matchMedia("(prefers-color-scheme: dark)");
const scheme = () => meta.content === "dark" ? "dark" : meta.content === "light" ? "light" : (mq.matches ? "dark" : "light");
function toggleScheme() {
  const target = scheme() === "dark" ? "light" : "dark";
  const sys = mq.matches ? "dark" : "light";
  try { target === sys ? localStorage.removeItem("color-scheme") : localStorage.setItem("color-scheme", target); } catch (e) {}
  meta.content = target === sys ? "light dark" : target;
  repaint();
}
mq.addEventListener("change", repaint);
addEventListener("storage", e => { if (e.key === "color-scheme") { meta.content = e.newValue ?? "light dark"; repaint(); } });

/* ---------------- helpers ---------------- */
const $ = (sel, root = document) => root.querySelector(sel);
const el = (tag, attrs = {}, ...kids) => {
  const n = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (v == null || v === false) continue;
    if (k === "class") n.className = v; else if (k === "html") n.innerHTML = v; else if (k === "style") n.style.cssText = v;
    else n.setAttribute(k, v === true ? "" : v);
  }
  for (const k of kids.flat()) if (k != null) n.append(k.nodeType ? k : document.createTextNode(k));
  return n;
};
const fmtN = (v, d) => v == null ? "–" : v.toLocaleString("en-GB", { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtS = (v, d) => v == null ? "–" : (v > 0 ? "+" : v < 0 ? "−" : "") + fmtN(Math.abs(v), d);
const D = s => new Date(s + "T00:00:00Z");
const longDate = s => D(s).toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric", timeZone: "UTC" });
const weekday = s => D(s).toLocaleDateString("en-GB", { weekday: "long", timeZone: "UTC" });
const shortDate = s => D(s).toLocaleDateString("en-GB", { day: "numeric", month: "short", year: "numeric", timeZone: "UTC" });
const hhmm = h => { const m = Math.round(h * 60); const hh = Math.floor(m / 60) % 24, mm = m % 60; return String(hh).padStart(2, "0") + ":" + String(mm).padStart(2, "0"); };
const ICON = {
  good: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M3 8.5l3 3 7-7" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"/></svg>',
  warn: '<svg viewBox="0 0 16 16" aria-hidden="true"><path d="M8 1.8l6.6 12H1.4z" fill="currentColor"/><path d="M8 6.2v3.6M8 11.6v.3" stroke="var(--surface)" stroke-width="1.8" stroke-linecap="round"/></svg>',
  bad: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="6.6" fill="currentColor"/><path d="M5.6 5.6l4.8 4.8M10.4 5.6l-4.8 4.8" stroke="var(--surface)" stroke-width="1.8" stroke-linecap="round"/></svg>',
  idle: '<svg viewBox="0 0 16 16" aria-hidden="true"><circle cx="8" cy="8" r="5.6" fill="none" stroke="currentColor" stroke-width="1.6"/></svg>',
};
const badge = (cls, text) => el("span", { class: "badge " + cls, html: ICON[cls] + "<span>" + text + "</span>" });

/* ---------------- navigation ---------------- */
const recent = DATA.recent || {};
function buildNav() {
  const ol = $("#nav");
  for (const s of SECTIONS) {
    const n = recent[s.id] || 0;
    const a = el("a", { href: "#" + s.id, "data-id": s.id }, el("span", {}, s.title),
      n && s.id !== "quality" ? el("span", { class: "count num", "aria-label": n + " issues in the last 30 days", title: n + " issues in the last 30 days" }, String(n)) : null);
    ol.append(el("li", {}, a));
  }
  $("#asof-short").textContent = "Data for " + shortDate(DATA.asof);
  $("#built").textContent = DATA.generated;
  $("#theme-btn").addEventListener("click", toggleScheme);
}
const views = {};
function show(id) {
  if (!SECTIONS.some(s => s.id === id)) id = "check";
  for (const a of document.querySelectorAll(".nav a")) a.toggleAttribute("aria-current", false), a.dataset.id === id && a.setAttribute("aria-current", "page");
  for (const [k, v] of Object.entries(views)) v.hidden = k !== id;
  if (!views[id]) { views[id] = BUILD[id](); $("#main").append(views[id]); }
  views[id].hidden = false;
  document.title = SECTIONS.find(s => s.id === id).title + " · Market data monitor";
  wake(id);
}
addEventListener("hashchange", () => { show(location.hash.slice(1)); scrollTo(0, 0); });

/* ---------------- chart engine ---------------- */
const charts = new Map();           // id -> {spec, node, section, visible, stale}
const rangeOf = {};                 // section -> months (0 = all)
const io = new IntersectionObserver(entries => {
  for (const e of entries) {
    const c = charts.get(e.target.dataset.chart);
    c.visible = e.isIntersecting;
    if (c.visible && c.stale) draw(c);
  }
}, { rootMargin: "300px 0px" });

function figure(spec, section) {
  const plot = el("div", { class: "plot", "data-chart": spec.id, role: "img", "aria-label": spec.title + ". " + (spec.sub || ""),
    style: "--h:" + (spec.height || (spec.kind === "heat" ? 360 : 300)) + "px" });
  const node = el("figure", { class: "fig" + (spec.wide ? " wide" : ""), "data-group": spec.group || null },
    el("figcaption", {}, el("h3", {}, spec.title), spec.sub ? el("p", {}, spec.sub) : null),
    plot, el("p", { class: "src" }, "Source: " + spec.source));
  charts.set(spec.id, { spec, node: plot, section, visible: false, stale: true });
  return node;
}
function wake(section) {
  for (const c of charts.values()) if (c.section === section && !c.watched) { io.observe(c.node); c.watched = true; }
}
function repaint() { for (const c of charts.values()) { c.stale = true; if (c.visible && !c.node.closest("[hidden]")) draw(c); } }
function restale(section) { for (const c of charts.values()) if (c.section === section) { c.stale = true; if (c.visible && !c.node.closest("[hidden]")) draw(c); } }

function lowerBound(xs, v) { let lo = 0, hi = xs.length; while (lo < hi) { const m = (lo + hi) >> 1; xs[m] < v ? lo = m + 1 : hi = m; } return lo; }
function windowStart(spec, months) {
  const end = spec.series.reduce((m, s) => s.x.length && s.x[s.x.length - 1] > m ? s.x[s.x.length - 1] : m, "");
  const first = spec.series.reduce((m, s) => s.x.length && s.x[0] < m ? s.x[0] : m, "9999");
  if (!months) return [first, end];
  const d = D(end); d.setUTCMonth(d.getUTCMonth() - months);
  const st = d.toISOString().slice(0, 10);
  return [st < first ? first : st, end];
}
function yExtent(series, x0, x1) {
  let lo = Infinity, hi = -Infinity;
  for (const s of series) {
    const i0 = x0 == null ? 0 : lowerBound(s.x, x0), i1 = x1 == null ? s.y.length : lowerBound(s.x, x1 + "~");
    for (let i = i0; i < i1; i++) { const v = s.y[i]; if (v == null) continue; if (v < lo) lo = v; if (v > hi) hi = v; }
  }
  if (!isFinite(lo)) return [0, 1];
  const pad = (hi - lo || Math.abs(hi) || 1) * 0.08;
  return [lo - pad, hi + pad];
}
function digits(lo, hi, unit) {
  const r = Math.max(Math.abs(lo), Math.abs(hi));
  if (unit === " bp" || unit === " pips") return 1;
  return r < 10 ? 3 : r < 100 ? 2 : 1;
}
function endLabels(spec, xs, yr, T, height) {
  // direct labels at each series' end, nudged apart so they never collide
  const h = height - 40 - 34;
  const pts = spec.series.map((s, i) => {
    let j = s.y.length - 1; while (j >= 0 && s.y[j] == null) j--;
    return { i, x: xs ? xs(s, j) : s.x[j], y: s.y[j], name: s.name.replace(/, \d.*$/, "") };
  }).filter(p => p.y != null);
  const toPx = y => (y - yr[0]) / (yr[1] - yr[0]) * h, toY = p => yr[0] + p / h * (yr[1] - yr[0]);
  pts.sort((a, b) => a.y - b.y);
  let prev = -Infinity;
  for (const p of pts) { p.px = Math.max(toPx(p.y), prev + 14); prev = p.px; }
  const over = prev - h; if (over > 0) for (const p of pts) p.px -= over;
  return pts.map(p => ({ x: p.x, y: toY(p.px), text: p.name, showarrow: false, xanchor: "left", xshift: 7, yanchor: "middle",
    font: { size: 12, color: T.ink2, family: FONT } }));
}
function baseLayout(T, height, spec) {
  return {
    height, autosize: true, font: { family: FONT, size: 12, color: T.ink2 },
    paper_bgcolor: "rgba(0,0,0,0)", plot_bgcolor: "rgba(0,0,0,0)",
    margin: { l: 52, r: 16, t: 40, b: 34 },
    hoverlabel: { bgcolor: T.surface, bordercolor: T.axis, font: { family: FONT, color: T.ink, size: 12 } },
    showlegend: spec.series && spec.series.length > 1,
    legend: { orientation: "h", x: 0, xanchor: "left", y: 1.02, yanchor: "bottom", font: { color: T.ink2, size: 12 }, itemclick: "toggle", itemdoubleclick: "toggleothers" },
    xaxis: { gridcolor: T.grid, linecolor: T.axis, tickcolor: T.axis, zeroline: false, showline: true, ticks: "outside", ticklen: 4, automargin: true },
    yaxis: { gridcolor: T.grid, zeroline: !!spec.zero, zerolinecolor: T.axis, zerolinewidth: 1, showline: false, ticksuffix: spec.unit === "%" ? "%" : "", automargin: true },
  };
}
function draw(c) {
  const spec = c.spec, s = scheme(), T = INK[s], P = PAL[s];
  const height = spec.height || (spec.kind === "heat" ? 360 : 300);
  const L = baseLayout(T, height, spec);
  let traces = [];
  const unit = spec.unit || "";
  const nameOf = i => spec.series[i].name;
  if (spec.kind === "time") {
    const [x0, x1] = windowStart(spec, rangeOf[c.section] ?? 12);
    const yr = yExtent(spec.series, x0, x1);
    const dg = digits(yr[0], yr[1], unit);
    traces = spec.series.map(sr => ({
      type: "scattergl" in Plotly.PlotSchema.get().traces && sr.x.length > 4000 ? "scattergl" : "scatter",
      mode: "lines", name: sr.name, x: sr.x, y: sr.y,
      line: { color: P[sr.slot], width: 2, shape: sr.shape || "linear", dash: sr.dash || "solid" },
      hovertemplate: "%{y:." + dg + "f}" + unit + "<extra>" + sr.name + "</extra>",
    }));
    Object.assign(L.xaxis, { type: "date", range: [x0, x1], hoverformat: "%a %-d %b %Y" });
    Object.assign(L.yaxis, { range: yr });
    L.hovermode = "x unified";
    if (spec.series.length >= 2 && spec.series.length <= 4 && !spec.legend_only) {
      L.annotations = endLabels(spec, null, yr, T, height);
      L.margin.r = 14 + 7 * Math.max(...L.annotations.map(a => a.text.length));
    }
  } else if (spec.kind === "curve") {
    const yr = yExtent(spec.series);
    const dg = digits(yr[0], yr[1], unit);
    traces = spec.series.map(sr => ({
      type: "scatter", mode: "lines+markers", name: sr.name, x: sr.x, y: sr.y, text: sr.text,
      line: { color: P[sr.slot], width: 2 }, marker: { size: 7, color: P[sr.slot], line: { color: T.paper, width: 2 } },
      hovertemplate: (sr.text ? "%{text}: " : "") + "%{y:." + dg + "f}" + unit + "<extra>" + sr.name + "</extra>",
    }));
    Object.assign(L.yaxis, { range: yr });
    L.hovermode = spec.logx ? "closest" : "x unified";
    if (spec.logx) Object.assign(L.xaxis, { type: "log", tickvals: [0.25, 0.5, 1, 2, 5, 10, 20, 30], ticktext: ["3M", "6M", "1Y", "2Y", "5Y", "10Y", "20Y", "30Y"] });
    else {
      const cats = [...new Set(spec.series.flatMap(s => s.x.map(String)))];
      if (cats.every(c => /^-?\d+(\.\d+)?$/.test(c))) cats.sort((a, b) => a - b);
      L.xaxis.categoryorder = "array"; L.xaxis.categoryarray = cats;
      traces.forEach(t => t.x = t.x.map(String));
    }
    if (!spec.logx) Object.assign(L.xaxis, { type: "category", title: spec.xunit ? { text: "strike, " + spec.xunit, font: { size: 12 } } : undefined });
    if (spec.xunit) L.xaxis.ticksuffix = "%";
  } else if (spec.kind === "bar") {
    const sr = spec.series[0];
    traces = [{ type: "bar", x: sr.x, y: sr.y, name: sr.name, marker: { color: P[sr.slot] },
      hovertemplate: "%{x|%b %Y}: %{y:.1f}" + unit + "<extra></extra>" }];
    Object.assign(L.xaxis, { type: "date" });
    L.barcornerradius = 3; L.bargap = 0.3; L.showlegend = false; L.margin.t = 12;
  } else if (spec.kind === "stack") {
    traces = spec.series.map(sr => ({ type: "bar", name: sr.name, x: sr.x, y: sr.y, marker: { color: P[sr.slot], line: { color: T.paper, width: 1.5 } },
      hovertemplate: "%{y}<extra>" + sr.name + "</extra>" }));
    L.barmode = "stack"; L.bargap = 0.25; L.hovermode = "x unified"; Object.assign(L.xaxis, { type: "category" });
  } else if (spec.kind === "heat") {
    const ramp = SEQ[s], H = spec.heat;
    const zero = unit === " issues";
    const scale = zero ? [[0, T.paper], [1e-6, ramp[0]], ...ramp.slice(1).map((c, i) => [(i + 1) / (ramp.length - 1), c])]
      : ramp.map((c, i) => [i / (ramp.length - 1), c]);
    traces = [{ type: "heatmap", x: H.x, y: H.y, z: H.z, colorscale: scale, xgap: zero ? 1 : 2, ygap: zero ? 1 : 2,
      hovertemplate: "%{y}, %{x}: %{z}" + unit + "<extra></extra>",
      colorbar: { thickness: 10, outlinewidth: 0, tickfont: { color: T.ink2, size: 11 }, ticksuffix: unit === "%" ? "%" : "", len: 0.9 } }];
    L.showlegend = false; L.margin.t = 8;
    Object.assign(L.xaxis, { type: "category", showgrid: false, showline: false, ticks: "" });
    Object.assign(L.yaxis, { type: "category", showgrid: false, autorange: "reversed", ticksuffix: "" });
    if (zero) { L.margin.l = 200; L.plot_bgcolor = T.paper; }
  }
  Plotly.react(c.node, traces, L, { displayModeBar: false, responsive: true });
  c.stale = false;
}

/* ---------------- shared view parts ---------------- */
function head(sec) {
  return el("div", { class: "view-head" }, el("h2", {}, sec.title), sec.intro ? el("p", {}, sec.intro) : null);
}
function view(id) { return el("section", { class: "view", id: "view-" + id, "aria-labelledby": "h-" + id }); }
function seg(name, label, options, value, onchange) {
  const fs = el("fieldset", { class: "seg" }, el("legend", {}, label));
  const opts = el("div", { class: "opts" });
  for (const [txt, v] of options) {
    const inp = el("input", { type: "radio", name, value: String(v), checked: v === value });
    inp.addEventListener("change", () => onchange(v));
    opts.append(el("label", {}, inp, el("span", {}, txt)));
  }
  fs.append(opts);
  return fs;
}
function rangeControl(section) {
  rangeOf[section] = 12;
  return seg("range-" + section, "History", RANGES, 12, v => { rangeOf[section] = v; restale(section); });
}
function tableWrap(captionText, sub, headRow, rows, opts = {}) {
  const id = "cap-" + Math.random().toString(36).slice(2, 8);
  const t = el("table", {}, el("caption", { id }, captionText, sub ? el("small", {}, sub) : null),
    el("thead", {}, el("tr", {}, headRow.map(h => el("th", { scope: "col", class: h.r ? "r" : null }, h.t)))), el("tbody", {}, rows));
  return el("div", { class: "table-wrap" + (opts.short ? " short" : "") + (opts.deferred ? " deferred" : ""), tabindex: "0", role: "region", "aria-labelledby": id }, t);
}
function snapshot(rows) {
  const unit = { rate: ["%", "bp", 1, 3], level: ["", "%", 2, 2], vol: ["%", "pts", 2, 2], fx: ["", "%", 2, 4] };
  const body = rows.map(r => {
    const [u, cu, cd, vd] = unit[r.kind];
    const late = r.behind > 1;
    return el("tr", {},
      el("th", { scope: "row" }, r.label),
      el("td", { class: "r" }, fmtN(r.value, vd) + u),
      el("td", {}, late ? badge("warn", shortDate(r.date) + ", " + r.behind + " days behind") : el("span", { class: "num" }, shortDate(r.date))),
      ...r.chg.map(c => el("td", { class: "r" + (c === 0 ? " zero" : "") }, fmtS(c, cd) + (c == null ? "" : (cu === "%" ? "%" : " " + cu)))),
      el("td", { class: "muted" }, r.source));
  });
  return tableWrap("Latest values", "Changes are measured against the last value on or before one day, one week and one month earlier.",
    [{ t: "Series" }, { t: "Last", r: 1 }, { t: "Value date" }, { t: "1 day", r: 1 }, { t: "1 week", r: 1 }, { t: "1 month", r: 1 }, { t: "Source" }], body, { short: true });
}
function chartGrid(specs, section) {
  return el("div", { class: "charts" }, specs.map(s => figure(s, section)));
}

/* ---------------- views ---------------- */
const BUILD = {};
BUILD.check = () => {
  const v = view("check");
  const A = DATA.arrivals, asof = DATA.asof;
  const late = A.filter(a => a.status === "late"), miss = A.filter(a => a.status === "missing"), due = A.filter(a => a.status !== "not due");
  const lastWeek = DATA.issues.filter(i => i[0] > (() => { const d = D(asof); d.setUTCDate(d.getUTCDate() - 7); return d.toISOString().slice(0, 10); })());
  let verdict;
  if (!late.length && !miss.length) verdict = [el("b", {}, "All " + due.length + " feeds arrived inside their usual window."), " "];
  else verdict = [el("b", {}, (late.length ? late.length + " late" : "") + (late.length && miss.length ? ", " : "") + (miss.length ? miss.length + " missing" : "") + " out of " + due.length + " feeds."), " "];
  verdict.push(lastWeek.length + " issues logged in the past week, " + lastWeek.filter(i => i[3] === "Missing delivery" || i[3] === "Suspected outlier").length + " of them missing files or suspected bad prints.");
  v.append(el("div", {}, el("h2", { class: "day", id: "h-check" }, el("span", { class: "weekday" }, weekday(asof)), longDate(asof)),
    el("p", { class: "verdict" }, verdict)));

  // delivery board
  const H0 = 6, H1 = 26, pct = h => ((Math.min(Math.max(h, H0), H1) - H0) / (H1 - H0) * 100).toFixed(2) + "%";
  const board = el("div", { class: "board play" });
  board.append(el("div", { class: "board-head" },
    el("div", {}, el("h3", { class: "block" }, "Deliveries"),
      el("p", { class: "block-sub" }, "First file per feed, Stockholm time. Feeds after midnight belong to the same business day.")),
    el("div", { class: "legend-inline", "aria-hidden": "true" },
      el("span", {}, el("i", { class: "key-band" }), "Usual window, 10th to 90th percentile"),
      el("span", {}, el("i", { class: "key-mid" }), "Median"),
      el("span", {}, el("i", { class: "key-dot" }), "Today"))));
  const ticks = el("div", { class: "ticks" });
  for (let h = H0; h <= H1; h += 2) ticks.append(el("span", { style: "left:" + pct(h) }, hhmm(h)));
  const rows = el("ol", { class: "rows" });
  rows.append(el("li", { class: "axis", "aria-hidden": "true" }, el("span"), ticks, el("span")));
  A.forEach((a, i) => {
    const track = el("div", { class: "track", "aria-hidden": "true" });
    for (let h = H0 + 2; h < H1; h += 2) track.append(el("i", { class: "grid", style: "left:" + pct(h) }));
    track.append(el("i", { class: "win", style: "left:" + pct(a.p10_h) + ";width:calc(" + pct(a.p90_h) + " - " + pct(a.p10_h) + ")" }));
    track.append(el("i", { class: "mid", style: "left:" + pct(a.p50_h) }));
    if (a.today_h != null) track.append(el("i", { class: "dot", style: "left:" + pct(a.today_h) + ";--i:" + i }));
    const st = a.status === "on time" ? badge("good", "On time") : a.status === "late" ? badge("warn", "Late") : a.status === "missing" ? badge("bad", "Missing") : badge("idle", "Not due");
    const [src, ...rest] = a.label.split(" ");
    rows.append(el("li", { class: "row", "data-status": a.status, style: "--i:" + i,
      "aria-label": a.label + ": " + (a.today_h != null ? "arrived " + hhmm(a.today_h) : "no file") + ", usual window " + hhmm(a.p10_h) + " to " + hhmm(a.p90_h) + ", " + a.status },
      el("span", { class: "name", title: a.tag }, rest.join(" "), " ", el("small", {}, src)), track,
      el("span", { class: "status", style: "--i:" + i }, el("span", { class: "t muted" }, a.today_h != null ? hhmm(a.today_h) : ""), st)));
  });
  board.append(rows);
  v.append(board);

  // past week issues
  const body = lastWeek.slice(0, 40).map(i => el("tr", {}, el("td", { class: "num" }, shortDate(i[0])), el("td", {}, i[1].replace("/", " ")),
    el("td", {}, i[3]), el("td", { class: "trunc", title: i[4] }, i[4]), el("td", { class: "wrap" }, i[5])));
  v.append(tableWrap("Issues in the past week", lastWeek.length ? "Newest first. The full log is under Data quality." : "No issues logged in the past week.",
    [{ t: "Value date" }, { t: "Dataset" }, { t: "Kind" }, { t: "Series" }, { t: "What happened" }], body));

  // inventory
  const inv = DATA.inventory.slice().sort((a, b) => a.section.localeCompare(b.section) || a.tag.localeCompare(b.tag));
  const num = (v, cls = "") => el("td", { class: "r " + cls + (v === 0 ? " zero" : "") }, fmtN(v, 0));
  const ib = inv.map(r => el("tr", {},
    el("th", { scope: "row" }, r.source + " ", el("span", { class: "muted" }, r.dataset.replaceAll("_", " "))),
    el("td", {}, SECTIONS.find(s => s.id === r.section).title), el("td", {}, r.calendar), el("td", { class: "num" }, r.publish + (r.lag ? ", T+" + r.lag : "")),
    el("td", { class: "num" }, r.first), num(r.records),
    num(r.missing), num(r.corrections), num(r.outliers), num(r.stale), num(r.holiday)));
  v.append(el("div", { class: "deferred" }, tableWrap("What is in the raw layer", "One row per vendor dataset, counted over its whole history. Publication time is in the vendor's local zone.",
    [{ t: "Dataset" }, { t: "Section" }, { t: "Calendar" }, { t: "Publishes" }, { t: "Since" }, { t: "Records", r: 1 },
     { t: "Missing", r: 1 }, { t: "Corrected", r: 1 }, { t: "Outliers", r: 1 }, { t: "Stale", r: 1 }, { t: "Holidays", r: 1 }], ib, { short: true })));
  v.append(el("p", { class: "foot" }, "All data on this page is synthetic, written by scripts/generate_market_data.py as if delivered by vendors, quirks included. The monitor reads data/raw only and never the generator's truth files."));
  // play the landing animation once
  setTimeout(() => board.classList.remove("play"), 3000);
  return v;
};

function marketView(id, extra) {
  const sec = SECTIONS.find(s => s.id === id), data = DATA.sections[id];
  const v = view(id);
  const h = head(sec); h.querySelector("h2").id = "h-" + id;
  v.append(h);
  if (extra && extra.before) v.append(extra.before);
  if (data.snapshot.length && !(extra && extra.before)) v.append(snapshot(data.snapshot));
  const ctr = el("div", { class: "controls" });
  if (data.charts.some(c => c.kind === "time")) ctr.append(rangeControl(id));
  if (extra && extra.controls) ctr.append(...extra.controls);
  if (ctr.childElementCount) v.append(ctr);
  v.append(chartGrid(data.charts, id));
  return v;
}
BUILD.rates = () => marketView("rates");
BUILD.equity = () => marketView("equity");
BUILD.fx = () => marketView("fx");
BUILD.bonds = () => {
  const rows = DATA.sections.bonds.snapshot.map(b => el("tr", {},
    el("th", { scope: "row" }, b.bond), el("td", {}, b.ccy), el("td", { class: "r" }, fmtN(b.coupon, 3)),
    el("td", { class: "num" }, b.issue), el("td", { class: "num" }, b.maturity),
    b.live ? el("td", { class: "r" }, fmtN(b.clean, 3)) : el("td", {}, badge("idle", "Matured")),
    el("td", { class: "r" + (b.chg === 0 ? " zero" : "") }, b.live ? fmtS(b.chg, 3) : ""),
    el("td", { class: "r" }, b.live ? fmtN(b.accrued, 4) : ""), el("td", { class: "r" }, b.live ? fmtN(b.ytm, 3) + "%" : "")));
  return marketView("bonds", { before: tableWrap("Bond monitor", "Latest clean price per 100 nominal and the yield solved from it.",
    [{ t: "Bond" }, { t: "Currency" }, { t: "Coupon", r: 1 }, { t: "Issued" }, { t: "Matures" }, { t: "Clean price", r: 1 }, { t: "1 day", r: 1 }, { t: "Accrued", r: 1 }, { t: "Yield", r: 1 }], rows, { short: true }) });
};
BUILD.vol = () => {
  let idx = "SX5E";
  const apply = () => {
    for (const f of document.querySelectorAll("#view-vol .fig")) f.hidden = f.dataset.group !== idx;
    restale("vol");
  };
  const v = marketView("vol", { controls: [seg("vol-index", "Index", [["Euro Stoxx 50", "SX5E"], ["S&P 500", "SPX"], ["OMXS30", "OMXS30"]], idx, x => { idx = x; apply(); })] });
  for (const f of v.querySelectorAll(".fig")) f.hidden = f.dataset.group !== idx;
  return v;
};
BUILD.quality = () => {
  const v = marketView("quality");
  const kinds = KIND_ORDER, secs = SECTIONS.filter(s => s.id !== "check" && s.id !== "quality");
  const sel = (label, opts) => { const s = el("select", {}, el("option", { value: "" }, "All"), opts.map(([t, val]) => el("option", { value: val }, t))); return [el("label", {}, label, s), s]; };
  const [lk, sk] = sel("Kind", kinds.map(k => [k, k]));
  const [ls, ss] = sel("Section", secs.map(s => [s.title, s.id]));
  const q = el("input", { type: "search", placeholder: "Ticker, dataset or text", "aria-label": "Search the issue log" });
  const lq = el("label", {}, "Search", q);
  const count = el("p", { class: "block-sub", "aria-live": "polite" });
  const tbody = el("tbody");
  const more = el("button", { type: "button", class: "more-btn" }, "Show 200 more");
  let shown = 200, filtered = [];
  const rowOf = i => el("tr", {}, el("td", { class: "num" }, i[0]), el("td", {}, i[1].replace("/", " ")), el("td", {}, i[3]), el("td", { class: "trunc", title: i[4] }, i[4]), el("td", { class: "wrap" }, i[5]));
  const refresh = () => {
    const k = sk.value, s = ss.value, t = q.value.trim().toLowerCase();
    filtered = DATA.issues.filter(i => (!k || i[3] === k) && (!s || i[2] === s) && (!t || (i[1] + " " + i[4] + " " + i[5]).toLowerCase().includes(t)));
    tbody.replaceChildren(...filtered.slice(0, shown).map(rowOf));
    count.textContent = "Showing " + Math.min(shown, filtered.length).toLocaleString("en-GB") + " of " + filtered.length.toLocaleString("en-GB") + " issues";
    more.hidden = shown >= filtered.length;
  };
  for (const c of [sk, ss]) c.addEventListener("change", () => { shown = 200; refresh(); });
  q.addEventListener("input", () => { shown = 200; refresh(); });
  more.addEventListener("click", () => { shown += 200; refresh(); });
  const t = el("table", {}, el("caption", { id: "cap-log" }, "Issue log"),
    el("thead", {}, el("tr", {}, ["Value date", "Dataset", "Kind", "Series", "What happened"].map(h => el("th", { scope: "col" }, h)))), tbody);
  v.append(el("div", { class: "deferred" }, el("div", { class: "filters" }, lk, ls, lq), count,
    el("div", { class: "table-wrap", tabindex: "0", role: "region", "aria-labelledby": "cap-log", style: "margin-top:.75rem" }, t), more));
  refresh();
  return v;
};

buildNav();
show(location.hash.slice(1) || new URLSearchParams(location.search).get("tab") || "check");
