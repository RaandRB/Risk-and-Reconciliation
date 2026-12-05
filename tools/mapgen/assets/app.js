(() => {
  "use strict";
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const titles = JSON.parse($("#titles").textContent), index = JSON.parse($("#index").textContent);
  const views = $$(".view"), byRoute = {};
  views.forEach(v => byRoute[v.dataset.route] = v);

  // the theme: light unless the toggle stored dark (same rule as every RandR page)
  const meta = $('meta[name="color-scheme"]');
  $("#theme").addEventListener("click", () => {
    const next = meta.content === "dark" ? null : "dark";
    try { next ? localStorage.setItem("color-scheme", next) : localStorage.removeItem("color-scheme"); } catch (e) {}
    meta.content = next || "light";
  });

  // the walk: one output's derivation. What it directly rests on is shown in full; everything further upstream is a compact row
  // (title, what it hands on, link, expand inline). The plan (full, fold or entry per output) comes from the build.
  const plan = JSON.parse($("#walkplan").textContent);
  const derivations = JSON.parse($("#derivations").textContent);
  const lastOut = o => { const s = $$(".step", byRoute["o/" + o]); return s.length ? $(".io.out span", s[s.length - 1]).innerHTML : ""; };
  const nsteps = o => $$(".step", byRoute["o/" + o]).length;
  const inputsOf = o => (byRoute["o/" + o].dataset.inputs || "").split(" ").filter(Boolean);
  const link = (o, t) => '<a href="#/o/' + o + '">' + (t || titles[o]) + '</a>';
  const layers = JSON.parse($("#walklayers").textContent);
  function foldRow(o) {
    const gist = $(".gist", byRoute["o/" + o]).innerHTML.replace(/<\/?a\b[^>]*>/g, "");
    const r = document.createElement("div");
    r.className = "frow";
    r.innerHTML = '<div class="frow-t"><h4>' + titles[o] + '</h4><span class="rel">' + nsteps(o) + ' steps</span>' +
      '<span class="facts"><a href="#/o/' + o + '">Open page</a><button type="button" class="more" aria-expanded="false">Show steps</button></span></div>' +
      '<p class="fg">' + gist + '</p><div class="io out fout"><b>Gives</b><span>' + lastOut(o) + '</span></div><div class="fbody" hidden></div>';
    const btn = $(".more", r), body = $(".fbody", r);
    btn.addEventListener("click", () => {
      const open = body.hidden;                       // hidden now, so this click opens it
      if (open && !body.children.length) for (const s of $$(".step", byRoute["o/" + o])) { const c = s.cloneNode(true); c.removeAttribute("id"); body.appendChild(c); }
      body.hidden = !open;
      btn.textContent = open ? "Hide steps" : "Show steps";
      btn.setAttribute("aria-expanded", String(open));
    });
    return r;
  }
  function wireStep(c, n, srcOut, k) {
    c.removeAttribute("id");
    c.classList.add("collapsed");
    $(".n", c).textContent = n;
    const h3 = $(".st-l h3", c);
    if (srcOut) {
      const tag = document.createElement("a");
      tag.className = "drv-src-tag";
      tag.href = "#/o/" + srcOut + "/" + k;
      tag.textContent = titles[srcOut] + " · " + k;
      h3.appendChild(tag);
    }
    h3.classList.add("step-toggle");
    h3.setAttribute("aria-expanded", "false");
    h3.addEventListener("click", e => {
      if (e.target.closest("a")) return;
      const col = c.classList.toggle("collapsed");
      h3.setAttribute("aria-expanded", String(!col));
    });
    return c;
  }
  function wireAllBtn(btn, stepNodes) {
    if (!btn) return;
    btn.addEventListener("click", () => {
      const collapse = stepNodes.some(c => !c.classList.contains("collapsed"));
      for (const c of stepNodes) {
        c.classList.toggle("collapsed", collapse);
        $(".step-toggle", c).setAttribute("aria-expanded", String(!collapse));
      }
      btn.textContent = collapse ? "Expand all steps" : "Collapse all steps";
    });
  }
  function walk(id) {
    const host = byRoute.walk, pl = plan[id];
    if (!pl) return false;
    const drv = derivations[id];
    if (drv) {
      const sel = drv.slice();
      if (!sel.some(x => x.output === id)) sel.push({ output: id, include: $$(".step", byRoute["o/" + id]).map((_, k) => k + 1) });
      const total = sel.reduce((a, x) => a + (x.include ? x.include.length : 0), 0);
      host.innerHTML = '<div class="crumb"><a href="#/">Outputs</a> / ' + link(id) + ' / Derivation</div>' +
        '<div class="o-head"><h1>' + titles[id] + ': mathematical derivation</h1><p class="gist">' + total + ' steps to compute ' + titles[id] + '. <button type="button" class="more drv-all">Expand all steps</button></p></div>';
      const tpl = $("#drv-" + id);
      if (tpl) host.appendChild(tpl.content.cloneNode(true));
      let n = 0, container = host;
      const stepNodes = [];
      for (const item of sel) {
        if (item.phase) {
          const pt = $("#" + item.phase);
          if (pt) {
            const frag = pt.content.cloneNode(true);
            const det = $(".drv-phase", frag);
            host.appendChild(frag);
            container = $(".drv-phase-body", det) || host;
          }
          continue;
        }
        const allSteps = $$(".step", byRoute["o/" + item.output]);
        for (const k of item.include) {
          const s = allSteps[k - 1];
          if (!s) continue;
          const c = wireStep(s.cloneNode(true), ++n, item.output, k);
          stepNodes.push(c);
          container.appendChild(c);
        }
      }
      wireAllBtn($(".drv-all", host), stepNodes);
      return true;
    }
    const ids = Object.keys(pl), by = m => ids.filter(o => pl[o] === m);
    const entry = by("entry"), fold = by("fold"), full = by("full").concat([id]);
    const total = full.reduce((a, o) => a + nsteps(o), 0);
    host.innerHTML = '<div class="crumb"><a href="#/">Outputs</a> / ' + link(id) + ' / Walk</div>' +
      '<div class="o-head"><h1>' + titles[id] + ': the derivation</h1><p class="gist">' + total + ' steps in full, for ' + titles[id] +
      (full.length > 1 ? ' and what it directly rests on (' + full.slice(0, -1).map(o => titles[o]).join(", ") + ')' : '') + '. ' +
      (entry.length + fold.length) + ' earlier outputs are folded below. <button type="button" class="more drv-all">Expand all steps</button></p></div>';
    const group = (title, cap, items, cls, open) => {
      if (!items.length) return;
      const d = document.createElement("details");
      d.className = "fold " + cls;
      d.open = open;
      d.innerHTML = '<summary><h3>' + title + '</h3><span class="rel">' + items.length + (items.length === 1 ? ' output' : ' outputs') + '</span></summary>' + (cap ? '<p class="cap">' + cap + '</p>' : '');
      items.forEach(o => d.appendChild(foldRow(o)));
      host.appendChild(d);
    };
    group("Where data enters", "The synthetic world stands in for real sources: it makes the vendor feeds the system reads. In production this is the vendors.", entry, "entry", false);
    for (const L of layers) group("Earlier: " + L.t, "", fold.filter(o => L.o.includes(o)), "earlier", false);
    let n = 0;
    const stepNodes = [];
    for (const o of full) {
      const h = document.createElement("div");
      h.className = "walk-h";
      const ins = inputsOf(o);
      h.innerHTML = '<h2>' + titles[o] + '</h2>' + link(o, "open its page") +
        (ins.length ? '<span class="rel">reads ' + ins.map(i => pl[i] === "full" ? titles[i] + " (above)" : titles[i] + " (folded)").join(", ") + '</span>' : '');
      host.appendChild(h);
      for (const s of $$(".step", byRoute["o/" + o])) {
        const c = wireStep(s.cloneNode(true), ++n, null, 0);
        stepNodes.push(c);
        host.appendChild(c);
      }
    }
    wireAllBtn($(".drv-all", host), stepNodes);
    return true;
  }

  // a check opens as a dialog over the page, from any step or list that names it
  const dlg = $("#ckd");
  function openCheck(id, opener) {
    const src = $("#ck-" + id);
    if (!src) return false;
    const c = src.cloneNode(true);
    c.removeAttribute("id");
    $(".ckd-body", dlg).replaceChildren(c);
    dlg.dataset.open = id;
    dlg.showModal();
    dlg.scrollTop = 0;
    return true;
  }
  $(".ckd-x", dlg).addEventListener("click", () => dlg.close());
  dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });      // a click on the backdrop
  dlg.addEventListener("click", e => { if (e.target.closest("a[href^='#/o/']")) dlg.close(); });
  document.addEventListener("click", e => {
    const a = e.target.closest("a[href^='#/checks/']");
    if (!a || a.closest("#hits") || a.closest("#v-checks")) return;
    if (openCheck(a.getAttribute("href").slice(9), a)) e.preventDefault();
  });

  function show(hash) {
    const p = hash.replace(/^#\/?/, "").split("/");
    let route = p[0] === "o" ? "o/" + p[1] : p[0] === "checks" ? "checks" : p[0] === "walk" ? "walk" : p[0] === "code" ? "code" : p[0] === "" ? "" : "404";
    if (route === "walk" && !walk(p[1])) route = "404";
    if (!byRoute[route]) route = "404";
    views.forEach(v => v.hidden = v !== byRoute[route]);
    $$(".nav a").forEach(a => a.classList.toggle("on", a.dataset.nav === (p[0] === "o" || p[0] === "walk" ? "" : p[0])));
    let target = null;
    if (p[0] === "o" && p[2]) target = $("#s-" + p[1] + "-" + p[2]);
    if (p[0] === "checks" && p[1]) target = $("#ck-" + p[1]);
    $$(".flash").forEach(e => e.classList.remove("flash"));
    if (target) { target.classList.add("flash"); target.scrollIntoView({ block: "start" }); } else scrollTo(0, 0);
    document.title = "RandR · System map" + (route && route !== "404" ? " · " + (p[0] === "o" ? titles[p[1]] : p[0]) : "");
  }
  addEventListener("hashchange", () => show(location.hash));
  show(location.hash);

  // search: every word typed must occur in the entry's title or text
  const q = $("#q"), hits = $("#hits");
  const kindOrder = { output: 0, check: 1, step: 2, code: 3 };
  function run() {
    const w = q.value.toLowerCase().split(/\s+/).filter(Boolean);
    if (!w.length) { hits.hidden = true; return; }
    const r = index.map(e => {
      const t = e.t.toLowerCase(), s = (e.s || "").toLowerCase();
      if (!w.every(x => t.includes(x) || s.includes(x))) return null;
      return [w.reduce((a, x) => a + (t.includes(x) ? 0 : 1), 0) * 4 + kindOrder[e.k], e];
    }).filter(Boolean).sort((a, b) => a[0] - b[0]).slice(0, 14);
    hits.innerHTML = r.length ? r.map(([, e]) => '<a href="#/' + e.u + '"><b>' + e.k + '</b><span>' + e.t.replace(/&/g, "&amp;").replace(/</g, "&lt;") + '</span></a>').join("") : '<div class="none">Nothing on the page mentions that.</div>';
    hits.hidden = false;
  }
  q.addEventListener("input", run);
  q.addEventListener("keydown", e => {
    if (e.key === "Escape") { hits.hidden = true; q.blur(); }
    if (e.key === "Enter") { const a = $("a", hits); if (a) { location.hash = a.getAttribute("href"); hits.hidden = true; q.blur(); } }
  });
  hits.addEventListener("click", () => { hits.hidden = true; });
  document.addEventListener("click", e => { if (!e.target.closest(".search")) hits.hidden = true; });
})();
