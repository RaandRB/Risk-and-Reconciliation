"""The dashboard, one page served live by scripts/board.py: Overview, the decisions board, and card ids. Reads repo state on
every request; writes nothing. The board is rendered here from docs/decisions.yaml (scripts/decisions.js runs it in the
browser; Send posts to board.py, which writes data/_board/inbox.md).

    dashboard(port)  -> HTML for /           what waits on you, launch buttons, progress, briefs, pages, documents
    doc_page(path)   -> HTML for /doc/<path>  any .md in the repo rendered as a page (marked + KaTeX in the browser)
    state_key()      -> str for /state        changes whenever something the dashboard shows changes
"""
from __future__ import annotations

import html
import json
import pickle
import re
import subprocess
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "scripts"
BOARD = ROOT / "data" / "_board"
BRIEFS, AUDITS = ROOT / "docs" / "briefs", ROOT / "docs" / "audits"
DESIGNS, BUILDS = ROOT / "docs" / "designs", ROOT / "docs" / "builds"
e = html.escape
FIG_CACHE = ROOT / "data" / "_cache" / "curves_figures.pkl"
TOKEN = re.compile(r"\{\{\s*([\w.]+)(?::([^}]+))?\s*\}\}")
TICK = re.compile("\x60([^\x60]+)\x60")

HEAD = """<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&display=swap">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
<meta name="color-scheme" content="light dark">
<style>{css}</style></head><body>"""

CSS = """
main{max-width:1180px}
.bar{display:flex;flex-wrap:wrap;gap:8px 18px;align-items:baseline;color:var(--ink2);font-size:.92rem}
.bar b{color:var(--ink)}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}
.panel{background:var(--surface);border-radius:10px;padding:16px 18px;overflow-x:auto}
.panel h3{display:flex;justify-content:space-between;align-items:baseline;gap:10px}
.next{display:flex;flex-direction:column;gap:10px}
.todo{display:flex;align-items:center;gap:12px;background:var(--surface);border-radius:10px;padding:12px 16px;border-left:4px solid var(--accent)}
.todo p{margin:0;flex:1}
.btn{font:inherit;font-size:.88rem;font-weight:600;border:1px solid var(--rule);background:var(--surface);color:var(--ink);border-radius:7px;padding:5px 11px;cursor:pointer;text-decoration:none;white-space:nowrap;display:inline-block}
.btn:hover{border-color:var(--accent)}
.btn.primary{background:var(--accent);color:var(--paper);border-color:var(--accent)}
.btn:disabled{opacity:.45;cursor:default}
.meter{height:8px;background:var(--sunk);border-radius:99px;overflow:hidden;margin:4px 0 10px}
.meter i{display:block;height:100%;background:var(--canonical)}
ul.items{list-style:none;padding:0;margin:0;font-size:.9rem}
ul.items li{padding:3px 0 3px 22px;position:relative;color:var(--ink2)}
ul.items li::before{content:"";position:absolute;left:2px;top:.62em;width:10px;height:10px;border-radius:3px;border:1.5px solid var(--axis)}
ul.items li.done{color:var(--ink)}
ul.items li.done::before{background:var(--canonical);border-color:var(--canonical)}
details summary{cursor:pointer;color:var(--accent);font-size:.88rem;font-weight:600;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:.9rem}
td,th{text-align:left;padding:6px 8px;border-bottom:1px solid var(--rule);vertical-align:middle}
th{color:var(--ink2);font-weight:600}
td.r{text-align:right;white-space:nowrap}
.chip{display:inline-block;font-size:.78rem;font-weight:600;padding:1px 8px;border-radius:99px;background:var(--sunk)}
.chip.ok{background:color-mix(in srgb,var(--canonical) 22%,transparent)}
.chip.bad{background:color-mix(in srgb,var(--c1) 28%,transparent)}
.chip.wait{background:color-mix(in srgb,var(--accent) 22%,transparent)}
.launch{display:grid;grid-template-columns:auto 1fr auto;gap:8px 10px;align-items:center}
.launch select,.launch input{font:inherit;padding:5px 9px;border:1px solid var(--rule);border-radius:7px;background:var(--paper);color:var(--ink);min-width:0}
.hint{color:var(--ink2);font-size:.85rem}
#toast{position:fixed;bottom:18px;right:18px;background:var(--ink);color:var(--paper);padding:10px 14px;border-radius:9px;max-width:46ch;opacity:0;transition:opacity .2s;pointer-events:none}
#toast.on{opacity:1}
pre.tests{font-size:.8rem;background:var(--sunk);padding:10px;border-radius:8px;overflow:auto;max-height:240px;margin:8px 0 0}
.counts{display:flex;gap:18px;flex-wrap:wrap;font-size:.92rem;margin-bottom:8px}
.counts b{font-size:1.4rem;display:block;line-height:1.1}
article.doc{max-width:78ch;margin:0 auto;font-size:1.02rem}
article.doc h1{font-size:2.1rem} article.doc h2{margin-top:1.6em} article.doc h3{margin-top:1.3em}
article.doc p,article.doc li{line-height:1.65}
article.doc code{white-space:normal}
article.doc pre{background:var(--sunk);padding:12px 14px;border-radius:8px;overflow:auto}
article.doc pre code{background:none;padding:0;white-space:pre}
article.doc table{margin:1em 0}
article.doc nav.toc{display:flex;flex-wrap:wrap;gap:4px 14px;font-size:.9rem;padding:10px 14px;background:var(--surface);border-radius:8px;margin:0 0 1.4em}
article.doc nav.toc b{width:100%;color:var(--ink2);font-weight:600}
article.doc .mermaid{margin:1em 0;text-align:center}
article.doc blockquote{margin:1em 0;padding:4px 16px;border-left:4px solid var(--accent);color:var(--ink2)}
.tabs{display:flex;gap:4px;margin-top:14px;border-bottom:1px solid var(--rule)}
.tabs a{padding:8px 14px;border-radius:8px 8px 0 0;color:var(--ink2);text-decoration:none;font-weight:600;border:1px solid transparent;margin-bottom:-1px}
.tabs a.on{color:var(--ink);background:var(--surface);border-color:var(--rule);border-bottom-color:var(--surface)}
.linked{outline:3px solid var(--accent);outline-offset:4px}
[data-tab="decisions"] .board-top{margin:8px 0 18px}
[data-tab="decisions"] .board-top nav{display:flex;flex-wrap:wrap;gap:6px 16px;font-size:.92rem}
a.cid{display:inline-block;font-weight:700;font-variant-numeric:tabular-nums;padding:0 7px;border-radius:6px;background:var(--sunk);color:var(--ink);text-decoration:none}
a.cid:hover{background:color-mix(in srgb,var(--accent) 25%,transparent)}
table.ids tr.grp th{padding-top:16px;font-size:1rem;color:var(--ink)}
table.ids .pfx{display:inline-block;width:1.6em;text-align:center;border-radius:6px;background:var(--accent);color:var(--paper)}
table.ids td{vertical-align:top}
#find{font:inherit;width:100%;padding:7px 10px;border:1px solid var(--rule);border-radius:7px;background:var(--paper);color:var(--ink);margin-bottom:6px}
.crumbs {display:flex;gap:14px;align-items:center;margin-bottom:24px;font-size:.92rem;color:var(--ink2)}
"""

DASH_JS = r"""<script>
const toast = (m) => { const t = document.getElementById("toast"); t.textContent = m; t.classList.add("on"); setTimeout(() => t.classList.remove("on"), 6000); };
const post = async (url, body) => { const r = await fetch(url, {method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(body)}); return [r.ok, await r.text()]; };
document.querySelectorAll("[data-launch]").forEach(b => b.addEventListener("click", async () => {
  const a = b.dataset.launch, inp = document.getElementById("arg-" + a);
  const arg = b.dataset.arg || (inp ? inp.value.trim() : "");
  if ((a === "scope" || a === "research") && !arg) { inp.focus(); toast(a === "scope" ? "Type the area to scope first." : "Type the card ids to research."); return; }
  const [ok, msg] = await post("/launch", {action: a, arg}); toast(ok ? "Opened a terminal tab: " + msg : "Could not open a terminal: " + msg);
}));
document.querySelectorAll("[data-approve]").forEach(b => b.addEventListener("click", async () => {
  if (!confirm("Approve this brief? A build session can then start from it.")) return;
  const [ok, msg] = await post("/approve", {path: b.dataset.approve}); toast(ok ? "Approved." : msg);
}));
document.getElementById("run-tests").addEventListener("click", async (ev) => {
  ev.target.disabled = true; ev.target.textContent = "Running…"; const [ok, msg] = await post("/run-tests", {}); if (!ok) toast(msg);
});
// Tabs live in the hash: #overview, #decisions, #ids, #decisions/P2, or any element id (#P2, #g-curves) on a tab.
function openCard(id) {
  const el = document.getElementById(id);
  if (!el) return;
  if (el.tagName === "DETAILS") el.open = true;
  el.classList.add("linked"); setTimeout(() => el.classList.remove("linked"), 2500);
  requestAnimationFrame(() => el.scrollIntoView({block: "start"}));
}
function route() {
  let [t, card] = decodeURIComponent(location.hash.slice(1) || "overview").split("/");
  if (!document.querySelector('[data-tab="' + t + '"]')) {
    const el = document.getElementById(t), home = el && el.closest("[data-tab]");
    [t, card] = home ? [home.dataset.tab, t] : ["overview", undefined];
  }
  document.querySelectorAll("[data-tab]").forEach(el => { el.hidden = el.dataset.tab !== t; });
  document.querySelectorAll("[data-tabfor]").forEach(a => a.classList.toggle("on", a.dataset.tabfor === t));
  if (card) openCard(card);
}
window.addEventListener("hashchange", route); route();
// Reload when what the page shows changed, but not under you: not while a dialog is open or you are typing.
// The scroll position survives the reload.
const Y = "randr-dash-y";
if (sessionStorage.getItem(Y)) { scrollTo(0, +sessionStorage.getItem(Y)); sessionStorage.removeItem(Y); }
let key, stale = false;
const busy = () => document.querySelector("dialog[open]") || /^(TEXTAREA|INPUT)$/.test((document.activeElement || {}).tagName || "");
const reload = () => { sessionStorage.setItem(Y, String(scrollY)); location.reload(); };
setInterval(async () => {
  try { const k = await (await fetch("/state", {cache: "no-store"})).text(); if (key && k !== key) stale = true; key = k; } catch (e) {}
  if (stale && !busy()) reload();
}, 2000);
const find = document.getElementById("find");
find.addEventListener("input", () => {
  const q = find.value.trim().toLowerCase();
  document.querySelectorAll("table.ids tr.card").forEach(r => { r.hidden = q && !r.dataset.find.includes(q); });
});
</script>"""

KATEX_JS = r"""<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
  onload="renderMathInElement(document.querySelector('[data-tab=decisions]'), {delimiters: [{left: '\\[', right: '\\]', display: true}, {left: '\\(', right: '\\)', display: false}], throwOnError: false})"></script>"""

DOC_JS = r"""<script src="https://cdn.jsdelivr.net/npm/marked@14/marked.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<script>
const raw = document.getElementById("src").textContent, keep = [];
// keep TeX away from markdown: $$..$$, \[..\], \(..\), $..$ (no space just inside the dollars, so prices stay text)
const prot = raw.replace(/\$\$[\s\S]+?\$\$|\\\[[\s\S]+?\\\]|\\\([\s\S]+?\\\)|\$(?=\S)[^$\n]+?(?<=\S)\$/g, m => "@@TEX" + (keep.push(m) - 1) + "@@");
const el = document.getElementById("doc");
el.innerHTML = marked.parse(prot).replace(/@@TEX(\d+)@@/g, (_, i) => keep[+i].replace(/&/g, "&amp;").replace(/</g, "&lt;"));
const h1 = el.querySelector("h1"); if (h1) document.title = h1.textContent;
renderMathInElement(el, {delimiters: [{left: "$$", right: "$$", display: true}, {left: "\\[", right: "\\]", display: true},
  {left: "\\(", right: "\\)", display: false}, {left: "$", right: "$", display: false}], throwOnError: false});
// card ids in prose link to the board; a table of contents for long pages; ```mermaid blocks become diagrams
const known = new Set(CARD_IDS), walk = document.createTreeWalker(el, NodeFilter.SHOW_TEXT, {acceptNode: n =>
  n.parentElement.closest("code,pre,a,h1,.katex") ? NodeFilter.FILTER_REJECT : NodeFilter.FILTER_ACCEPT});
for (const n of [...(function* () { let x; while ((x = walk.nextNode())) yield x; })()]) {
  if (!/\b[A-Z]\d{1,2}\b/.test(n.data)) continue;
  const span = document.createElement("span");
  span.innerHTML = n.data.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/(?<![§\w.])([A-Z]\d{1,2})\b/g, (m, id) => known.has(id) ? '<a class="cid" href="/#' + id + '">' + id + "</a>" : m);
  n.replaceWith(...span.childNodes);
}
const h2s = [...el.querySelectorAll("h2")];
if (h2s.length >= 4) {
  const nav = document.createElement("nav"); nav.className = "toc";
  nav.innerHTML = "<b>On this page</b>" + h2s.map((h, i) => { h.id ||= "s" + i; return '<a href="#' + h.id + '">' + h.textContent + "</a>"; }).join("");
  (el.querySelector("h1") || el.firstChild).after(nav);
}
const mm = el.querySelectorAll("pre code.language-mermaid");
if (mm.length) import("https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs").then(({default: m}) => {
  mm.forEach(c => { const d = document.createElement("div"); d.className = "mermaid"; d.textContent = c.textContent; c.parentElement.replaceWith(d); });
  m.initialize({startOnLoad: false, theme: matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "neutral"}); m.run();
});
el.querySelectorAll("a[href]").forEach(a => { const h = a.getAttribute("href"); if (/\.md(#.*)?$/.test(h) && !/^[a-z]+:/.test(h)) a.href = new URL(h, location.href).pathname; });
let t; setInterval(async () => { try { const m = (await fetch(location.pathname, {method: "HEAD", cache: "no-store"})).headers.get("Last-Modified"); if (t && m !== t) location.reload(); t = m; } catch (e) {} }, 1500);
</script>"""


def lookup(S, path):
    v = S
    for part in path.split("."):
        if isinstance(v, dict):
            v = v[part]
        else:
            v = v[int(part)]
    return v


def fill(text, S):
    def sub(m):
        v = lookup(S, m.group(1))
        if isinstance(v, (np.floating, np.integer)):
            v = v.item()
        return format(v, m.group(2)) if m.group(2) else str(v)
    return TOKEN.sub(sub, str(text))


def esc_attr(s):
    return html.escape(str(s), quote=True)


def card(d, S, F, blocks):
    f = lambda s: fill(s, S)
    did = d["id"]
    judg = d["stakes"] == "judgment"
    ctx = "".join(f"<li>{f(c)}</li>" for c in d.get("context", []))
    opts = []
    for o in d["options"]:
        rec = o["key"] == d["rec"]
        badge = '<span class="rec-badge">Recommended</span>' if rec else ""
        opts.append(f"""<label class="opt{' rec' if rec else ''}">
  <input type="radio" name="{did}" value="{o['key']}">
  <span class="opt-body"><span class="opt-head"><span class="opt-key">{o['key']}</span> {f(o['label'])} {badge}</span>
  <span class="opt-what">{f(o['what'])}</span>
  <span class="opt-leads"><span class="arrow" aria-hidden="true">→</span> {f(o['leads_to'])}</span></span>
</label>""")
    figs = ""
    for i, key in enumerate(d.get("figs", [])):
        cap = d.get("fig_caps", [""] * 9)[i]
        figs += f'<figure class="fig"><figcaption><span>{f(cap)}</span></figcaption>{F[key]}</figure>'
    deps = "".join(f'<a class="chip" href="#{x}">{x}</a>' for x in d.get("depends", []))
    blk = "".join(f'<a class="chip" href="#{x}">{x}</a>' for x in blocks.get(did, []))
    rel = ""
    if deps or blk:
        rel = '<p class="rel">' + (f"<span>Depends on {deps}</span>" if deps else "") + (f"<span>Feeds {blk}</span>" if blk else "") + "</p>"
    links = "".join(f'<a href="{esc_attr(u)}">{html.escape(t)}</a>' for t, u in d.get("links", []))
    links = f'<p class="links">Read more: {links}</p>' if links else ""
    stakes = ('<span class="stakes judg">Needs your judgment</span>' if judg
              else '<span class="stakes dflt">Default is fine unless you disagree</span>')
    rec_label = next(o["label"] for o in d["options"] if o["key"] == d["rec"])
    chal = "".join(f"<li>{f(c)}</li>" for c in d.get("challenge", []))
    chal = (f'<div class="challenge"><p><b>Independent challenge.</b> A separate reviewer that did not write this card argues against the recommendation:</p>'
            f'<ul>{chal}</ul></div>') if chal else ""
    body = f"""<div class="dec-text">
    <p class="why"><b>Why it matters.</b> {f(d['why'])}</p>
    {f'<ul class="ctx">{ctx}</ul>' if ctx else ''}
    <fieldset class="opts-set"><legend>Options</legend>{''.join(opts)}</fieldset>
    <p class="rec-why"><b>Recommendation: {d['rec']}.</b> {f(d['rec_why'])}</p>
    {chal}
    <label class="note-l">Your note <textarea data-note="{did}" rows="2" placeholder="Optional: a condition, a doubt, a question for me"></textarea></label>
    {rel}{links}
  </div>"""
    if figs:
        body = f'<div class="dec-grid">{body}<div class="dec-figs">{figs}</div></div>'
    new = '<span class="stakes new">New</span>' if d.get("added") else ""
    head = f"""<div class="dec-head"><span class="dec-id">{did}</span><h3>{f(d['title'])}</h3>{new}{stakes}<span class="state" data-state="{did}">Open</span></div>
  <p class="question">{f(d['question'])}</p>"""
    if judg:
        return f'<article class="dec judgment" id="{did}" data-id="{did}" data-stakes="judgment" data-rec="{d["rec"]}">{head}{body}</article>'
    return f"""<details class="dec default" id="{did}" data-id="{did}" data-stakes="default" data-rec="{d['rec']}">
  <summary>{head}<p class="dflt-pick">Recommended: <b>{d['rec']}</b>, {f(rec_label)}</p></summary>{body}</details>"""


def draft_card(d, S, blocks):
    f = lambda s: fill(s, S)
    did = d["id"]
    deps = "".join(f'<a class="chip" href="#{x}">{x}</a>' for x in d.get("depends", []))
    rel = f'<p class="rel"><span>Depends on {deps}</span></p>' if deps else ""
    why = f'<p class="why"><b>Why ask.</b> {f(d["why"])}</p>' if d.get("why") else ""
    opt = lambda k, head, what: (f'<label class="opt"><input type="radio" name="{did}" value="{k}"><span class="opt-body">'
                                 f'<span class="opt-head">{head}</span><span class="opt-what">{what}</span></span></label>')
    return f"""<article class="dec draft" id="{did}" data-id="{did}" data-stakes="draft" data-rec="keep">
  <div class="dec-head"><span class="dec-id">{did}</span><h3>{f(d['title'])}</h3><span class="stakes drafttag">Proposed question</span><span class="state" data-state="{did}">Open</span></div>
  <p class="question">{f(d['question'])}</p>{why}
  <fieldset class="opts-set draft-opts"><legend>Research this?</legend>{opt("keep", "Keep", "Work out the options and a recommendation.")}{opt("drop", "Drop", "Not needed, already settled, or a default is fine.")}</fieldset>
  <label class="note-l">Your note <textarea data-note="{did}" rows="2" placeholder="Reword it, merge it with another card, or say what you actually want to know"></textarea></label>
  {rel}
</article>"""


def board_body(doc, S, F):
    """The decisions board: the Decisions tab's content and the script that runs it."""
    decs = doc["decisions"]
    board = doc.get("board", {})
    btitle = board.get("title", "Decisions")
    drafts = [d for d in decs if d.get("status") == "draft"]
    open_ = [d for d in decs if d.get("status", "open") == "open"]
    done = [d for d in decs if d.get("status") == "decided"]
    blocks = {}
    for d in decs:
        for x in d.get("depends", []):
            blocks.setdefault(x, []).append(d["id"])
    meta = {d["id"]: {"title": re.sub(r"<[^>]+>", "", fill(d["title"], S)), "rec": d["rec"], "stakes": d["stakes"], "rev": d.get("rev", 1),
                      "labels": {o["key"]: re.sub(r"<[^>]+>", "", fill(o["label"], S)) for o in d["options"]}} for d in open_}
    meta.update({d["id"]: {"title": re.sub(r"<[^>]+>", "", fill(d["title"], S)), "rec": "keep", "stakes": "draft", "rev": d.get("rev", 1), "draft": True,
                           "labels": {"keep": "keep", "drop": "drop"}} for d in drafts})
    n_j = sum(d["stakes"] == "judgment" for d in open_)
    secs = []
    if drafts:
        secs.append('<section id="g-drafts" data-group="drafts"><h2>Proposed questions</h2><p class="sec-lede">What a session thinks must be '
                    'decided before this can be built. Keep, drop or reword each; add what is missing below. Only kept questions get researched.</p>'
                    '<div class="dflt-bar"><button type="button" class="btn" data-accept-sel=".dec.draft">Keep all not yet marked</button></div>'
                    + "".join(draft_card(d, S, blocks) for d in drafts)
                    + '<label class="note-l new-q">Questions to add <textarea data-note="_new" rows="3" placeholder="One per line: what else do you need decided?"></textarea></label></section>')
    for g in doc["groups"]:
        ds = [d for d in open_ if d["group"] == g["id"]]
        if not ds:
            continue
        j = "".join(card(d, S, F, blocks) for d in ds if d["stakes"] == "judgment")
        dd = [d for d in ds if d["stakes"] == "default"]
        dflt = ""
        if dd:
            dflt = (f'<div class="dflt-block"><div class="dflt-bar"><h3>Defaults ({len(dd)})</h3><p>Standard choices with little at stake here. '
                    f'Open one to see the reasoning, or accept them as a group.</p>'
                    f'<button type="button" class="btn" data-accept-group="{g["id"]}">Accept these {len(dd)} recommendations</button></div>'
                    + "".join(card(d, S, F, blocks) for d in dd) + "</div>")
        secs.append(f'<section id="g-{g["id"]}" data-group="{g["id"]}"><h2>{g["title"]}</h2><p class="sec-lede">{g["lede"]}</p>{j}{dflt}</section>')
    done_html = ""
    if done:
        items = "".join(f'<li id="{d["id"]}"><b>{d["id"]}</b> {fill(d["title"], S)}: {d.get("choice", "")}</li>' for d in done)
        done_html = f'<section id="decided"><h2>Decided</h2><p class="sec-lede">Recorded in SPEC.md.</p><ul>{items}</ul></section>'
    nav = "".join(f'<a href="#g-{g["id"]}">{g["title"]}</a>' for g in doc["groups"] if any(d["group"] == g["id"] for d in open_))
    body = f"""<header class="board-top">
  <p class="lede"><b>{html.escape(btitle)}.</b> {board.get("lede", "")} {f"{len(drafts)} proposed questions to keep or drop. " if drafts else ""}{f"{n_j} choices need your judgment; {len(open_) - n_j} are defaults you can accept as a group. " if open_ else ""}{"Nothing open right now: press Scope on the Overview tab to propose the next questions. " if not (drafts or open_) else ""}Mark each card, add notes, then press Send.</p>
  <nav aria-label="Groups on the board">{nav}<a href="curves_and_surfaces.html">Curves and surfaces explainer</a></nav>
</header>
<div class="toolbar" role="toolbar" aria-label="Board controls">
  <div class="progress"><span id="prog-text">0 of {len(open_) + len(drafts)} marked</span><span class="bar"><span id="prog-bar"></span></span></div>
  <div class="filters" role="group" aria-label="Show">
    <button type="button" class="btn f on" data-filter="all" aria-pressed="true">All</button>
    <button type="button" class="btn f" data-filter="judgment" aria-pressed="false">Needs judgment</button>
    <button type="button" class="btn f" data-filter="open" aria-pressed="false">Not chosen yet</button>
  </div>
  <div class="actions">
    <button type="button" class="btn primary" id="export">Send</button>
    <button type="button" class="btn" id="reset">Clear</button>
  </div>
</div>
{''.join(secs)}
{done_html}
<dialog id="exp-dlg" aria-labelledby="exp-h"><h2 id="exp-h">Your choices</h2><p id="exp-msg"></p>
<textarea id="exp-txt" rows="14" readonly></textarea><form method="dialog"><button class="btn primary">Close</button></form></dialog>
<p class="hint">Cards come from <code>docs/decisions.yaml</code>; numbers and charts from the curves page's last build. Decided cards are recorded by <code>/record</code> and cited from <code>SPEC.md</code>.</p>"""
    script = f"<script>\nconst META = {json.dumps(meta)};\nconst BOARD = {json.dumps(btitle)};\n{(HERE / 'decisions.js').read_text(encoding='utf-8')}\n</script>"
    return titled_chips(body, doc, S), script


def titled_chips(htm, doc, S):
    """Give every id chip (Depends on, Feeds) its card's title on hover."""
    t = {d["id"]: re.sub(r"<[^>]+>", "", fill(d["title"], S)) for d in doc["decisions"]}
    return re.sub(r'<a class="chip" href="#(\w+)">', lambda m: f'<a class="chip" href="#{m[1]}" title="{esc_attr(m[1] + ": " + t.get(m[1], ""))}">', htm)


def numbers():
    """F (figure HTML) and S (numbers) from the curves page's cache. Never recomputes: that takes minutes and this runs
    on a page request. A cache from older model code still gives the board its last numbers; the curves build refreshes it."""
    if not FIG_CACHE.exists():
        return None, None
    _, F, S = pickle.loads(FIG_CACHE.read_bytes())
    S = dict(S)
    S["q_div_1y"] = S["q_div"][1.0]
    S["q_fut_lo"] = min(q for _, _, q in S["q_fut"])
    S["q_fut_hi"] = max(q for _, _, q in S["q_fut"])
    S["vol_pca_rest"] = 100 - S["vol_pca3"]
    S["truth_rmse_jw"], S["truth_rmse_es"] = S["truth_rmse"]
    vs = S["vs"] = dict(S["vs"])
    vs["t_fit_ms"], vs["t_all_min"] = vs["t_fit"] * 1000, vs["t_all"] / 60
    return F, S


_BOARD = {}


def board_html():
    """The board, rendered again only when the yaml, its script and styles, this file or the figure cache changed."""
    deps = [ROOT / "docs" / "decisions.yaml", HERE / "decisions.js", HERE / "dashboard.py", FIG_CACHE]
    key = tuple(p.stat().st_mtime if p.exists() else 0 for p in deps)
    if _BOARD.get("key") != key:
        F, S = numbers()
        if S is None:
            out = ('<p>The board needs the curves page\'s numbers: run <code>uv run python scripts/build_curves_surfaces.py</code> once.</p>', "")
        else:
            out = board_body(yaml.safe_load((ROOT / "docs" / "decisions.yaml").read_text(encoding="utf-8")), S, F)
        _BOARD.update(key=key, out=out)
    return _BOARD["out"]


def css():
    """The dashboard's styles, then the board's, scoped to the Decisions tab (curves.css's :root colours stay global)."""
    rd = lambda n: (HERE / n).read_text(encoding="utf-8")
    curves = rd("curves.css")
    roots = "".join(re.findall(r"^:root\{.*\}$", curves, flags=re.M))
    board = re.sub(r"^:root\{.*\}$", "", curves, flags=re.M) + rd("decisions.css")
    return rd("writeup.css") + CSS + roots + '[data-tab="decisions"]{' + board + "}"


def rel(p: Path) -> str:
    return p.relative_to(ROOT).as_posix()


def ago(t: float) -> str:
    s = datetime.now().timestamp() - t
    if s < 90:
        return "just now"
    return f"{s / 60:.0f} min ago" if s < 5400 else f"{s / 3600:.0f} h ago" if s < 129600 else f"{s / 86400:.0f} days ago"


def stages():
    """README checklist: [(title, [(done, text)])] for each '### ' stage and the V2 list."""
    out, cur = [], None
    for ln in (ROOT / "README.md").read_text(encoding="utf-8").splitlines():
        if ln.startswith("### ") or ln.strip() == "## V2":
            cur = (ln.lstrip("# ").strip(), [])
            out.append(cur)
        elif ln.startswith("## "):
            cur = None
        elif cur is not None and (m := re.match(r"- \[([ xX])\] (.*)", ln)):
            cur[1].append((m[1] != " ", TICK.sub(r"\1", m[2])))
    return [s for s in out if s[1]]


def cards():
    doc = yaml.safe_load((ROOT / "docs" / "decisions.yaml").read_text(encoding="utf-8"))
    return doc.get("board", {}), doc["decisions"]


def groups():
    return yaml.safe_load((ROOT / "docs" / "decisions.yaml").read_text(encoding="utf-8")).get("groups", [])


def plain(t) -> str:
    """Card text as plain text: no tags, entities decoded, TeX delimiters dropped."""
    return html.unescape(re.sub(r"<[^>]+>", "", str(t))).replace("\\(", "").replace("\\)", "")


def cid(d, text=True) -> str:
    """A card id as a link that opens the card in the Decisions tab, with its title beside it (or on hover)."""
    t = plain(d["title"])
    a = f'<a class="cid" href="#decisions/{e(d["id"])}" title="{e(d["id"])}: {e(t)}">{e(d["id"])}</a>'
    return f"{a} {e(t)}" if text else a


STATUS = {"decided": ("chip ok", "decided"), "open": ("chip wait", "your choice"), "draft": ("chip", "proposed")}


def ids_html(decs) -> str:
    """Every card by group: id, title, status and the choice once made. Read from the yaml on each request."""
    rows = []
    for g in groups():
        cs = [d for d in decs if d.get("group") == g["id"]]
        rows.append(f'<tr class="grp"><th colspan="4"><span class="pfx">{e(g.get("prefix", "?"))}</span> {e(g["title"])}</th></tr>')
        for d in cs:
            cls, lab = STATUS.get(d.get("status", "open"), ("chip", d.get("status", "")))
            rows.append(f'<tr class="card" data-find="{e((d["id"] + " " + plain(d["title"]) + " " + plain(d.get("question", ""))).lower())}">'
                        f'<td>{cid(d, False)}</td><td>{e(plain(d["title"]))}<div class="hint">{e(plain(d.get("question", "")))}</div></td>'
                        f'<td><span class="{cls}">{lab}</span></td><td class="hint">{e(plain(d.get("choice", "")))}</td></tr>')
    return "".join(rows)


def briefs():
    """One row per piece of work, keyed by file name: design -> brief (approved) -> build -> audit -> spec updated."""
    out = []
    names = sorted({p.name for d in (DESIGNS, BRIEFS) for p in d.glob("*.md")}, reverse=True)
    for n in names:
        b, dz = BRIEFS / n, DESIGNS / n
        src = b if b.exists() else dz
        txt = src.read_text(encoding="utf-8")
        title = next((ln.lstrip("# ").strip() for ln in txt.splitlines() if ln.startswith("# ")), src.stem)
        line = lambda key: (m[1].strip() if b.exists() and (m := re.search(rf"^{key}:\s*(.+)$", txt, re.M)) else None)
        have = lambda p: rel(p) if p.exists() else None
        found = lambda p, pat: (m[1].strip() if p.exists() and (m := re.search(pat, p.read_text(encoding="utf-8"), re.M)) else None)
        out.append(dict(path=have(b), design=have(dz), build=have(BUILDS / n), audit=have(AUDITS / n), title=title,
                        approved=line("Approved(?: by you)?"), spec=line("Spec updated"),
                        session=found(BUILDS / n, r"^Next session:\s*(.+)$"),          # a build over several sessions
                        checkpoint=bool(found(AUDITS / n, r"^(Checkpoint:)")) and not found(AUDITS / n, r"^(## Final audit)"),
                        ids=sorted(set(re.findall(r"(?<![§\w.])([A-Z]\d{1,2})\b", txt)))))
    return out


def next_step(b):
    """What the piece of work needs next: (text, buttons). None when it is finished."""
    p = b["path"]
    if not p:
        return "has a design: write the brief.", launch_btn("brief", "Write the brief", b["design"], True)
    if not b["approved"]:
        return "waits for your approval.", (f'<a class="btn" href="/doc/{p}">Read</a> '
                                             f'<button type="button" class="btn primary" data-approve="{e(p)}">Approve</button>')
    if not b["build"]:
        return "is approved: build it.", launch_btn("build", "Build", p, True)
    note = f'<a class="btn" href="/doc/{b["build"]}">Build note</a> '
    if b["session"]:
        return (f"is being built: session {e(b['session'])} next.",
                note + launch_btn("audit", "Checkpoint audit", p) + " " + launch_btn("build", f"Continue: session {e(b['session'])}", p, True))
    if not b["audit"] or b["checkpoint"]:
        return "is built: audit it.", note + launch_btn("audit", "Final audit" if b["checkpoint"] else "Audit", p, True)
    if not b["spec"]:
        return ("is audited: say which findings to fix (Fix), then update the spec.",
                f'<a class="btn" href="/doc/{b["audit"]}">Audit</a> ' + launch_btn("build", "Fix", p) + " " + launch_btn("spec", "Update spec", p, True))
    return None


def git():
    run = lambda *a: subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    return dict(branch=run("branch", "--show-current"), dirty=str(len(run("status", "--porcelain").splitlines())),
                last=run("log", "-1", "--format=%h %s (%cr)"))  # all str


def tests():
    f = BOARD / "tests.json"
    return json.loads(f.read_text()) if f.exists() else None


def state_key() -> str:
    paths = [ROOT / "README.md", ROOT / "docs" / "decisions.yaml", BOARD / "inbox.md", FIG_CACHE,
             *(HERE / n for n in ("dashboard.py", "decisions.js", "decisions.css", "curves.css", "writeup.css")), BOARD / "tests.json", BOARD / "tests.running",
             ROOT / ".git" / "HEAD", *(p for d in (DESIGNS, BRIEFS, BUILDS, AUDITS) for p in d.glob("*.md")), *(ROOT / "reports").glob("*.html")]
    return str(hash(tuple((str(p), p.stat().st_mtime) for p in paths if p.exists())))


def launch_btn(action, label, arg="", primary=False):
    cls = "btn primary" if primary else "btn"
    return f'<button type="button" class="{cls}" data-launch="{action}" data-arg="{e(arg)}" title="Opens a terminal tab with Claude doing this">{label}</button>'


def plural(n, word):
    return f"{n} {word}{'s' if n != 1 else ''}"


def todo_items(st, bs, board_url):
    kept = [d for d in st["draft"] if d.get("kept")]
    fresh = [d for d in st["draft"] if not d.get("kept")]
    ids = lambda ds: "; ".join(cid(d) for d in ds)
    inbox = BOARD / "inbox.md"
    board_btn = f'<a class="btn primary" href="{board_url}">Open the board</a>'  # board_url is the Decisions tab
    out = []
    if inbox.exists():
        out.append((f"Your marks from the board ({ago(inbox.stat().st_mtime)}) are waiting to be recorded.",
                    launch_btn("record", "Record them", primary=True) + ' <a class="btn" href="/doc/data/_board/inbox.md">Read what was sent</a>'))
    if fresh:
        out.append((f"{plural(len(fresh), 'proposed question')} to keep or drop: {ids(fresh)}.", board_btn))
    if kept:
        out.append((f"{plural(len(kept), 'kept question')} to research: {ids(kept)}.",
                    launch_btn("research", "Research them", " ".join(d["id"] for d in kept), True)))
    if st["open"]:
        out.append((f"{plural(len(st['open']), 'choice')} waiting for you: {ids(st['open'])}.", board_btn))
    for b in bs:
        if (nx := next_step(b)):
            out.append((f"<b>{e(b['title'])}</b> {nx[0]}", nx[1]))
    if not out:
        out.append(("Nothing waits on you. Pick the next area below and press Scope.", ""))
    return "".join(f'<div class="todo"><p>{t}</p><div>{b}</div></div>' for t, b in out)


def progress_html():
    out, opened = [], False
    for title, items in stages():
        n, total = sum(d for d, _ in items), len(items)
        show = not opened and title.startswith("Stage") and n < total
        opened = opened or show
        lis = "".join(f'<li class="{"done" if d else ""}">{e(x)}</li>' for d, x in items)
        chip = "chip ok" if n == total else "chip"
        out.append(f'<div class="panel"><h3><span>{e(title)}</span><span class="{chip}">{n} of {total}</span></h3>'
                   f'<div class="meter"><i style="width:{100 * n / total:.0f}%"></i></div>'
                   f'<details{" open" if show else ""}><summary>Items</summary><ul class="items">{lis}</ul></details></div>')
    return "".join(out)


def briefs_html(bs, by_id):
    rows = []
    for b in bs:
        chips = " ".join(cid(by_id[i], False) for i in b["ids"] if i in by_id) or '<span class="chip">no cards</span>'
        step = lambda label, path, done=None: (f'<a class="chip ok" href="/doc/{path}">{label}</a>' if path and done is not False
                                               else f'<span class="chip">{label}</span>')
        steps = " ".join([step("design", b["design"]), step("brief", b["path"]), step("approved", b["path"], bool(b["approved"])),
                          step("build", b["build"]), step("audit", b["audit"]), step("spec", b["path"], bool(b["spec"]))])
        nx = next_step(b)
        done = '<span class="chip ok">done</span>'
        rows.append(f'<tr><td><a href="/doc/{b["path"] or b["design"]}">{e(b["title"])}</a><br>{chips}</td>'
                    f'<td>{steps}</td><td class="r">{nx[1] if nx else done}</td></tr>')
    return "".join(rows) or '<tr><td colspan="3">Nothing in flight. Work starts with Design once cards are decided.</td></tr>'


def step_rows(bs):
    """Brief, Build, Audit and Spec rows for the launch panel: each picks a piece of work from a list."""
    designs = [b["design"] for b in bs if b["design"] and not b["path"]]
    approved = [b["path"] for b in bs if b["approved"]]
    rows = [("brief", "Brief", designs, "the page you read and approve, from a design"),
            ("build", "Build", approved, "builds an approved brief; again after the audit to fix what you picked"),
            ("audit", "Audit", [b["path"] for b in bs if b["build"]], "the auditor checks the build against brief and design"),
            ("spec", "Spec", [b["path"] for b in bs if b["audit"]], "SPEC and README describe what was built")]
    out = []
    for action, label, opts, hint in rows:
        if opts:
            sel = "".join(f'<option value="{e(p)}">{e(Path(p).stem)}</option>' for p in opts)
            out.append(f'{launch_btn(action, label)}<select id="arg-{action}">{sel}</select><span class="hint">{hint}</span>')
        else:
            out.append(f'<button type="button" class="btn" disabled>{label}</button><span class="hint">nothing ready for this step yet</span>'
                       f'<span class="hint">{hint}</span>')
    return "\n".join(out)


def housekeeping():
    """Counts that should stay flat or shrink; growth here is work piling up."""
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    v2 = len(re.findall(r"^- \[ \] V2\.\d+", readme, re.M))
    xfail = sum(t.read_text(encoding="utf-8").count("mark.xfail") for t in (ROOT / "tests").glob("test_*.py"))
    ntests = sum(len(re.findall(r"^\s*def test_", t.read_text(encoding="utf-8"), re.M)) for t in (ROOT / "tests").glob("test_*.py"))
    notes = len(list((ROOT / "docs" / "notes").glob("*.md")))
    exps = len(list((ROOT / "experiments").glob("*.py")))
    return (f'<p class="hint">{ntests} test functions · {xfail} xfail · {v2} open on the V2 list · {notes} notes · {exps} experiments'
            f' <span title="These should stay flat or shrink between stages. Growth is work piling up.">ⓘ</span></p>')


def tests_html():
    t = tests()
    if not t:
        return "<p>Not run from here yet.</p>"
    chip = "chip ok" if t["code"] == 0 else "chip bad"
    return (f'<p><span class="{chip}">{e(t["summary"])}</span> {ago(t["time"])} on {e(t.get("branch", ""))}</p>'
            f'<details><summary>Output</summary><pre class="tests">{e(t["tail"])}</pre></details>')


def dashboard() -> str:
    board, decs = cards()
    st = {k: [d for d in decs if d.get("status", "open") == k] for k in ("draft", "open", "decided")}
    bs, g = briefs(), git()
    briefed = {i for b in bs for i in b["ids"]}
    unbriefed = [d for d in st["decided"] if d["id"] not in briefed]
    kept = " ".join(d["id"] for d in st["draft"] if d.get("kept"))
    board_url = "#decisions"
    board_body_html, board_script = board_html()
    by_id = {d["id"]: d for d in decs}
    running = (BOARD / "tests.running").exists()
    groups = " · ".join(f"{gr} {sum(d.get('group') == gr for d in decs)}" for gr in dict.fromkeys(d.get("group") for d in decs))
    pages = sorted((ROOT / "reports").glob("*.html"), key=lambda p: -p.stat().st_mtime)
    prow = "".join(f'<tr><td><a href="/{p.name}">{e(p.stem.replace("_", " "))}</a></td><td class="r">{ago(p.stat().st_mtime)}</td></tr>' for p in pages)
    docs = [ROOT / "README.md", ROOT / "SPEC.md", ROOT / "CLAUDE.md", *sorted((ROOT / "docs").glob("*.md")),
            *sorted((ROOT / "docs" / "notes").glob("*.md"), reverse=True)]
    drow = "".join(f'<tr><td><a href="/doc/{rel(p)}">{rel(p)}</a></td><td class="r">{ago(p.stat().st_mtime)}</td></tr>' for p in docs if p.exists())
    run_btn = f'<button type="button" class="btn" id="run-tests"{" disabled" if running else ""}>{"Running…" if running else "Run full suite"}</button>'
    body = f"""<main>
<header class="top"><h1>RandR</h1>
<div class="bar"><span>Branch <b>{e(g["branch"])}</b></span><span><b>{g["dirty"]}</b> uncommitted files</span><span>Last commit {e(g["last"])}</span>
<span>Board: <b>{e(board.get("title", ""))}</b></span></div>
<nav class="tabs" role="tablist"><a href="#overview" data-tabfor="overview">Overview</a><a href="#decisions" data-tabfor="decisions">Decisions <span class="chip">{len(st["draft"]) + len(st["open"])} open</span></a><a href="#ids" data-tabfor="ids">Card ids</a></nav></header>

<div data-tab="overview">

<section><h2>What waits on you</h2><div class="next">{todo_items(st, bs, board_url)}</div></section>

<section><h2>Start a session</h2><p class="sec-lede">Each button opens a new Windows Terminal tab with Claude in this repo, already working on that step. What it produces shows up here, on the board, or as a page.</p>
<div class="panel launch">
{launch_btn("scope", "Scope", "", True)}<input id="arg-scope" placeholder="Area to find open questions in, e.g. Stage 2 pricers"><span class="hint">proposes questions on the board</span>
{launch_btn("research", "Research")}<input id="arg-research" placeholder="Card ids, e.g. P1 P3" value="{e(kept)}"><span class="hint">options, evidence, a challenge</span>
{launch_btn("record", "Record")}<span class="hint">applies what you sent from the board</span><span></span>
{launch_btn("design", "Design")}<input id="arg-design" placeholder="Card ids, or empty for every decided card not in a brief"><span class="hint">the software plan; {plural(len(unbriefed), "decided card")} not in a brief</span>
{step_rows(bs)}
{launch_btn("free", "Open")}<input id="arg-free" placeholder="Anything else: a question, a fix, something to explain"><span class="hint">a plain session</span>
</div></section>

<section><h2>Progress</h2><div class="grid">{progress_html()}</div></section>

<section><div class="grid">
<div class="panel"><h3><span>Decisions</span><a class="btn" href="{board_url}">Board</a></h3>
<div class="counts"><span><b>{len(st["draft"])}</b>proposed</span><span><b>{len(st["open"])}</b>to choose</span><span><b>{len(st["decided"])}</b>decided</span></div>
<p class="hint">{e(groups)}</p></div>
<div class="panel"><h3><span>Tests</span>{run_btn}</h3>{tests_html()}{housekeeping()}</div>
</div></section>

<section><h2>Work in flight</h2><p class="sec-lede">Design, brief (you approve), build, audit, spec. Each step's file opens from its chip.</p><div class="panel"><table><tr><th>Work</th><th>Steps</th><th></th></tr>{briefs_html(bs, by_id)}</table></div></section>

<section><div class="grid">
<div class="panel"><h3>Pages</h3><table>{prow}</table></div>
<div class="panel"><h3>Documents</h3><table>{drow}</table></div>
</div></section>
</div>

<div data-tab="decisions" hidden>{board_body_html}</div>

<div data-tab="ids" hidden><section><h2>Card ids</h2><p class="sec-lede">A card id is its group's letter plus a number: P2 is the second pricers card. Click an id to open the card on the board. SPEC sections are written with a section sign (§B8), so a bare letter and number is always a card.</p>
<div class="panel"><input id="find" type="search" placeholder="Find a card: an id, or words from its title or question" autocomplete="off">
<table class="ids">{ids_html(decs)}</table></div></section></div>
</main><div id="toast" role="status"></div>
"""
    return HEAD.format(title="RandR dashboard", css=css()) + body + board_script + DASH_JS + KATEX_JS + "</body></html>"


def doc_page(path: Path) -> str:
    src = path.read_text(encoding="utf-8").replace("</script", "<\\/script")
    ids = json.dumps([d["id"] for d in cards()[1]])
    body = (f'<main><div class="crumbs"><a href="/">Dashboard</a><span>{e(rel(path))}</span><span>updated {ago(path.stat().st_mtime)}</span></div>'
            f'<article class="doc" id="doc"></article></main><script id="src" type="text/plain">{src}</script><script>const CARD_IDS = {ids};</script>')
    return HEAD.format(title=e(path.name), css=css()) + body + DOC_JS + "</body></html>"
