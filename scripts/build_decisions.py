"""Build reports/decisions.html: the open-decisions board, from docs/decisions.yaml.

    uv run python scripts/build_decisions.py

Each card shows the question, why it matters, numbers and charts from this data set (computed by the curves page's
figures()), the options with what each leads to, and the recommendation. Choices and notes are kept in the browser
(localStorage); "Export" copies them as text to paste back into the conversation. Decided cards (status: decided in
the YAML) drop to a short list at the bottom.
"""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import yaml

import build_curves_surfaces as cs

SRC = Path("docs/decisions.yaml")
OUT = Path("reports/decisions.html")
HERE = Path(__file__).parent
TOKEN = re.compile(r"\{\{\s*([\w.]+)(?::([^}]+))?\s*\}\}")


def numbers():
    F, S = cs.cached_figures()
    S["q_div_1y"] = S["q_div"][1.0]
    S["q_fut_lo"] = min(q for _, _, q in S["q_fut"])
    S["q_fut_hi"] = max(q for _, _, q in S["q_fut"])
    S["vol_pca_rest"] = 100 - S["vol_pca3"]
    S["truth_rmse_jw"], S["truth_rmse_es"] = S["truth_rmse"]
    vs = S["vs"]
    vs["t_fit_ms"], vs["t_all_min"] = vs["t_fit"] * 1000, vs["t_all"] / 60
    return F, S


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
    body = f"""<div class="dec-text">
    <p class="why"><b>Why it matters.</b> {f(d['why'])}</p>
    {f'<ul class="ctx">{ctx}</ul>' if ctx else ''}
    <fieldset class="opts-set"><legend>Options</legend>{''.join(opts)}</fieldset>
    <p class="rec-why"><b>Recommendation: {d['rec']}.</b> {f(d['rec_why'])}</p>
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


def page(doc, S, F):
    decs = doc["decisions"]
    open_ = [d for d in decs if d.get("status", "open") != "decided"]
    done = [d for d in decs if d.get("status") == "decided"]
    blocks = {}
    for d in decs:
        for x in d.get("depends", []):
            blocks.setdefault(x, []).append(d["id"])
    css = "".join((HERE / n).read_text(encoding="utf-8") for n in ("writeup.css", "curves.css", "decisions.css"))
    meta = {d["id"]: {"title": re.sub(r"<[^>]+>", "", fill(d["title"], S)), "rec": d["rec"], "stakes": d["stakes"], "rev": d.get("rev", 1),
                      "labels": {o["key"]: re.sub(r"<[^>]+>", "", fill(o["label"], S)) for o in d["options"]}} for d in open_}
    n_j = sum(d["stakes"] == "judgment" for d in open_)
    secs = []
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
        items = "".join(f'<li><b>{d["id"]}</b> {fill(d["title"], S)}: {d.get("choice", "")}</li>' for d in done)
        done_html = f'<section id="decided"><h2>Decided</h2><p class="sec-lede">Recorded in SPEC.md.</p><ul>{items}</ul></section>'
    nav = "".join(f'<a href="#g-{g["id"]}">{g["title"]}</a>' for g in doc["groups"] if any(d["group"] == g["id"] for d in open_))
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>Decisions: Stage 2 curves and surfaces</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&display=swap">
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
  onload="renderMathInElement(document.body, {{delimiters: [{{left: '\\\\[', right: '\\\\]', display: true}}, {{left: '\\\\(', right: '\\\\)', display: false}}], throwOnError: false}})"></script>
<style>{css}</style>
</head>
<body>
<main>
<header class="top">
  <h1>Decisions</h1>
  <p class="lede">Stage 2: curves and surfaces. {n_j} choices need your judgment; the other {len(open_) - n_j} are standard defaults you can accept as a group. Pick an option on each card, add a note if you want, then press Export and paste the text into the conversation.</p>
  <nav aria-label="On this page">{nav}<a href="curves_and_surfaces.html">Curves and surfaces explainer</a></nav>
</header>
<div class="toolbar" role="toolbar" aria-label="Board controls">
  <div class="progress"><span id="prog-text">0 of {len(open_)} chosen</span><span class="bar"><span id="prog-bar"></span></span></div>
  <div class="filters" role="group" aria-label="Show">
    <button type="button" class="btn f on" data-filter="all" aria-pressed="true">All</button>
    <button type="button" class="btn f" data-filter="judgment" aria-pressed="false">Needs judgment</button>
    <button type="button" class="btn f" data-filter="open" aria-pressed="false">Not chosen yet</button>
  </div>
  <div class="actions">
    <button type="button" class="btn primary" id="export">Export choices</button>
    <button type="button" class="btn" id="reset">Clear</button>
  </div>
</div>
{''.join(secs)}
{done_html}
<dialog id="exp-dlg" aria-labelledby="exp-h"><h2 id="exp-h">Your choices</h2><p id="exp-msg"></p>
<textarea id="exp-txt" rows="14" readonly></textarea><form method="dialog"><button class="btn primary">Close</button></form></dialog>
<footer><p>Generated by <code>scripts/build_decisions.py</code> from <code>docs/decisions.yaml</code>; numbers and charts from <code>data/canonical</code> via the curves page. Once a decision is made it moves into <code>SPEC.md</code> and leaves this board.</p></footer>
</main>
<script>
const META = {json.dumps(meta)};
{(HERE / "decisions.js").read_text(encoding="utf-8")}
</script>
</body>
</html>"""


def main():
    doc = yaml.safe_load(SRC.read_text(encoding="utf-8"))
    F, S = numbers()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page(doc, S, F), encoding="utf-8")
    n = sum(d.get("status", "open") != "decided" for d in doc["decisions"])
    print(f"wrote {OUT}: {OUT.stat().st_size / 1e3:.0f} kB, {n} open decisions")


if __name__ == "__main__":
    main()
