"""Model + code + figures -> one html file."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

from randr.dashboard.style import css as randr_css

from . import figures
from .code import Code, highlight
from .model import Model
from .tex import Tex, katex_css
from .text import Prose

HERE = Path(__file__).parent
esc = html.escape


def layer_order(root: Path) -> list[str]:
    """Packages in the one-way import order (tests/test_imports.py LAYERS), so the code index reads bottom-up."""
    import ast
    t = ast.parse((root / "tests" / "test_imports.py").read_text(encoding="utf-8"))
    for n in t.body:
        if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") == "LAYERS":
            d = ast.literal_eval(n.value)
            return sorted(d, key=lambda k: (d[k], k))
    return []


def nolinks(h: str) -> str:
    """A card is itself a link, so links inside its text are dropped (the words stay)."""
    return re.sub(r"</?a\b[^>]*>", "", h)


def render(root: Path, code: Code, m: Model, where: dict, plumb: dict):
    errs: list[str] = []
    tex = Tex()
    P = Prose(code, tex, m.outputs, m.checks, errs)
    figs, ferrs = figures.make(root, m.outputs)
    errs += ferrs
    titles = {i: o["title"] for i, o in m.outputs.items()}
    order = [o for L in m.layers for o in L.get("outputs", []) if o in m.outputs]
    layer_of = {o: L["title"] for L in m.layers for o in L.get("outputs", [])}

    # ---- graph
    def upstream(i, seen=None):
        seen = [] if seen is None else seen
        for d in m.outputs[i].get("inputs") or []:
            if d not in seen:
                upstream(d, seen)
                seen.append(d)
        return seen
    used_by = {i: [j for j in order if i in (m.outputs[j].get("inputs") or [])] for i in order}
    guards: dict[str, list] = {}
    for i in order:
        for n, s in enumerate(m.outputs[i]["steps"], 1):
            for ck in s.get("checks") or []:
                guards.setdefault(ck, []).append((i, n))
    # ---- the walk plan: what a walk of each output shows in full, and what it folds
    data_layer = {o for o in m.layers[0].get("outputs", [])} if m.layers else set()

    def mode(o: str, target: str) -> str:
        w = m.outputs[o].get("walk")
        if w:
            return w
        if o == target:
            return "full"
        if o in data_layer and not (m.outputs[o].get("inputs") or []):
            return "entry"          # nothing upstream of it, and it is data: where data enters
        if o in data_layer and target not in data_layer:
            return "fold"
        return "full" if o in (m.outputs[target].get("inputs") or []) else "fold"

    walkplan = {t: {o: mode(o, t) for o in upstream(t)} for t in order}
    derivations = {}
    drv_html = []
    for t in order:
        drv = m.outputs[t].get("derivation")
        if not drv:
            continue
        P.where = t
        rows_drv = "".join(
            f'<div class="drv-row"><div class="drv-src"><a href="#/o/{f["id"]}">{esc(titles[f["id"]])}</a>'
            f'<a class="rel" href="#/walk/{f["id"]}">walk</a></div>'
            f'<div class="drv-gives">{P.inline(f["gives"])}</div></div>'
            for f in (drv.get("from") or [])
        )
        if rows_drv:
            drv_html.append(f'<template id="drv-{t}"><div class="panel drv-from"><h3>What enters this derivation</h3>{rows_drv}</div></template>')
        seq = []
        for pi, s in enumerate(drv.get("steps") or []):
            if s.get("phase"):
                why = f'<p class="cap">{P.inline(s["why"])}</p>' if s.get("why") else ""
                tid = f"drv-{t}-p{pi}"
                drv_html.append(f'<template id="{tid}"><details class="drv-phase" open><summary><h2>{P.inline(s["phase"])}</h2>{why}</summary><div class="drv-phase-body"></div></details></template>')
                seq.append({"phase": tid})
            if s.get("output"):
                seq.append({"output": s["output"], "include": s.get("include") or []})
        derivations[t] = seq
    tests_dir = root / "tests"
    test_text = {p.name: p.read_text(encoding="utf-8") for p in sorted(tests_dir.glob("test_*.py"))}

    def tested_by(fn: str) -> list[str]:
        name = fn.split(".")[-1]
        return [f for f, t in test_text.items() if re.search(rf"\b{re.escape(name)}\b", t)]

    # ---- pieces
    def code_card(c: dict, note: str | None = None) -> str:
        P.where = c.get("fn", "")
        sym = code.resolve(c["fn"])
        rows, cut = code.snippet(sym, c.get("from"), c.get("to"))
        body = "\n".join(f'<span class="l"><b>{n}</b>{highlight(t)}</span>' for n, t in rows)
        rel = sym.path.relative_to(root).as_posix()
        cap = f'<figcaption><span class="f">{esc(rel)}</span><span class="fn">{esc(sym.name)}</span></figcaption>'
        nt = f'<div class="cnote">{P.inline(note)}</div>' if note else ""
        return f'<figure class="code">{cap}<pre>{body}</pre>{nt}</figure>'

    def uses_list(refs: list[str]) -> str:
        if not refs:
            return ""
        from .code import MAX_LINES
        li = []
        for r in refs:
            s = code.resolve(r)
            d = esc(s.doc.split("\n")[0][:110]) if s.doc else ""
            rows, _ = code.snippet(s)
            extra = len(rows) - MAX_LINES
            shown = rows[:MAX_LINES]
            body = "\n".join(f'<span class="l"><b>{n}</b>{highlight(t)}</span>' for n, t in shown)
            rel = esc(s.path.relative_to(root).as_posix())
            nt = f'<div class="cnote">… {extra} more lines in <code>{rel}</code></div>' if extra > 0 else ""
            card = f'<figure class="code"><figcaption><span class="f">{rel}</span><span class="fn">{esc(s.name)}</span></figcaption><pre>{body}</pre>{nt}</figure>'
            li.append(f'<details class="use-item"><summary><code>{esc(s.name)}</code> <span class="rel">{rel}</span>{(" " + d) if d else ""}</summary>{card}</details>')
        return f'<div class="uses"><h4>Also used in this step</h4>{"".join(li)}</div>'

    def chip_checks(ids: list[str]) -> str:
        return "".join(f'<a class="chip ck k-{m.checks[c]["kind"]}" href="#/checks/{c}"><span>{m.checks[c]["kind"]}</span>{esc(m.checks[c]["title"])}</a>' for c in ids)

    def step(oid: str, n: int, s: dict) -> str:
        P.where = f"{oid} step {n}"
        math = P.display(s["math"]) if s.get("math") else ""
        cards = "".join(code_card(c, c.get("note")) for c in s["code"])
        ck = f'<div class="checked"><b>Checked here</b>{chip_checks(s["checks"])}</div>' if s.get("checks") else ""
        return (f'<article class="step" id="s-{oid}-{n}" data-o="{oid}">'
                f'<div class="st-l"><h3><span class="n">{n}</span>{P.inline(s["title"])}</h3>'
                f'<div class="io in"><b>In</b><span>{P.inline(s["in"])}</span></div>'
                f'<div class="say">{P.paras(s["text"])}</div>{math}'
                f'<div class="io out"><b>Out</b><span>{P.inline(s["out"])}</span></div>{ck}</div>'
                f'<div class="st-r">{cards}{uses_list(s.get("uses") or [])}</div></article>')

    def links(ids):
        return "".join(f'<li><a href="#/o/{i}">{esc(titles[i])}</a></li>' for i in ids) or '<li class="rel">nothing: it is read from the stored feeds</li>'

    def facts_html(i):
        return "".join(f'<div class="stat"><div class="l">{esc(l)}</div><div class="v">{esc(v)}</div></div>' for l, v in figs[i]["facts"])

    # ---- output views
    views: list[str] = []
    n_steps = n_codes = 0
    for L in m.layers:
        for i in L.get("outputs", []):
            if i not in m.outputs:
                continue
            o = m.outputs[i]
            P.where = i
            up = upstream(i)
            steps = "".join(step(i, n, s) for n, s in enumerate(o["steps"], 1))
            n_steps += len(o["steps"])
            n_codes += sum(len(s["code"]) for s in o["steps"])
            cks = sorted({c for s in o["steps"] for c in s.get("checks") or []}, key=list(m.checks).index)
            stored = "".join(f"<li><code>{esc(s)}</code></li>" for s in o.get("stored") or []) or '<li class="rel">not stored: computed when asked</li>'
            lin = "".join(f'<li><a href="#/o/{u}">{esc(titles[u])}</a><span>{nolinks(P.inline(m.outputs[u]["gist"]))}</span></li>' for u in up)
            ckrows = "".join(
                f'<li><a href="#/checks/{c}">{esc(m.checks[c]["title"])}</a> <span class="kind k-{m.checks[c]["kind"]}">{m.checks[c]["kind"]}</span>'
                f'<span class="rel">{P.inline(m.checks[c]["tolerance"])}</span></li>' for c in cks) or '<li class="rel">no check is attached to this output</li>'
            views.append(f"""<section class="view" id="v-o-{i}" data-route="o/{i}" data-inputs="{' '.join(o.get('inputs') or [])}" hidden>
<div class="crumb"><a href="#/">Outputs</a> / {esc(layer_of[i])}</div>
<div class="o-head"><h1>{esc(o['title'])}</h1><p class="gist">{P.inline(o['gist'])}</p></div>
<div class="hero">
  <div class="panel figbox">{figs[i]['hero']}<p class="cap">{esc(figs[i]['caption'])}</p></div>
  <aside class="side">
    <div class="stats2">{facts_html(i)}</div>
    <h4>Made from</h4><ul class="plain">{links(o.get('inputs') or [])}</ul>
    <h4>Feeds into</h4><ul class="plain">{links(used_by[i]) if used_by[i] else '<li class="rel">an end product</li>'}</ul>
    <h4>Stored in</h4><ul class="plain">{stored}</ul>
  </aside>
</div>
<div class="lineage panel"><h2>Everything it rests on, in order</h2>
<p class="cap">Each line is an output of its own with its own derivation. <a class="btn" href="#/walk/{i}">Walk the derivation: what it directly rests on in full, the rest folded</a></p>
<ol>{lin or '<li class="rel">It starts here: nothing upstream.</li>'}</ol></div>
<h2 class="sh">How it is made <span class="rel">{len(o['steps'])} steps</span></h2>
<div class="steps">{steps}</div>
<h2 class="sh">What is checked <span class="rel"><a href="#/checks">all checks</a></span></h2>
<ul class="cklist">{ckrows}</ul>
</section>""")

    # ---- home
    api_n = len(where) + len(plumb)
    gallery = []
    for L in m.layers:
        cards = []
        for i in L.get("outputs", []):
            o = m.outputs[i]
            nk = len({c for s in o["steps"] for c in s.get("checks") or []})
            cards.append(f'<a class="card" href="#/o/{i}"><div class="fig">{figs[i]["thumb"]}</div><h3>{esc(o["title"])}</h3>'
                         f'<p>{nolinks(P.inline(o["gist"]))}</p><div class="meta">{len(o["steps"])} steps<span>{nk} check{"s" if nk != 1 else ""}</span></div></a>')
        gallery.append(f'<section class="layer"><div class="sec-h"><h2>{esc(L["title"])}</h2><p class="cap">{P.inline(L.get("blurb", ""))}</p></div><div class="cards">{"".join(cards)}</div></section>')
    home = f"""<section class="view" id="v-home" data-route="" hidden>
<section class="verdict"><h1>All {len(where) + len(plumb)} public functions and classes in <code>src/randr</code> are accounted for on this page: {len(where)} in the derivations of {len(order)} outputs, {len(plumb)} as plumbing.</h1>
<div class="stats">
<div class="stat"><div class="l">Outputs</div><div class="v">{len(order)}</div></div>
<div class="stat"><div class="l">Derivation steps</div><div class="v">{n_steps}<small>{n_codes} code excerpts</small></div></div>
<div class="stat"><div class="l">Checks</div><div class="v">{len(m.checks)}<small>all on one page</small></div></div>
<div class="stat"><div class="l">Code on the page</div><div class="v">{len(where)}<small>of {api_n}</small></div></div>
<div class="stat"><div class="l">Not accounted for</div><div class="v">0<small>the build fails otherwise</small></div></div>
</div></section>
<p class="cap lead">Open an output to see how it is made, stage by stage, as maths next to the code that does it. Or ask a question in the search box above.</p>
{''.join(gallery)}
</section>"""

    # ---- checks
    by_layer: dict[str, list[str]] = {}
    for c in m.checks:
        first = guards[c][0][0]
        by_layer.setdefault(layer_of[first], []).append(c)
    cview = []
    for L in m.layers:
        ids = by_layer.get(L["title"], [])
        if not ids:
            continue
        cards = []
        for c in ids:
            ck = m.checks[c]
            P.where = f"check {c}"
            gl = ", ".join(f'<a href="#/o/{o}/{n}">{esc(titles[o])}, step {n}</a>' for o, n in guards[c])
            tb = tested_by(ck["code"]["fn"])
            cards.append(f"""<article class="check" id="ck-{c}"><h3>{P.inline(ck['title'])} <span class="kind k-{ck['kind']}">{ck['kind']}</span></h3>
<div class="ck-grid"><div>
<dl><dt>What is tested</dt><dd>{P.paras(ck['tests'])}{P.display(ck['math']) if ck.get('math') else ''}</dd>
<dt>Tolerance</dt><dd>{P.inline(ck['tolerance'])}</dd>
<dt>On failure</dt><dd>{P.inline(ck['on_fail'])}</dd>
<dt>Guards</dt><dd>{gl}</dd>
<dt>Unit tests that touch it</dt><dd>{', '.join(f'<code>tests/{esc(t)}</code>' for t in tb[:4]) or '<span class="rel">none name it directly</span>'}</dd></dl>
</div><div>{code_card(ck['code'], ck['code'].get('note'))}</div></div></article>""")
        cview.append(f'<section class="layer"><div class="sec-h"><h2>{esc(L["title"])}</h2></div>{"".join(cards)}</section>')
    kinds = {}
    for ck in m.checks.values():
        kinds[ck["kind"]] = kinds.get(ck["kind"], 0) + 1
    kindline = " ".join(f'<span class="kind k-{k}">{k} {n}</span>' for k, n in sorted(kinds.items()))
    checks_view = f"""<section class="view" id="v-checks" data-route="checks" hidden>
<div class="o-head"><h1>Everything the system checks</h1><p class="gist">{len(m.checks)} checks, each with what is tested, how close is close enough, and what the code does when it fails. {kindline}</p></div>
{''.join(cview)}</section>"""

    # ---- code index
    api = code.public_api()
    pk_order = layer_order(root)
    pk = lambda ref: ref.split(".")[1]
    rows = []
    for ref in sorted(api, key=lambda r: (pk_order.index(pk(r)) if pk(r) in pk_order else 99, r)):
        s = api[ref]
        if ref in where:
            at = ", ".join(sorted({(f'<a href="#/o/{o}/{n}">{esc(titles[o])} {n}</a>' if o != "check" else f'<a href="#/checks/{n}">check: {esc(m.checks[n]["title"])}</a>') for o, n in where[ref]}))
        else:
            at = f'<span class="plumb">plumbing</span> {esc(plumb[ref])}'
        d = esc(s.doc.split("\n")[0][:100])
        rows.append(f'<tr data-pkg="{pk(ref)}"><td><code>{esc(s.module.removeprefix("randr."))}</code></td><td><code>{esc(s.name)}</code></td><td class="m">{s.kind}</td><td class="m">{d}</td><td>{at}</td></tr>')
    def made(s):
        return ", ".join('<a href="#/o/%s">%s</a>' % (o, esc(titles[o])) for o in s.get("makes") or [])

    scripts = "".join(f'<tr><td><code>scripts/{esc(s["file"])}</code></td><td>{P.inline(s["does"])}</td><td>{made(s)}</td></tr>' for s in m.scripts)
    code_view = f"""<section class="view" id="v-code" data-route="code" hidden>
<div class="o-head"><h1>Where every piece of code is used</h1><p class="gist">Each public function or class in <code>src/randr</code>, in import order (lowest layer first), with the steps that use it. Underscore helpers are shown inside the code of the step that calls them. Plumbing is code that makes no number: reading, writing, page building.</p></div>
<div class="panel"><div class="tbl-wrap"><table><thead><tr><th>module</th><th>name</th><th>kind</th><th>what the code says it is</th><th>used in</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div></div>
<h2 class="sh">Scripts that run it</h2><div class="panel"><div class="tbl-wrap"><table><thead><tr><th>script</th><th>what it does</th><th>makes</th></tr></thead><tbody>{scripts}</tbody></table></div></div>
</section>"""

    # ---- search index
    idx = []
    for i in order:
        o = m.outputs[i]
        idx.append(dict(t=o["title"], k="output", u=f"o/{i}", s=" ".join([o["title"], o["gist"]])))
        for n, s in enumerate(o["steps"], 1):
            idx.append(dict(t=f'{o["title"]} / {s["title"]}', k="step", u=f"o/{i}/{n}", s=" ".join([s["title"], s["in"], s["out"], s["text"]] + [c["fn"] for c in s["code"]])))
    for c, ck in m.checks.items():
        idx.append(dict(t=ck["title"], k="check", u=f"checks/{c}", s=" ".join([ck["title"], ck["tests"], ck["tolerance"], ck["on_fail"], ck["code"]["fn"]])))
    for ref, s in api.items():
        if ref in where:
            o, n = where[ref][0]
            idx.append(dict(t=ref.removeprefix("randr."), k="code", u=f"o/{o}/{n}" if o != "check" else f"checks/{n}", s=ref + " " + s.doc.split("\n")[0]))
    index_json = json.dumps(idx).replace("</", "<\\/")
    derivations_json = json.dumps(derivations).replace("</", "<\\/")

    css = randr_css("randr") + katex_css() + (HERE / "assets" / "page.css").read_text(encoding="utf-8")
    js = (HERE / "assets" / "app.js").read_text(encoding="utf-8")
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RandR · System map</title>
<meta name="color-scheme" content="light">
<script>try{{var s=localStorage.getItem("color-scheme");if(s)document.querySelector('meta[name="color-scheme"]').content=s}}catch(e){{}}</script>
<style>{css}</style>
</head>
<body>
<header class="top"><div class="wrap">
  <a class="brand" href="#/">RandR<span>/</span>System map</a>
  <nav class="nav"><a href="#/" data-nav="">Outputs</a><a href="#/checks" data-nav="checks">Checks</a><a href="#/code" data-nav="code">Code</a></nav>
  <div class="search"><input id="q" type="search" placeholder="How is ... treated?  (try: dividend, stale, tolerance, VaR)" autocomplete="off"><div id="hits" hidden></div></div>
  <div class="sp"></div>
  <button type="button" class="theme-btn" id="theme"><span class="to-dark">Dark theme</span><span class="to-light">Light theme</span></button>
</div></header>
<main class="wrap">
{home}
{''.join(views)}
{checks_view}
{code_view}
<section class="view" id="v-walk" data-route="walk" hidden></section>
<section class="view" id="v-missing" data-route="404" hidden><div class="o-head"><h1>No such page</h1><p class="gist"><a href="#/">Back to the outputs</a></p></div></section>
{''.join(drv_html)}
</main>
<dialog id="ckd" aria-label="Check"><button type="button" class="ckd-x" aria-label="Close">Close</button><div class="ckd-body"></div></dialog>
<script id="index" type="application/json">{index_json}</script>
<script id="walkplan" type="application/json">{json.dumps(walkplan)}</script>
<script id="derivations" type="application/json">{derivations_json}</script>
<script id="walklayers" type="application/json">{json.dumps([{"t": L["title"], "o": L.get("outputs", [])} for L in m.layers])}</script>
<script id="titles" type="application/json">{json.dumps(titles)}</script>
<script>{js}</script>
</body>
</html>"""
    page, terrs = tex.render(page)
    errs += terrs
    left = re.findall(r"@@M\d+@@", page)
    stats = dict(outputs=len(order), steps=n_steps, checks=len(m.checks), code=len(where), plumbing=len(plumb), formulas=len(tex.items))
    return page, stats, errs
