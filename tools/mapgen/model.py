"""Load the hand-written content (docs/map/*.yaml) and hold it against the code. Every disagreement is an error string; the build writes nothing while any exists.

Content files (docs/map/):
  layers.yaml     layers: [{id, title, blurb, outputs: [output ids in gallery order]}]
  <anything>.yaml outputs: [Output], checks: [Check]      (any number of such files)
  <any>.yaml also  plumbing: [{ref, why}]  public code that is no part of any derivation (ref: a symbol, a module, or a prefix)
  coverage.yaml   plumbing, scripts: [{file, does, makes: [output ids]}]

Output   id, title, gist, inputs: [output ids], walk (optional: entry | fold | full, overrides the walk rule), stored: [paths under the repo], steps: [Step]
Step     title, in, out, text, math (LaTeX, display; blank line between formulas), code: [CodeRef], uses: [refs], checks: [check ids]
CodeRef  fn (dotted path to a function, class or constant in src/randr), from / to (text of the first and last line to show),
         expect: [text that must occur in the symbol's source: a number or name the prose relies on], note
Check    id, title, kind (gate|repair|flag|drop|raise|diagnostic), tests (what is tested, prose), math, tolerance, on_fail, code: CodeRef
Prose fields take: $inline maths$, `code`, **bold**, [[o:output-id]], [[c:check-id]], and {{randr.module.CONSTANT}}, which is replaced by the
value in the code (so a number on the page cannot differ from the code).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from .code import MAX_LINES, Code

KINDS = ("gate", "repair", "flag", "drop", "raise", "diagnostic")
BANNED = re.compile(r"\b(audit|workbench|decisions?\.yaml|write-?up|brief)\b", re.I)   # the page is the product only


@dataclass
class Model:
    layers: list[dict]
    outputs: dict[str, dict]
    checks: dict[str, dict]
    plumbing: list[dict]
    scripts: list[dict]
    files: dict[str, str] = field(default_factory=dict)      # output or check id -> content file
    errors: list[str] = field(default_factory=list)


def load(root: Path, code: Code) -> Model:
    d = root / "docs" / "map"
    errs: list[str] = []

    def rd(p: Path):
        if not p.exists():
            return {}
        try:
            return yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except yaml.YAMLError as e:
            errs.append(f"{p.name}: not valid yaml: {str(e).splitlines()[0]}")
            return {}

    layers = rd(d / "layers.yaml").get("layers", [])
    cov = rd(d / "coverage.yaml")
    outputs, checks, files = {}, {}, {}
    plumbing = list(cov.get("plumbing") or [])
    for p in sorted(d.glob("*.yaml")):
        if p.name in ("layers.yaml", "coverage.yaml"):
            continue
        doc = rd(p)
        plumbing.extend(doc.get("plumbing") or [])
        for kind, bucket in (("outputs", outputs), ("checks", checks)):
            for item in doc.get(kind) or []:
                i = item.get("id", "?")
                if i in bucket:
                    errs.append(f"{p.name}: {kind[:-1]} id {i} is defined twice ({files[i]} and {p.name})")
                bucket[i] = item
                files[i] = p.name
        for k in doc:
            if k not in ("outputs", "checks", "plumbing"):
                errs.append(f"{p.name}: unknown top-level key {k!r}")
    m = Model(layers, outputs, checks, plumbing, cov.get("scripts") or [], files, errs)
    _validate(m, root, code)
    return m


def _ref(code: Code, errs: list[str], where: str, c: dict, need_snippet=True):
    """Check one CodeRef against the code; returns the Sym or None."""
    ref = c.get("fn")
    if not ref:
        errs.append(f"{where}: a code entry has no fn")
        return None
    try:
        sym = code.resolve(ref)
    except KeyError as e:
        errs.append(f"{where}: {e.args[0]}")
        return None
    src = "\n".join(sym.lines)
    for s in c.get("expect") or []:
        if str(s) not in src:
            errs.append(f"{where}: {ref} does not contain {s!r}, which the page relies on")
    if need_snippet:
        try:
            rows, _ = code.snippet(sym, c.get("from"), c.get("to"))
            if len(rows) > MAX_LINES:
                errs.append(f"{where}: {ref} shows {len(rows)} lines (max {MAX_LINES}); narrow it with from/to")
        except KeyError as e:
            errs.append(f"{where}: {e.args[0]}")
    return sym


def _validate(m: Model, root: Path, code: Code):
    e = m.errors
    in_layers = [o for L in m.layers for o in L.get("outputs", [])]
    for o in in_layers:
        if o not in m.outputs:
            e.append(f"layers.yaml lists output {o}, which no content file defines")
    for o in m.outputs:
        if o not in in_layers:
            e.append(f"output {o} ({m.files[o]}) is in no layer of layers.yaml")
    if len(in_layers) != len(set(in_layers)):
        e.append("layers.yaml lists an output twice")
    for i, o in m.outputs.items():
        w = f"{m.files[i]}:{i}"
        for k in ("title", "gist", "steps"):
            if not o.get(k):
                e.append(f"{w}: no {k}")
        if o.get("walk") not in (None, "entry", "fold", "full"):
            e.append(f"{w}: walk must be entry, fold or full")
        for dep in o.get("inputs") or []:
            if dep not in m.outputs:
                e.append(f"{w}: input {dep} is not an output")
        if o.get("derivation"):
            drv = o["derivation"]
            for item in drv.get("from") or []:
                did = item.get("id")
                if did not in m.outputs:
                    e.append(f"{w}: derivation.from {did} is not an output")
                if not item.get("gives"):
                    e.append(f"{w}: derivation.from {did} has no gives")
            for item in drv.get("steps") or []:
                if item.get("phase") and not item.get("output"):
                    continue
                did = item.get("output")
                if did not in m.outputs:
                    e.append(f"{w}: derivation.steps {did} is not an output")
                else:
                    nmax = len(m.outputs[did].get("steps") or [])
                    for idx in item.get("include") or []:
                        if not isinstance(idx, int) or idx < 1 or idx > nmax:
                            e.append(f"{w}: derivation.steps {did} step {idx} out of range 1..{nmax}")
        for s in o.get("stored") or []:
            if not list(root.glob(s)):
                e.append(f"{w}: stored path {s} does not exist")
        for n, s in enumerate(o.get("steps") or [], 1):
            ws = f"{w} step {n} ({s.get('title', '?')})"
            for k in ("title", "in", "out", "text", "code"):
                if not s.get(k):
                    e.append(f"{ws}: no {k}")
            for c in s.get("code") or []:
                _ref(code, e, ws, c)
            for u in s.get("uses") or []:
                try:
                    code.resolve(u)
                except KeyError as x:
                    e.append(f"{ws}: uses {x.args[0]}")
            for ck in s.get("checks") or []:
                if ck not in m.checks:
                    e.append(f"{ws}: check {ck} is not defined")
    for i, c in m.checks.items():
        w = f"{m.files[i]}:check {i}"
        for k in ("title", "kind", "tests", "tolerance", "on_fail", "code"):
            if not c.get(k):
                e.append(f"{w}: no {k}")
        if c.get("kind") and c["kind"] not in KINDS:
            e.append(f"{w}: kind {c['kind']} is not one of {KINDS}")
        if c.get("code"):
            _ref(code, e, w, c["code"])
    used = {ck for o in m.outputs.values() for s in o.get("steps") or [] for ck in s.get("checks") or []}
    for i in m.checks:
        if i not in used:
            e.append(f"check {i} is not attached to any step (a check no output shows is hidden)")
    # cycles
    seen, stack = set(), []

    def visit(n):
        if n in stack:
            e.append("inputs form a cycle: " + " -> ".join(stack[stack.index(n):] + [n]))
            return
        if n in seen or n not in m.outputs:
            return
        seen.add(n)
        stack.append(n)
        for d in m.outputs[n].get("inputs") or []:
            visit(d)
        stack.pop()

    for o in m.outputs:
        visit(o)
    for p in m.plumbing:
        if not p.get("why"):
            e.append(f"coverage.yaml: plumbing {p.get('ref')} has no reason")
    listed = {s.get("file") for s in m.scripts}
    for p in sorted((root / "scripts").glob("*.py")):
        if p.name not in listed:
            e.append(f"coverage.yaml: scripts/{p.name} is not listed under scripts")
    for s in m.scripts:
        if not (root / "scripts" / s.get("file", "")).exists():
            e.append(f"coverage.yaml: script {s.get('file')} does not exist")
        for o in s.get("makes") or []:
            if o not in m.outputs:
                e.append(f"coverage.yaml: script {s.get('file')} makes {o}, which is not an output")
    # the page speaks of the product only
    for i, o in {**m.outputs, **m.checks}.items():
        if BANNED.search(yaml.safe_dump(o)):
            e.append(f"{i}: the text mentions audits, decisions, briefs or write-ups; the page is the product only")


def accounted(m: Model, code: Code) -> tuple[dict, dict, list[str]]:
    """Public symbols placed on the page: {ref: [(output id, step n) or ('check', id)]}, the plumbing, and the errors about the rest."""
    api = code.public_api()
    where: dict[str, list] = {}

    def add(ref, at):
        try:
            sym = code.resolve(ref)
        except KeyError:
            return
        top = f"{sym.module}.{sym.name.split('.')[0]}"
        where.setdefault(top, []).append(at)

    for i, o in m.outputs.items():
        for n, s in enumerate(o.get("steps") or [], 1):
            for c in s.get("code") or []:
                add(c.get("fn", ""), (i, n))
            for u in s.get("uses") or []:
                add(u, (i, n))
    for i, c in m.checks.items():
        if c.get("code"):
            add(c["code"].get("fn", ""), ("check", i))
    plumb, errs = {}, []
    for p in m.plumbing:
        ref = p.get("ref", "")
        hits = [k for k in api if k == ref or k.startswith(ref + ".") or (ref.endswith("*") and k.startswith(ref[:-1]))]
        if not hits:
            errs.append(f"coverage.yaml: plumbing {ref} matches no public code")
        for k in hits:
            if k in where:
                errs.append(f"coverage.yaml: {k} is on the page (steps) and also listed as plumbing; remove it from plumbing")
            plumb[k] = p["why"]
    for k, s in api.items():
        if k not in where and k not in plumb:
            errs.append(f"not on the page: {k} ({s.path.relative_to(code.root)}:{s.first}); put it in a step (code or uses) or in coverage.yaml plumbing")
    return where, plumb, errs
