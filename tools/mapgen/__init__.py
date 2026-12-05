"""The system map generator: docs/map/*.yaml (hand-written) + src/randr (code) + data/ (figures) -> docs/map.html. See model.py for the content schema."""
from __future__ import annotations

import re
from pathlib import Path

from .code import Code
from .model import accounted, load  # noqa: F401 (the tests call these)
from .tex import Tex
from .text import Prose


def _strings(x):
    if isinstance(x, str):
        yield x
    elif isinstance(x, dict):
        for k, v in x.items():
            yield from ((("MATH:" + s) if k == "math" else s) for s in _strings(v))
    elif isinstance(x, list):
        for v in x:
            yield from _strings(v)


def lint_text(m, code: Code) -> list[str]:
    """Every formula and every {{constant}} in the content, before anything is rendered."""
    errs: list[str] = []
    tex = Tex()
    P = Prose(code, tex, m.outputs, m.checks, errs)
    for i, item in {**m.outputs, **m.checks}.items():
        P.where = f"{m.files[i]}:{i}"
        for s in _strings(item):
            if s.startswith("MATH:"):
                P.display(s[5:])
            else:
                P.inline(s)
    return errs + (Tex.check(tex) if tex.items else [])


def build(root: Path, write: bool = True, out: Path | None = None):
    """Returns (errors, html, stats). Writes docs/map.html only when there are no errors."""
    code = Code(root)
    m = load(root, code)
    where, plumb, cov_errs = accounted(m, code)
    errors = list(m.errors) + cov_errs
    errors += lint_text(m, code)
    if errors:
        return errors, "", dict(bytes=0, outputs=len(m.outputs), steps=0, checks=len(m.checks), formulas=0, code=len(where), plumbing=len(plumb))
    from .render import render           # rendering assumes the content is sound
    html, stats, rerrs = render(root, code, m, where, plumb)
    errors += rerrs
    if not errors and write:
        out = out or root / "docs" / "map.html"
        out.write_text(html, encoding="utf-8")
    stats["bytes"] = len(html.encode())
    return errors, html, stats
