"""Prose markup: $maths$, `code`, **bold**, [[o:id]], [[c:id]] and {{randr.module.CONSTANT}} become html (maths as tokens for Tex)."""
from __future__ import annotations

import html
import re

from .code import Code
from .tex import Tex

CONST = re.compile(r"\{\{\s*([\w.]+)\s*\}\}")
MATH = re.compile(r"(?<![\\$])\$([^$\n]+?)\$")


def fmt(v) -> str:
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


class Prose:
    def __init__(self, code: Code, tex: Tex, outputs: dict, checks: dict, errors: list[str]):
        self.code, self.tex, self.outputs, self.checks, self.errors = code, tex, outputs, checks, errors
        self.where = ""

    def consts(self, s: str) -> str:
        def sub(m):
            try:
                return fmt(self.code.const(m.group(1)))
            except (KeyError, ValueError) as e:
                self.errors.append(f"{self.where}: {{{{{m.group(1)}}}}} is not a constant in the code ({e.args[0] if e.args else e})")
                return "?"
        return CONST.sub(sub, s)

    def inline(self, s: str) -> str:
        s = self.consts(str(s))
        parts, pos = [], 0
        for m in MATH.finditer(s):
            parts.append(self._text(s[pos:m.start()]))
            parts.append(self.tex.add(m.group(1), False))
            pos = m.end()
        parts.append(self._text(s[pos:]))
        return "".join(parts)

    def _text(self, s: str) -> str:
        s = html.escape(s, quote=False)
        s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
        s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)

        def link(m):
            kind, i = m.group(1), m.group(2)
            if kind == "o" and i in self.outputs:
                return f'<a href="#/o/{i}">{html.escape(self.outputs[i]["title"])}</a>'
            if kind == "c" and i in self.checks:
                return f'<a href="#/checks/{i}">{html.escape(self.checks[i]["title"])}</a>'
            self.errors.append(f"{self.where}: link [[{kind}:{i}]] points at nothing")
            return "?"
        return re.sub(r"\[\[([oc]):([\w-]+)\]\]", link, s)

    def paras(self, s: str) -> str:
        return "".join(f"<p>{self.inline(p.strip())}</p>" for p in str(s).strip().split("\n\n") if p.strip())

    def display(self, m) -> str:
        items = m if isinstance(m, list) else re.split(r"\n\s*\n", str(m).strip())
        return "".join(f'<div class="eq">{self.tex.add(self.consts(x), True)}</div>' for x in items if str(x).strip())
