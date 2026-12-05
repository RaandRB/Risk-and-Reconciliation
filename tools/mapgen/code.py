"""Reading src/randr: resolve a reference to a symbol, cut the code to show, read constants, list the public API."""
from __future__ import annotations

import ast
import html
import re
import textwrap
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

MAX_LINES = 40                      # a code block on the page; longer must be narrowed with from/to


@dataclass
class Sym:
    ref: str
    module: str
    name: str
    path: Path
    first: int                      # 1-based line range of the symbol, decorators included
    last: int
    kind: str                       # function | class | constant
    doc: str
    lines: list[str]                # the symbol's own lines


class Code:
    def __init__(self, root: Path):
        self.root = root
        self.src = root / "src"

    # ---- modules
    def module_path(self, mod: str) -> Path | None:
        p = self.src.joinpath(*mod.split("."))
        if p.with_suffix(".py").exists():
            return p.with_suffix(".py")
        if (p / "__init__.py").exists():
            return p / "__init__.py"
        return None

    @lru_cache(maxsize=None)
    def parsed(self, path: Path):
        text = path.read_text(encoding="utf-8")
        return text.splitlines(), ast.parse(text)

    def split_ref(self, ref: str) -> tuple[str, list[str]]:
        parts = ref.split(".")
        for i in range(len(parts), 0, -1):
            mod = ".".join(parts[:i])
            if self.module_path(mod) and not (i < len(parts) and False):
                # prefer the longest module prefix that is a file
                return mod, parts[i:]
        raise KeyError(f"no module for {ref}")

    def resolve(self, ref: str) -> Sym:
        mod, rest = self.split_ref(ref)
        path = self.module_path(mod)
        if not rest:
            raise KeyError(f"{ref} names a module, give a function, class or constant")
        lines, tree = self.parsed(path)
        body = tree.body
        node = None
        for i, nm in enumerate(rest):
            node = None
            for n in body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.name == nm:
                    node = n
                elif isinstance(n, (ast.Assign, ast.AnnAssign)):
                    tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                    if any(nm in _names(t) for t in tg):
                        node = n
                if node is not None:
                    break
            if node is None:
                raise KeyError(f"{ref}: {nm} not found in {path.relative_to(self.root)}")
            body = getattr(node, "body", [])
        first = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        kind = "class" if isinstance(node, ast.ClassDef) else "function" if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) else "constant"
        doc = (ast.get_docstring(node) or "") if kind != "constant" else ""
        return Sym(ref, mod, ".".join(rest), path, first, node.end_lineno, kind, doc, lines[first - 1: node.end_lineno])

    # ---- what to show
    def snippet(self, sym: Sym, frm: str | None = None, to: str | None = None) -> tuple[list[tuple[int, str]], bool]:
        """[(line number, text)] to show, dedented, docstring dropped; and whether it was cut."""
        rows = list(enumerate(sym.lines, sym.first))
        if frm is None and sym.kind != "constant":                  # drop the docstring: the prose says what it does
            rows = _drop_doc(rows, sym)
        cut = False
        if frm:
            hit = [i for i, (_, t) in enumerate(rows) if frm in t]
            if not hit:
                raise KeyError(f"{sym.ref}: 'from' text {frm!r} not in the code")
            rows, cut = rows[hit[0]:], True
        if to:
            hit = [i for i, (_, t) in enumerate(rows) if to in t]
            if not hit:
                raise KeyError(f"{sym.ref}: 'to' text {to!r} not found after the 'from' text")
            rows, cut = rows[: hit[0] + 1], True
        ind = min((len(t) - len(t.lstrip()) for _, t in rows if t.strip()), default=0)
        rows = [(n, t[ind:]) for n, t in rows]
        while rows and not rows[-1][1].strip():
            rows.pop()
        return rows, cut

    # ---- constants
    def const(self, ref: str):
        """The literal value of a module constant (a tuple assignment is read by position)."""
        mod, rest = self.split_ref(ref)
        lines, tree = self.parsed(self.module_path(mod))
        for n in tree.body:
            if isinstance(n, (ast.Assign, ast.AnnAssign)):
                tg = n.targets if isinstance(n, ast.Assign) else [n.target]
                for t in tg:
                    if rest and rest[0] in _names(t):
                        names = _names(t)
                        val = ast.literal_eval(n.value)
                        return val[names.index(rest[0])] if isinstance(t, ast.Tuple) else val
        raise KeyError(f"constant {ref} not found")

    # ---- the public API
    def public_api(self) -> dict[str, Sym]:
        out = {}
        for p in sorted((self.src / "randr").rglob("*.py")):
            mod = ".".join(p.relative_to(self.src).with_suffix("").parts)
            mod = mod.removesuffix(".__init__")
            _, tree = self.parsed(p)
            for n in tree.body:
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and not n.name.startswith("_"):
                    out[f"{mod}.{n.name}"] = self.resolve(f"{mod}.{n.name}")
        return out

    def modules(self) -> list[str]:
        return sorted(".".join(p.relative_to(self.src).with_suffix("").parts).removesuffix(".__init__") for p in (self.src / "randr").rglob("*.py"))


def _names(t) -> list[str]:
    if isinstance(t, ast.Name):
        return [t.id]
    if isinstance(t, ast.Tuple):
        return [n for e in t.elts for n in _names(e)]
    return []


def _drop_doc(rows, sym):
    lines, tree = None, None
    src = "\n".join(t for _, t in rows)
    try:
        node = ast.parse(textwrap.dedent(src)).body[0]
    except SyntaxError:
        return rows
    if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) or not node.body:
        return rows
    b = node.body[0]
    if isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant) and isinstance(b.value.value, str):
        a, z = b.lineno - 1, b.end_lineno
        return rows[:a] + rows[z:]
    return rows


# ---- highlighting (regex, one line at a time: enough for a short excerpt)
KW = set("def class return if elif else for while in not and or is import from as with try except raise lambda yield None True False pass break continue assert del global".split())
TOKEN = re.compile(r'(?P<c>#.*$)|(?P<s>[rbf]?("[^"\\]*(?:\\.[^"\\]*)*"|\'[^\'\\]*(?:\\.[^\'\\]*)*\'))|(?P<n>\b\d[\d_]*\.?\d*(?:[eE][+-]?\d+)?\b)|(?P<w>[A-Za-z_]\w*)')


def highlight(line: str) -> str:
    out, pos = [], 0
    for m in TOKEN.finditer(line):
        out.append(html.escape(line[pos:m.start()]))
        t = m.group(0)
        if m.group("c"):
            out.append(f'<i class="c">{html.escape(t)}</i>')
        elif m.group("s"):
            out.append(f'<i class="s">{html.escape(t)}</i>')
        elif m.group("n"):
            out.append(f'<i class="n">{html.escape(t)}</i>')
        elif t in KW:
            out.append(f'<i class="k">{t}</i>')
        else:
            out.append(html.escape(t))
        pos = m.end()
    out.append(html.escape(line[pos:]))
    return "".join(out)
