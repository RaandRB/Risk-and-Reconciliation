"""KaTeX at build time: every formula on the page is collected, rendered once by node, and put back."""
from __future__ import annotations

import base64
import json
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
TOKEN = re.compile(r"@@M(\d+)@@")


class Tex:
    def __init__(self):
        self.items: list[tuple[str, bool]] = []

    def add(self, src: str, display: bool) -> str:
        self.items.append((src.strip(), display))
        return f"@@M{len(self.items) - 1}@@"

    def render(self, page: str) -> tuple[str, list[str]]:
        """The page with every formula replaced by its KaTeX html; the list of formulas KaTeX refused."""
        if not self.items:
            return page, []
        js = (HERE / "tex_node.js").as_posix()
        r = subprocess.run(["node", js], input=json.dumps(self.items), capture_output=True, text=True, cwd=HERE)
        if r.returncode:
            raise RuntimeError("KaTeX (node) failed: " + r.stderr[-500:])
        res = json.loads(r.stdout)
        errs = [f"formula {self.items[i][0][:60]!r}: {x['error']}" for i, x in enumerate(res) if "error" in x]
        return TOKEN.sub(lambda m: res[int(m.group(1))].get("html", ""), page), errs


def _check(tex: Tex) -> list[str]:
    _, errs = tex.render("@@M0@@")
    return errs


Tex.check = staticmethod(_check)


def katex_css() -> str:
    """katex.min.css with its fonts inlined, so the page opens without a network."""
    css = (HERE / "katex" / "katex.min.css").read_text(encoding="utf-8")

    def font(m):
        f = HERE / "katex" / "fonts" / (m.group(1) + ".woff2")
        return 'src:url(data:font/woff2;base64,' + base64.b64encode(f.read_bytes()).decode() + ') format("woff2")'

    return re.sub(r'src:url\(fonts/([^)]+)\.woff2\) format\("woff2"\)[^}]*', font, css)
