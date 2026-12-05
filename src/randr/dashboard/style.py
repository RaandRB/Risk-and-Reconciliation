"""The shared style of the report pages (decision A8): one stylesheet set and one page shell, so a page does not copy CSS.

The curves page and the risk page call `shell`; the how-it-works explainer reads `css("writeup")`. The dashboard look of
docs/style.md ("quiet map": tokens, header, verdict, stats row, sigma grid, flags, panels, tabs, dialog) is `css("randr")`;
the market data monitor inlines it plus its own market_data/style.css.
"""
from __future__ import annotations

from pathlib import Path

CSS = Path(__file__).parent / "css"
KATEX = "https://cdn.jsdelivr.net/npm/katex@0.16.11/dist"


def css(*names: str) -> str:
    """The named stylesheets of src/randr/dashboard/css, joined: 'randr' is the dashboard look (docs/style.md), 'writeup' the
    write-up base, 'curves' the explainer additions, 'risk' the risk page's."""
    return "".join((CSS / f"{n}.css").read_text(encoding="utf-8") for n in names)


THEME_JS = """(() => {
  const meta = document.querySelector('meta[name="color-scheme"]');
  document.getElementById("theme").addEventListener("click", () => {
    const next = meta.content === "dark" ? null : "dark";   // only dark is stored
    try { next ? localStorage.setItem("color-scheme", next) : localStorage.removeItem("color-scheme"); } catch (e) {}
    meta.content = next || "light";
  });
  addEventListener("storage", e => { if (e.key === "color-scheme") meta.content = e.newValue || "light"; });
})();"""


def dashboard(page: str, asof: str, verdict: str, stats: str, sections: str, footer: str, extra: str = "", script: str = "", styles: tuple[str, ...] = ()) -> str:
    """A dashboard page in the quiet-map look (docs/style.md): header with the theme toggle, one-sentence verdict, stats row, the sections, footer.
    `extra` goes after the main block (a dialog); `script` is the page's own JS, run after the theme toggle is wired."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RandR · {page}</title>
<!-- Theme mechanism: light by default, dark only from the toggle, no OS following, no flash. -->
<meta name="color-scheme" content="light">
<script>try{{var s=localStorage.getItem("color-scheme");if(s)document.querySelector('meta[name="color-scheme"]').content=s}}catch(e){{}}</script>
<style>{css("randr", *styles)}</style>
</head>
<body>
<header class="top"><div class="wrap">
  <div class="brand">RandR<span>/</span>{page}</div>
  <div class="asof">{asof}</div>
  <div class="sp"></div>
  <button type="button" class="theme-btn" id="theme"><span class="to-dark">Dark theme</span><span class="to-light">Light theme</span></button>
</div></header>
<main class="wrap">
  <section class="verdict" aria-label="Verdict">
    <h1>{verdict}</h1>
    <div class="stats">{stats}</div>
  </section>
{sections}
  <footer>{footer}</footer>
</main>
{extra}
<script>{THEME_JS}
{script}</script>
</body>
</html>"""


def shell(title: str, lede: str, nav: str, sections: str, footer: str, styles: tuple[str, ...] = ("writeup", "curves")) -> str:
    """A report page: head with fonts, KaTeX and the styles, a header with title, lede and nav, the sections, a footer."""
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="color-scheme" content="light">
<script>try{{var s=localStorage.getItem("color-scheme");if(s)document.querySelector('meta[name="color-scheme"]').content=s}}catch(e){{}}</script>
<title>{title}</title>
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Schibsted+Grotesk:wght@400;500;600;700&amp;display=swap">
<link rel="stylesheet" href="{KATEX}/katex.min.css" crossorigin="anonymous">
<script defer src="{KATEX}/katex.min.js" crossorigin="anonymous"></script>
<script defer src="{KATEX}/contrib/auto-render.min.js" crossorigin="anonymous"
  onload="renderMathInElement(document.body, {{delimiters: [{{left: '\\\\[', right: '\\\\]', display: true}}, {{left: '\\\\(', right: '\\\\)', display: false}}], throwOnError: false}})"></script>
<style>{css(*styles)}</style>
</head>
<body>
<main>
<header class="top">
  <button type="button" class="theme-btn" id="theme"><span class="to-dark">Dark theme</span><span class="to-light">Light theme</span></button>
  <h1>{title}</h1>
  <p class="lede">{lede}</p>
  <nav aria-label="On this page">{nav}</nav>
</header>
{sections}
<footer>{footer}</footer>
</main>
<script>{THEME_JS}</script>
</body>
</html>"""
