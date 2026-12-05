"""V2 has one list, SPEC.md's "## V2", each item with a stable id (V2.1, V2.2, ...). Everywhere else cites an id that exists;
a bare "V2" outside that list (other than "the V2 list") is a second, drifting list."""
from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SPEC = (ROOT / "SPEC.md").read_text()
V2_SECTION = re.search(r"^## V2\n.*?(?=^## |\Z)", SPEC, flags=re.M | re.S).group(0)
V2_IDS = re.findall(r"^- \[[ xX]\] (V2\.\d+) ", V2_SECTION, flags=re.M)
BARE_V2 = re.compile(r"(?<!## )\bV2\b(?!\.(?:\d|n\b)|\\\.| list)")
DOCS = {p.relative_to(ROOT).as_posix(): p.read_text() for p in
        [ROOT / "README.md", *sorted((ROOT / "scripts").glob("build_*.py"))]}
DOCS["SPEC.md"] = SPEC.replace(V2_SECTION, "")
if (ROOT / "workbench" / "decisions-legacy.md").exists():
    DOCS["workbench/decisions-legacy.md"] = (ROOT / "workbench" / "decisions-legacy.md").read_text()
if (ROOT / "workbench" / "decisions.yaml").exists():
    DOCS["workbench/decisions.yaml (cards)"] = "\n".join(  # the superseded phrases and the board's own settings quote old wording
        l for l in (ROOT / "workbench" / "decisions.yaml").read_text().splitlines() if not l.strip().startswith(("supersedes:", "later:")))


def test_v2_list_has_unique_ids():
    items = re.findall(r"^- \[[ xX]\] .*$", V2_SECTION, flags=re.M)
    assert items and len(V2_IDS) == len(items), "every README V2 item starts with its id, e.g. '- [ ] V2.3 ...'"
    assert len(set(V2_IDS)) == len(V2_IDS), f"duplicate V2 ids: {V2_IDS}"


def test_v2_mentions_cite_the_readme_list():
    bare = [f"{n}:{i}: {l.strip()[:90]}" for n, t in DOCS.items() for i, l in enumerate(t.splitlines(), 1) if BARE_V2.search(l)]
    unknown = sorted({f"{n}: {r}" for n, t in DOCS.items() for r in re.findall(r"\bV2\.\d+", t) if r not in V2_IDS})
    assert not bare, "V2 without an id from README's V2 list:\n" + "\n".join(bare)
    assert not unknown, f"V2 ids not in README's V2 list: {unknown}"
