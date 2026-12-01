"""docs/decisions.yaml is the single source of decisions. These checks fail when another document still says what a
decided card replaced, or points at a card that does not exist or is not decided.

On a card:
  supersedes: [phrases]  text a decision made wrong; none may appear in README, SPEC, decisions.md, the page scripts,
                         or in the other cards
  touches: [§B4, ...]    SPEC sections that must name the card

Ids: a card id is its group's prefix plus a number (C2: curves). SPEC sections are cited with a section sign (§B8),
so a bare letter-and-number in the documents is always a card, and must be one that exists.

V2 has one list, README's "## V2", each item with a stable id (V2.1, V2.2, ...). Everywhere else cites an id that
exists; a bare "V2" outside that list (other than "the V2 list") is a second, drifting list.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
YAML = ROOT / "docs" / "decisions.yaml"
_DOC = yaml.safe_load(YAML.read_text())
CARDS, GROUPS = _DOC["decisions"], _DOC["groups"]
BY_ID = {c["id"]: c for c in CARDS}
SPEC = (ROOT / "SPEC.md").read_text()
DOCS = {p.relative_to(ROOT).as_posix(): p.read_text() for p in
        [ROOT / "README.md", ROOT / "SPEC.md", ROOT / "docs" / "decisions.md", *sorted((ROOT / "scripts").glob("build_*.py")), ROOT / "scripts" / "dashboard.py"]}
DOCS["docs/decisions.yaml (cards)"] = "\n".join(l for l in YAML.read_text().splitlines() if not l.strip().startswith("supersedes:"))


def test_ids_unique_and_depends_exist():
    ids = [c["id"] for c in CARDS]
    assert len(ids) == len(set(ids))
    for c in CARDS:
        for d in c.get("depends", []):
            assert d in BY_ID, f"{c['id']} depends on unknown {d}"
        assert c.get("status", "open") in {"draft", "open", "decided"}, f"{c['id']}: unknown status {c.get('status')}"
        assert c.get("question") and c.get("title"), f"{c['id']} needs a title and a question"
        if c.get("status", "open") != "draft":
            assert c.get("options") and c.get("rec") in {o["key"] for o in c["options"]}, f"{c['id']}: options and a rec among them"
        if c.get("status") == "decided":
            assert c.get("choice"), f"{c['id']} is decided but has no choice"


def test_superseded_text_is_gone():
    hits = [f"{name}: '{ph}' (superseded by {c['id']})"
            for c in CARDS if c.get("status") == "decided" for ph in c.get("supersedes", [])
            for name, txt in DOCS.items() if ph in txt]
    assert not hits, "\n" + "\n".join(hits)


def _refs(text):
    """Card ids in 'decided ...' references: 'decided R1', 'decided M1, M2', 'decided A1–A6'."""
    out = set()
    for m in re.finditer(r"decided ((?:[A-Z]\d+(?:[–-][A-Z]\d+)?(?:, )?)+)", text):
        for part in m.group(1).split(", "):
            a, _, b = part.partition("–") if "–" in part else part.partition("-")
            if b and a[0] == b[0]:
                out |= {f"{a[0]}{i}" for i in range(int(a[1:]), int(b[1:]) + 1)}
            elif a:
                out.add(a)
    return out


def test_spec_decided_refs_point_at_decided_cards():
    bad = sorted(r for r in _refs(SPEC) if BY_ID.get(r, {}).get("status") != "decided")
    assert not bad, f"SPEC says decided but the board does not: {bad}"


def _section(sid):
    m = re.search(rf"^## {sid}\..*?(?=^## |\Z)", SPEC, flags=re.M | re.S)
    assert m, f"no SPEC section {sid}"
    return m.group(0)


def test_card_ids_follow_their_group_prefix():
    prefix = {g["id"]: g.get("prefix") for g in GROUPS}
    letters = [p for p in prefix.values()]
    assert all(p and len(p) == 1 and p.isupper() for p in letters), f"every group needs a one-letter prefix: {prefix}"
    assert len(set(letters)) == len(letters), f"two groups share a prefix: {prefix}"
    bad = [f"{c['id']} is in group {c.get('group')}" for c in CARDS
           if c.get("group") not in prefix or not re.fullmatch(rf"{prefix[c['group']]}\d{{1,2}}", c["id"])]
    assert not bad, "card id does not match its group's prefix:\n" + "\n".join(bad)


CARD_TOKEN = re.compile(rf"(?<![§\w.\-/#])[{''.join(g['prefix'] for g in GROUPS)}]\d{{1,2}}\b(?![.\-]\d)")
ID_DOCS = [ROOT / "SPEC.md", ROOT / "README.md", ROOT / "CLAUDE.md", ROOT / "docs" / "decisions.md", YAML,
           *sorted((ROOT / ".claude").rglob("*.md"))]


def test_bare_ids_are_cards_and_sections_carry_the_section_sign():
    unknown = [f"{p.relative_to(ROOT)}:{i}: {m.group(0)} in '{l.strip()[:80]}'" for p in ID_DOCS if p.exists()
               for i, l in enumerate(p.read_text().splitlines(), 1) for m in CARD_TOKEN.finditer(l) if m.group(0) not in BY_ID]
    assert not unknown, "no card has this id (a SPEC section is written §B8):\n" + "\n".join(unknown)
    heads = re.findall(r"^## (\S+?)\. ", SPEC, flags=re.M)
    bad = [h for h in heads if re.fullmatch(r"[A-Z]\d+", h)]
    assert not bad, f"SPEC section headings need the section sign (## §B8.): {bad}"
    bad = [f"{c['id']}: {s}" for c in CARDS for s in c.get("touches", []) if not str(s).startswith("§")]
    assert not bad, f"touches names SPEC sections as §B8: {bad}"


def test_touched_spec_sections_name_the_card():
    bad = [f"{c['id']} -> {s}" for c in CARDS if c.get("status") == "decided" for s in c.get("touches", []) if c["id"] not in _section(s)]
    assert not bad, f"SPEC sections that do not mention the card that changed them: {bad}"


README = (ROOT / "README.md").read_text()
V2_SECTION = re.search(r"^## V2\n.*?(?=^## |\Z)", README, flags=re.M | re.S).group(0)
V2_IDS = re.findall(r"^- \[[ xX]\] (V2\.\d+) ", V2_SECTION, flags=re.M)
BARE_V2 = re.compile(r"(?<!## )\bV2\b(?!\.(?:\d|n\b)|\\\.| list)")


def test_v2_list_has_unique_ids():
    items = re.findall(r"^- \[[ xX]\] .*$", V2_SECTION, flags=re.M)
    assert items and len(V2_IDS) == len(items), "every README V2 item starts with its id, e.g. '- [ ] V2.3 ...'"
    assert len(set(V2_IDS)) == len(V2_IDS), f"duplicate V2 ids: {V2_IDS}"


def test_v2_mentions_cite_the_readme_list():
    docs = dict(DOCS, **{"README.md": README.replace(V2_SECTION, "")})
    bare = [f"{n}:{i}: {l.strip()[:90]}" for n, t in docs.items() for i, l in enumerate(t.splitlines(), 1) if BARE_V2.search(l)]
    unknown = sorted({f"{n}: {r}" for n, t in docs.items() for r in re.findall(r"\bV2\.\d+", t) if r not in V2_IDS})
    assert not bare, "V2 without an id from README's V2 list:\n" + "\n".join(bare)
    assert not unknown, f"V2 ids not in README's V2 list: {unknown}"
