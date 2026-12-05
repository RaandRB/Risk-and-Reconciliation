"""The system map (tools/mapgen): the real page builds clean and shows the product only; the build fails, and writes nothing, when the page
would drift from the code (unknown function, bad excerpt anchor, unmapped public function, a number the code does not hold)."""
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import mapgen  # noqa: E402

MOD = '''"""A tiny module."""
LIMIT = 0.25


def double(x):
    """Twice x."""
    y = x * 2
    return y


def triple(x):
    """Three times x."""
    return x * 3
'''

STEP = {
    "title": "Doubling", "in": "A number $x$.", "out": "$2x$.", "text": "It doubles.", "math": "y = 2x",
    "code": [{"fn": "randr.mod.double"}], "uses": ["randr.mod.triple"],
}


def mini(tmp_path, step=None, extra=None, plumbing=None):
    """A one-module repository with one output whose single step maps both public functions."""
    r = tmp_path / "repo"
    (r / "src/randr").mkdir(parents=True)
    (r / "src/randr/__init__.py").write_text("", encoding="utf-8")
    (r / "src/randr/mod.py").write_text(MOD, encoding="utf-8")
    (r / "tests").mkdir()
    (r / "tests/test_imports.py").write_text("LAYERS = {'mod': 1}\n", encoding="utf-8")
    (r / "scripts").mkdir()
    (r / "docs/map").mkdir(parents=True)
    y = {"outputs": [{"id": "dbl", "title": "Doubled", "gist": "A number times two.", "inputs": [], "steps": [step or STEP]}]}
    y.update(extra or {})
    (r / "docs/map/c.yaml").write_text(yaml.safe_dump(y, sort_keys=False), encoding="utf-8")
    (r / "docs/map/layers.yaml").write_text(yaml.safe_dump({"layers": [{"id": "l", "title": "L", "blurb": "b", "outputs": ["dbl"]}]}), encoding="utf-8")
    (r / "docs/map/coverage.yaml").write_text(yaml.safe_dump({"plumbing": plumbing or [], "scripts": []}), encoding="utf-8")
    return r


def errors(r):
    """What the build checks before it renders anything (the same calls as mapgen.build)."""
    code = mapgen.Code(r)
    m = mapgen.load(r, code)
    _, _, cov = mapgen.accounted(m, code)
    return list(m.errors) + cov + mapgen.lint_text(m, code)


def test_build_renders_nothing_while_a_check_fails(tmp_path):
    s = dict(STEP, code=[{"fn": "randr.mod.nothing"}])
    out = tmp_path / "m.html"
    errs, html, _ = mapgen.build(mini(tmp_path, s), write=True, out=out)
    assert errs and html == "" and not out.exists()


def test_mini_repo_is_clean(tmp_path):
    assert errors(mini(tmp_path)) == []


def test_unknown_function_fails(tmp_path):
    s = dict(STEP, code=[{"fn": "randr.mod.nothing"}])
    assert any("randr.mod.nothing" in e for e in errors(mini(tmp_path, s)))


def test_bad_anchor_fails(tmp_path):
    s = dict(STEP, code=[{"fn": "randr.mod.double", "from": "this line is not there"}])
    assert any("this line is not there" in e for e in errors(mini(tmp_path, s)))


def test_expect_text_must_be_in_the_code(tmp_path):
    s = dict(STEP, code=[{"fn": "randr.mod.double", "expect": ["x * 7"]}])
    assert any("x * 7" in e for e in errors(mini(tmp_path, s)))


def test_unmapped_public_function_fails(tmp_path):
    s = dict(STEP, uses=[])
    assert any("randr.mod.triple" in e and "not on the page" in e for e in errors(mini(tmp_path, s)))


def test_plumbing_that_is_also_mapped_fails(tmp_path):
    r = mini(tmp_path, plumbing=[{"ref": "randr.mod.triple", "why": "x"}])
    assert any("triple" in e for e in errors(r))


def test_constant_in_prose_is_read_from_the_code(tmp_path):
    s = dict(STEP, text="The limit is {{randr.mod.LIMIT}}.")
    assert errors(mini(tmp_path, s)) == []
    s = dict(STEP, text="The limit is {{randr.mod.NOPE}}.")
    assert any("NOPE" in e for e in errors(mini(tmp_path / "b", s)))


def test_banned_words_fail(tmp_path):
    s = dict(STEP, text="This came out of an audit.")
    assert any("audit" in e for e in errors(mini(tmp_path, s)))


def test_unattached_and_unknown_checks_fail(tmp_path):
    ck = {"id": "k1", "title": "Doubling is exact", "kind": "gate", "tests": "x", "tolerance": "0", "on_fail": "raise",
          "code": {"fn": "randr.mod.double"}}
    assert any("k1" in e for e in errors(mini(tmp_path, extra={"checks": [ck]})))          # defined but guards no step
    s = dict(STEP, checks=["ghost"])
    assert any("ghost" in e for e in errors(mini(tmp_path / "b", s)))


def test_input_cycle_fails(tmp_path):
    r = mini(tmp_path)
    p = r / "docs/map/c.yaml"
    y = yaml.safe_load(p.read_text(encoding="utf-8"))
    y["outputs"][0]["inputs"] = ["dbl"]
    p.write_text(yaml.safe_dump(y), encoding="utf-8")
    assert any("cycle" in e.lower() for e in errors(r))


def test_script_not_listed_fails(tmp_path):
    r = mini(tmp_path)
    (r / "scripts/run.py").write_text('"""x"""\n', encoding="utf-8")
    assert any("run.py" in e for e in errors(r))


def test_excerpt_over_forty_lines_fails(tmp_path):
    r = mini(tmp_path)
    body = "def big(x):\n" + "".join(f"    x = x + {i}\n" for i in range(45)) + "    return x\n"
    (r / "src/randr/mod.py").write_text(MOD + "\n\n" + body, encoding="utf-8")
    s = dict(STEP, code=[{"fn": "randr.mod.big"}, {"fn": "randr.mod.double"}], uses=["randr.mod.triple"])
    assert any("big" in e for e in errors(r_with(r, s)))


def r_with(r, step):
    p = r / "docs/map/c.yaml"
    y = yaml.safe_load(p.read_text(encoding="utf-8"))
    y["outputs"][0]["steps"] = [step]
    p.write_text(yaml.safe_dump(y), encoding="utf-8")
    return r


@pytest.fixture(scope="module")
def page(tmp_path_factory):
    out = tmp_path_factory.mktemp("map") / "map.html"
    errs, html, stats = mapgen.build(ROOT, write=True, out=out)
    return errs, html, out, stats


@pytest.mark.slow
def test_real_page_builds_with_no_drift(page):
    errs, html, out, stats = page
    assert errs == [] and out.exists() and stats["outputs"] >= 30


@pytest.mark.slow
def test_real_page_shows_outputs_checks_and_code(page):
    _, html, _, stats = page
    assert 'id="v-home"' in html and 'id="v-checks"' in html and 'id="v-code"' in html and 'id="v-walk"' in html
    assert html.count('class="step"') >= stats["steps"] and html.count('class="check"') == stats["checks"]
    assert "@@M" not in html                          # every formula was rendered
    assert "https://" not in html and "http://" not in html.replace("http://www.w3.org", "")   # opens offline


@pytest.mark.slow
def test_real_page_is_only_the_product(page):
    _, html, _, _ = page
    body = html.split("</style>", 1)[1].lower()
    for word in ("audit", "decisions.yaml", "workbench", "write-up"):
        assert word not in body, word
