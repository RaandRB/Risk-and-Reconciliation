"""Build docs/map.html from docs/map/*.yaml, the code in src/randr and the stored data. Writes nothing while any check fails.

  uv run python scripts/build_map.py           build the page
  uv run python scripts/build_map.py --check   same checks, writes nothing
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

from mapgen import build  # noqa: E402


def main(argv: list[str]) -> int:
    check = "--check" in argv
    errors, _, stats = build(ROOT, write=not check)
    if errors:
        print(f"{len(errors)} problem(s); docs/map.html was not written:")
        for e in errors:
            print("  -", e)
        return 1
    print(f"{'checked' if check else 'docs/map.html written'}: {stats['bytes'] / 1000:.0f} KB, {stats['outputs']} outputs, "
          f"{stats['steps']} steps, {stats['checks']} checks, {stats['formulas']} formulas, {stats['code']} public symbols placed, {stats['plumbing']} plumbing")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
