"""Build the market data monitor: reports/market_data.html (static, self-contained apart from the web font)."""
from pathlib import Path

from randr.dashboard.market_data.build import build

ROOT = Path(__file__).resolve().parents[1]

if __name__ == "__main__":
    info = build(ROOT / "data" / "raw", ROOT / "reports" / "market_data.html")
    print(f"wrote reports/market_data.html: {info['bytes'] / 1e6:.1f} MB, {info['charts']} charts, {info['issues']} issues")
