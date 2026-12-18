"""Build docs/index.html (the GitHub Pages site) from site/template.html.

The notebooks write docs/assets/iran_customers.json and
docs/assets/orange_uplift.json. This script places both inside the page so
it works without a server, including when opened as a local file.

Usage: python scripts/build_site.py [github-user]
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
user = sys.argv[1] if len(sys.argv) > 1 else "YOUR-GITHUB-USER"

html = (ROOT / "site" / "template.html").read_text(encoding="utf-8")
iran = json.loads((ROOT / "docs" / "assets" / "iran_customers.json").read_text())
orange = json.loads((ROOT / "docs" / "assets" / "orange_uplift.json").read_text())

html = (html.replace("__IRAN_JSON__", json.dumps(iran, separators=(",", ":")))
            .replace("__ORANGE_JSON__", json.dumps(orange, separators=(",", ":")))
            .replace("__GH_USER__", user))
(ROOT / "docs" / "index.html").write_text(html, encoding="utf-8")
print("wrote docs/index.html")
