"""Build the Pitwall site from template.html + data/site.json.

    python site/build.py

Writes docs/index.html (a full HTML document for GitHub Pages) and site/preview.html (the same page without
the document wrapper, for hosts that add their own).
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
data = json.loads((HERE / "data" / "site.json").read_text(encoding="utf-8"))
data.setdefault("upcoming", [{"name": "Abu Dhabi 2026", "note": "race 6 Dec · added after the race"}]
                if not any(r["circuit"].startswith("Yas") for r in data["races"]) else [])
payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")
body = (HERE / "template.html").read_text(encoding="utf-8").replace("/*__DATA__*/", payload)
(HERE / "preview.html").write_text(body, encoding="utf-8")
doc = ("<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n"
       "<meta name=\"viewport\" content=\"width=device-width, initial-scale=1, viewport-fit=cover\">\n"
       "<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}"
       "[hidden]{display:none!important}img{max-width:100%}</style>\n")
head, rest = body.split("<header", 1)
doc += head + "</head>\n<body>\n<header" + rest + "\n</body>\n</html>\n"
(ROOT / "docs").mkdir(exist_ok=True)
(ROOT / "docs" / "index.html").write_text(doc, encoding="utf-8")
(ROOT / "docs" / ".nojekyll").write_text("", encoding="utf-8")
print("built docs/index.html", len(doc), "bytes; site/preview.html", len(body), "bytes")
