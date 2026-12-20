"""Build the defence dashboard: python dashboard/build_dashboard.py  ->  dashboard/index.html"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from dashboard.page import render_page  # noqa: E402
from dashboard.screens import build_screens  # noqa: E402
from dashboard.sources import load_all  # noqa: E402


def main(repo: Path | None = None, out: Path | None = None) -> Path:
    repo = Path(repo) if repo else REPO
    out = Path(out) if out else repo / "dashboard" / "index.html"
    data = load_all(repo)
    html = render_page(
        build_screens(data),
        generated_from=f"classification run {data.clf.run} · regression run {data.reg.run}",
    )
    out.write_text(html, encoding="utf-8", newline="\n")
    return out


if __name__ == "__main__":
    print(main())
