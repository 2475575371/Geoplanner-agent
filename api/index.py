from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT / "src"), str(ROOT / "web")):
    if path not in sys.path:
        sys.path.insert(0, path)

import server as web_server  # noqa: E402


class handler(web_server.Handler):
    """Vercel Python Serverless Function entrypoint."""
