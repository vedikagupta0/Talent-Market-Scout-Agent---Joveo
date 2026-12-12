"""Write the compiled graph as Mermaid to docs/graph.mmd, straight from the code.

Usage: python scripts/export_graph.py
"""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("PERSIST", "false")

from agent.graph import build_graph  # noqa: E402


def main() -> None:
    out = Path("docs/graph.mmd")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(build_graph().get_graph().draw_mermaid(), encoding="utf-8")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
