"""Application entry point for the Rupiah banknote identifier."""
from __future__ import annotations

import sys

from src.gui import GUIError, create_app


def main() -> int:
    """Launch the Tkinter desktop application."""
    try:
        app = create_app()
        app.root.mainloop()
        return 0
    except GUIError as exc:
        print(f"GUI initialization failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
