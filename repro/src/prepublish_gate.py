"""Backward-compatible entry point for the repository publication gate."""

from __future__ import annotations

try:
    from .publication_gate import main
except ImportError:  # pragma: no cover - direct script compatibility
    from publication_gate import main


if __name__ == "__main__":
    main()
