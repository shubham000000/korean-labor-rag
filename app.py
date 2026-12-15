"""Vercel entrypoint. The code lives in src/, so put it on the import path first."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from labor_rag.api import app

__all__ = ["app"]
