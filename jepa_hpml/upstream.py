"""Access to the pinned upstream LLM-JEPA checkout in ``upstream/``."""

import importlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
UPSTREAM_DIR = REPO_ROOT / "upstream"
DATASETS_DIR = UPSTREAM_DIR / "datasets"


def import_upstream(module_name):
    """Import a top-level upstream script (e.g. ``finetune``) as a module."""
    path = str(UPSTREAM_DIR)
    if path not in sys.path:
        sys.path.insert(0, path)
    return importlib.import_module(module_name)
