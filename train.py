#!/usr/bin/env python3
"""Top-level end-to-end training entry point for MotionRL."""
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

from scripts.train_from_scratch import main


if __name__ == "__main__":
    main()
