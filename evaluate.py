#!/usr/bin/env python3
"""Top-level evaluation entry point on HumanML3D."""
from pathlib import Path
import sys
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
for path in (str(REPO_ROOT), str(SCRIPTS_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

DEFAULT_SEED = 1295
DEFAULT_REPLICATION_TIMES = 1


def apply_default_eval_args(argv: Sequence[str]) -> List[str]:
    args = list(argv)
    if "-h" in args or "--help" in args:
        return args
    if not any(a == "--seed" or a.startswith("--seed=") for a in args):
        args.extend(["--seed", str(DEFAULT_SEED)])
    if not any(
        a == "--replication_times" or a.startswith("--replication_times=")
        for a in args
    ):
        args.extend(["--replication_times", str(DEFAULT_REPLICATION_TIMES)])
    return args


def main() -> None:
    from scripts.evaluate_ddpo_text import main as eval_main

    sys.argv = [sys.argv[0], *apply_default_eval_args(sys.argv[1:])]
    eval_main()


if __name__ == "__main__":
    main()
