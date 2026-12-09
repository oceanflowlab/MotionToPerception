#!/usr/bin/env python3
"""Deterministic, memory-bounded DDPO training worker for multi-stage runs."""
import argparse
import os
from pathlib import Path
import runpy
import sys


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, required=True)
    parser.add_argument("--train-config", type=Path, required=True)
    parser.add_argument("--policy-gpu", required=True)
    parser.add_argument(
        "--policy-mem-limit-gb",
        type=float,
        default=6.0,
        help="Optional per-process GPU memory cap in GiB (<=0 disables cap).",
    )
    args = parser.parse_args()

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.policy_gpu)
    repo = args.repo_root.resolve()
    os.chdir(repo)
    sys.path[:0] = [str(repo), str(repo / "scripts")]

    import torch
    from mld.utils.cuda import ensure_uuid_cuda_device_count

    ensure_uuid_cuda_device_count()
    if args.policy_mem_limit_gb > 0 and torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info(0)
        limit_bytes = int(args.policy_mem_limit_gb * (1024**3))
        if free < limit_bytes:
            raise RuntimeError(
                f"Insufficient free GPU memory for policy worker: "
                f"free={free / 1024**3:.2f} GiB < required={args.policy_mem_limit_gb:.2f} GiB"
            )
        torch.cuda.set_per_process_memory_fraction(min(1.0, limit_bytes / total), 0)

    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    sys.argv = [
        str(repo / "scripts" / "train_ddpo_text.py"),
        "--train_config",
        str(args.train_config.resolve()),
        "--policy_cuda_visible_devices",
        str(args.policy_gpu),
    ]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
