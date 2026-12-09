#!/usr/bin/env python3
"""Multi-stage reinforcement-learning fine-tuning from pretrained MLD.

Training stages and checkpoint averaging are configured in configs/recipe_stages.json.
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]

AUX_DEFAULTS = {
    "denoiser_train_mode": False,
    "unroll_mode": "detached",
    "draft_k": 50,
    "draft_lv_draws": 4,
    "dpo_k": 8,
    "dpo_beta": 500.0,
    "dpo_sft_weight": 0.25,
    "dpo_t_draws": 4,
    "dpo_auth_scale": 0.01,
    "dpo_critic_scale": 0.0,
    "dpo_m2m_scale": 0.0,
    "dpo_min_margin": 0.01,
    "dpo_update_anchor_every_round": False,
    "dpo_use_cfg": False,
    "dpo_detach_uncond": True,
    "grpo_eta": 0.5,
    "grpo_clip_range": 0.2,
    "grpo_kl_beta": 0.04,
    "grpo_inner_epochs": 2,
    "grpo_bank_scale": 0.0,
    "grpo_shared_init_noise": False,
    "detach_uncond": False,
    "draft_aux_steps": [],
    "draft_aux_weight": 0.0,
    "ema_decay": 0.0,
    "diff_loss_weight": 0.0,
    "latent_mu_weight": 0.0,
    "latent_var_weight": 0.0,
    "latent_cov_weight": 0.0,
    "latent_nce_weight": 0.0,
    "latent_nce_temp": 0.1,
    "stride_rotate": False,
    "cond_noise_std": 0.0,
    "cond_paraphrase_mix": 0.0,
    "cond_sibling_cache_path": None,
    "draft_worst_k": 1,
    "mirror_pair_batch": False,
    "adam_weight_decay": 0.0,
}

WORKER_PATH_KEYS = {
    "text_cache_path",
    "paraphrase_cache_path",
    "official_repo",
    "panel",
    "mean",
    "std",
    "stage1",
    "critic_lora",
    "critic_head",
    "ai_lora",
    "ai_head",
    "t5_path",
}

OPT_ZERO_WRK_KEYS = (
    "m2m_contrastive_weight",
    "mr_mu_weight",
    "mr_cov_weight",
    "m2m_l2_weight",
    "m2t_l2_weight",
    "m2t_cosine_weight",
    "m2t_kl_weight",
    "m2m_kl_weight",
    "paraphrase_alpha",
    "ret_softcap",
    "focal_gamma",
)


def resolve_executable(spec: str) -> str:
    candidate = Path(spec)
    if candidate.is_file():
        return str(candidate.resolve())
    found = shutil.which(spec)
    if found:
        return str(Path(found).resolve())
    return str(candidate)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_video_worker_launcher(
    work_dir: Path, video_python: str, mem_limit_gb: float
) -> str:
    """Return an executable launcher for CogVideoX prior worker."""
    resolved_py = resolve_executable(video_python)
    if mem_limit_gb <= 0:
        return resolved_py
    wrapper = work_dir / "runtime" / "video_worker_python.py"
    wrapper.parent.mkdir(parents=True, exist_ok=True)
    script = (
        f"#!{resolved_py}\n"
        '"""GPU-agnostic memory-bounded CogVideoX video reward worker wrapper."""\n'
        "from pathlib import Path\n"
        "import runpy\n"
        "import sys\n\n"
        "if len(sys.argv) > 1 and sys.argv[1] == '-u':\n"
        "    del sys.argv[1]\n"
        "if len(sys.argv) < 2 or Path(sys.argv[1]).name != 'cogvideo_prior_worker.py':\n"
        "    raise ValueError('Only cogvideo_prior_worker.py is supported by this wrapper')\n"
        "import torch\n"
        "if torch.cuda.is_available():\n"
        "    free, total = torch.cuda.mem_get_info(0)\n"
        f"    cap_bytes = int({float(mem_limit_gb)} * (1024 ** 3))\n"
        "    limit = min(cap_bytes, free - 2 * (1024 ** 3))\n"
        "    if limit < 8 * (1024 ** 3):\n"
        "        raise RuntimeError(\n"
        "            f'Insufficient free GPU memory for CogVideoX reward: free={free / 1024**3:.2f} GiB'\n"
        "        )\n"
        "    torch.cuda.set_per_process_memory_fraction(min(1.0, limit / total), 0)\n"
        "sys.stdout.reconfigure(line_buffering=True)\n"
        "sys.stderr.reconfigure(line_buffering=True)\n"
        "sys.argv = sys.argv[1:]\n"
        "runpy.run_path(sys.argv[0], run_name='__main__')\n"
    )
    wrapper.write_text(script, encoding="utf-8")
    os.chmod(wrapper, 0o755)
    return str(wrapper)


def extract_ema_checkpoint(raw_ckpt: Path, ema_ckpt: Path) -> None:
    import torch

    raw = torch.load(raw_ckpt, map_location="cpu")
    ema_state = (
        raw.get("motionreward_aux_state") or raw.get("motionreward_aux") or {}
    ).get("ema_denoiser")
    if not isinstance(ema_state, dict):
        raise RuntimeError(f"No ema_denoiser found inside {raw_ckpt}")
    payload = dict(raw)
    payload["denoiser"] = ema_state
    torch.save(payload, ema_ckpt)
    print(f"  [EMA] Extracted {ema_ckpt}", flush=True)


def build_model_soup(
    out_ckpt: Path,
    weighted_paths: Sequence[Tuple[Path, float]],
    keep_metadata_from: Optional[Path] = None,
) -> None:
    import torch

    base_path = keep_metadata_from or weighted_paths[0][0]
    base_obj = torch.load(base_path, map_location="cpu")
    sd_key = next(
        k
        for k in ("denoiser", "denoiser_state_dict", "state_dict", "model")
        if k in base_obj
    )
    loaded = []
    for p, w in weighted_paths:
        obj = torch.load(p, map_location="cpu")
        k = next(
            k
            for k in ("denoiser", "denoiser_state_dict", "state_dict", "model")
            if k in obj
        )
        loaded.append((obj[k], float(w)))
    first_sd = loaded[0][0]
    merged = {}
    for k, t0 in first_sd.items():
        if torch.is_tensor(t0) and torch.is_floating_point(t0):
            acc = sum(sd[k].float() * w for sd, w in loaded)
            merged[k] = acc.to(t0.dtype)
        elif torch.is_tensor(t0):
            merged[k] = t0.clone()
        else:
            merged[k] = t0
    out_obj = dict(base_obj)
    out_obj[sd_key] = merged
    if keep_metadata_from is None:
        for drop in (
            "optimizer",
            "optimizer_state_dict",
            "mr_aux_optimizer_state_dict",
            "mr_aux_optimizer",
        ):
            out_obj.pop(drop, None)
    out_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_obj, out_ckpt)
    print(f"[Soup] Saved {out_ckpt} (sha256={sha256_file(out_ckpt)[:16]}...)", flush=True)


def run_cmd(
    cmd: Sequence[str], log_path: Path, env: Dict[str, str], cwd: Optional[str] = None
) -> float:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with log_path.open("w", encoding="utf-8") as f:
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=cwd)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        tail = "\n".join(log_path.read_text(errors="replace").splitlines()[-40:])
        raise RuntimeError(
            f"Command failed (rc={proc.returncode}, {elapsed:.1f}s): {cmd}\n"
            f"--- LOG TAIL ---\n{tail}"
        )
    return elapsed


def stage_ckpt_path(work_dir: Path, stage_id: str, filename: str) -> Path:
    return work_dir / stage_id / "train" / filename


def resolve_paths(args: argparse.Namespace) -> Dict[str, Path]:
    mr_dir = args.motionreward_dir.resolve()
    mr_ckpt_dir = mr_dir / "checkpoints"
    return {
        "repo_root": REPO_ROOT,
        "recipe": args.recipe.resolve(),
        "cfg_train": args.cfg_train.resolve(),
        "cfg_eval": args.cfg_eval.resolve(),
        "cfg_assets": args.cfg_assets.resolve(),
        "base_checkpoint": args.base_checkpoint.resolve(),
        "cogvideo_model": args.cogvideo_model.resolve(),
        "smpl_rig": args.smpl_rig.resolve(),
        "t5_path": args.t5_path.resolve(),
        "mr_repo": (args.motionreward_repo or (mr_dir / "repo")).resolve(),
        "mr_stage1": (
            args.mr_stage1 or (mr_ckpt_dir / "stage1_retrieval_backbone_r128.pth")
        ).resolve(),
        "mr_critic_lora": (
            args.mr_critic_lora or (mr_ckpt_dir / "stage2_critic_lora_r128.pth")
        ).resolve(),
        "mr_critic_head": (
            args.mr_critic_head or (mr_ckpt_dir / "stage2_critic_head_r128.pth")
        ).resolve(),
        "mr_ai_lora": (
            args.mr_ai_lora or (mr_ckpt_dir / "stage3_ai_detection_lora_r128.pth")
        ).resolve(),
        "mr_ai_head": (
            args.mr_ai_head or (mr_ckpt_dir / "stage3_ai_detection_head_r128.pth")
        ).resolve(),
        "mr_panel": (args.mr_panel or (mr_dir / "train_statistics.pt")).resolve(),
        "mr_mean": (args.mr_mean or (mr_dir / "motionreward_Mean.npy")).resolve(),
        "mr_std": (args.mr_std or (mr_dir / "motionreward_Std.npy")).resolve(),
        "text_cache": (
            args.text_cache or (mr_dir / "frozen_t5_text_cache.pt")
        ).resolve(),
        "paraphrase_cache": (
            args.paraphrase_cache
            or (mr_dir / "frozen_t5_paraphrase_consensus_cache.pt")
        ).resolve(),
    }


def rewrite_stage_configs(
    stage: Dict[str, Any],
    work_dir: Path,
    paths: Dict[str, Path],
    gpu_spec: str,
    video_launcher: str,
    landmark_python: str,
    motionreward_python: str,
) -> Path:
    sid = stage["id"]
    case_dir = work_dir / sid
    train_dir = case_dir / "train"
    case_dir.mkdir(parents=True, exist_ok=True)
    train_dir.mkdir(parents=True, exist_ok=True)

    # 1) Reward config (four-RGB SMPL + CogVideoX-2b + MediaPipe)
    rew = json.loads(json.dumps(stage["reward"]))
    rew["cuda_visible_devices"] = gpu_spec
    rew["python"] = video_launcher
    rew["model_path"] = str(paths["cogvideo_model"])
    rk = dict(rew.get("renderer_kwargs") or {})
    rk["asset_path"] = str(paths["smpl_rig"])
    rew["renderer_kwargs"] = rk
    lk = dict(rew.get("landmark_kwargs") or {})
    lk["python"] = landmark_python
    rew["landmark_kwargs"] = lk

    # 2) Worker config (MotionReward bridge)
    wrk = dict(stage["worker"])
    wrk["official_repo"] = str(paths["mr_repo"])
    wrk["stage1"] = str(paths["mr_stage1"])
    if wrk.get("critic_lora"):
        wrk["critic_lora"] = str(paths["mr_critic_lora"])
    if wrk.get("critic_head"):
        wrk["critic_head"] = str(paths["mr_critic_head"])
    if wrk.get("ai_lora"):
        wrk["ai_lora"] = str(paths["mr_ai_lora"])
    if wrk.get("ai_head"):
        wrk["ai_head"] = str(paths["mr_ai_head"])
    wrk["t5_path"] = str(paths["t5_path"])
    wrk["panel"] = str(paths["mr_panel"])
    wrk["mean"] = str(paths["mr_mean"])
    wrk["std"] = str(paths["mr_std"])
    wrk["text_cache_path"] = str(paths["text_cache"])
    if wrk.get("paraphrase_cache_path"):
        wrk["paraphrase_cache_path"] = str(paths["paraphrase_cache"])

    # 3) Auxiliary config (alternating DRaFT / rot50 loop)
    aux = dict(stage["auxiliary"])
    aux["config"] = str(case_dir / "worker.json")
    aux["python"] = motionreward_python
    aux["worker_script"] = str(paths["repo_root"] / "scripts" / "motionreward_bridge.py")
    if aux.get("cond_sibling_cache_path"):
        aux["cond_sibling_cache_path"] = None

    # 4) Train config (paper DDPO + MotionReward auxiliary)
    tr = dict(stage["train_args"])
    tr["policy_cuda_visible_devices"] = gpu_spec
    tr["cfg"] = str(paths["cfg_train"])
    tr["cfg_assets"] = str(paths["cfg_assets"])
    tr["pretrained"] = str(paths["base_checkpoint"])
    tr["save_dir"] = str(train_dir)
    tr["num_epochs"] = int(stage["num_epochs"])
    tr["motionreward_aux_config"] = str(case_dir / "auxiliary.json")
    tr["reward_kwargs"] = f"@{case_dir / 'reward.json'}"
    tr.pop("resume_stage_config", None)

    parent_stage = stage["parent_stage"]
    parent_ckpt_name = stage["parent_ckpt"]
    if parent_stage is None:
        tr["resume"] = None
    else:
        parent_ckpt = stage_ckpt_path(work_dir, parent_stage, parent_ckpt_name)
        tr["resume"] = str(parent_ckpt)
        parent_train_dir = parent_ckpt.parent
        p_aux_file = parent_train_dir / "resolved_motionreward_aux_config.json"
        p_wrk_file = parent_train_dir / "resolved_motionreward_worker_config.json"
        p_rew_file = parent_train_dir.parent / "reward.json"
        if p_rew_file.is_file():
            rew = json.loads(p_rew_file.read_text(encoding="utf-8"))
            rew["cuda_visible_devices"] = gpu_spec
        if p_aux_file.is_file() and p_wrk_file.is_file():
            old_aux = json.loads(p_aux_file.read_text(encoding="utf-8"))
            old_wrk = json.loads(p_wrk_file.read_text(encoding="utf-8"))
            for k, v in AUX_DEFAULTS.items():
                old_aux.setdefault(k, v)
            for opt_k in OPT_ZERO_WRK_KEYS:
                if opt_k in old_wrk and opt_k not in wrk:
                    wrk[opt_k] = 0.0
            if "long_cap_boost" in old_wrk and "long_cap_boost" not in wrk:
                wrk["long_cap_boost"] = 1.0
            if "antonym_unmask" in old_wrk and "antonym_unmask" not in wrk:
                wrk["antonym_unmask"] = False
            if (
                "legacy_t2m_exact_match" in old_wrk
                and "legacy_t2m_exact_match" not in wrk
            ):
                wrk["legacy_t2m_exact_match"] = False
            aux_diff = {
                k: v
                for k, v in aux.items()
                if k not in ("config", "python", "worker_script", "cond_sibling_cache_path")
                and old_aux.get(k) != v
            }
            wrk_diff = {
                k: v
                for k, v in wrk.items()
                if k not in WORKER_PATH_KEYS and old_wrk.get(k) != v
            }
            orig_rs = stage.get("resume_stage") or {}
            resume_stage_obj: Dict[str, Any] = {
                "parent_checkpoint": str(parent_ckpt.resolve()),
                "auxiliary_changes": aux_diff,
                "worker_changes": wrk_diff,
                "reason": orig_rs.get("reason") or f"Stage {sid}",
            }
            if orig_rs.get("optimizer_changes"):
                resume_stage_obj["optimizer_changes"] = orig_rs["optimizer_changes"]
            if orig_rs.get("paper_changes"):
                resume_stage_obj["paper_changes"] = orig_rs["paper_changes"]
        else:
            resume_stage_obj = dict(stage.get("resume_stage") or {})
            resume_stage_obj["parent_checkpoint"] = str(parent_ckpt)
        rs_path = case_dir / "resume_stage.json"
        rs_path.write_text(json.dumps(resume_stage_obj, indent=2) + "\n", encoding="utf-8")
        tr["resume_stage_config"] = str(rs_path)

    (case_dir / "reward.json").write_text(json.dumps(rew, indent=2) + "\n", encoding="utf-8")
    (case_dir / "worker.json").write_text(json.dumps(wrk, indent=2) + "\n", encoding="utf-8")
    (case_dir / "auxiliary.json").write_text(json.dumps(aux, indent=2) + "\n", encoding="utf-8")
    train_json_path = case_dir / f"train_e{stage['num_epochs']}.json"
    train_json_path.write_text(json.dumps(tr, indent=2) + "\n", encoding="utf-8")
    return train_json_path


def make_env(case_dir: Path, repo_root: Path, gpu_spec: str, seed: int = 20634) -> Dict[str, str]:
    env = os.environ.copy()
    runtime_tmp = case_dir / "runtime_tmp"
    numba_cache = case_dir / "cache" / "numba"
    mpl_cache = case_dir / "cache" / "matplotlib"
    for d in (runtime_tmp, numba_cache, mpl_cache):
        d.mkdir(parents=True, exist_ok=True)
    py_paths = [str(repo_root), str(repo_root / "scripts")]
    if env.get("PYTHONPATH"):
        py_paths.append(env["PYTHONPATH"])
    env.update(
        {
            "PYTHONNOUSERSITE": "1",
            "HF_HUB_OFFLINE": env.get("HF_HUB_OFFLINE", "1"),
            "TRANSFORMERS_OFFLINE": env.get("TRANSFORMERS_OFFLINE", "1"),
            "PYTHONDONTWRITEBYTECODE": "1",
            "PYTHONUNBUFFERED": "1",
            "PYTHONHASHSEED": str(seed),
            "CUBLAS_WORKSPACE_CONFIG": ":4096:8",
            "OMP_NUM_THREADS": "4",
            "MKL_NUM_THREADS": "4",
            "OPENBLAS_NUM_THREADS": "4",
            "TOKENIZERS_PARALLELISM": "false",
            "CUDA_VISIBLE_DEVICES": gpu_spec,
            "PYTHONPATH": ":".join(py_paths),
            "NUMBA_CACHE_DIR": str(numba_cache),
            "MPLCONFIGDIR": str(mpl_cache),
            "TMPDIR": str(runtime_tmp),
            "MLD_REPRO_REPO_ROOT": str(repo_root),
            "MLD_RGB_CROP_FALLBACK": "1",
            "MLD_RGB_CROP_TRIGGER_FRACTION": "0.1",
            "MLD_RGB_CROP_AUDIT_LOG": str(case_dir / "rgb_crop_audit.jsonl"),
        }
    )
    return env


def verify_dependencies(
    paths: Dict[str, Path],
    policy_python: str,
    video_python: str,
    landmark_python: str,
    motionreward_python: str,
) -> None:
    required: List[Path] = [
        paths["recipe"],
        paths["cfg_train"],
        paths["cfg_eval"],
        paths["cfg_assets"],
        paths["base_checkpoint"],
        paths["cogvideo_model"],
        paths["smpl_rig"],
        paths["t5_path"],
        paths["mr_repo"],
        paths["mr_stage1"],
        paths["mr_critic_lora"],
        paths["mr_critic_head"],
        paths["mr_ai_lora"],
        paths["mr_ai_head"],
        paths["mr_panel"],
        paths["mr_mean"],
        paths["mr_std"],
        paths["text_cache"],
        paths["paraphrase_cache"],
        paths["repo_root"] / "scripts" / "train_ddpo_text.py",
        paths["repo_root"] / "scripts" / "run_train_worker.py",
        paths["repo_root"] / "scripts" / "motionreward_bridge.py",
        paths["repo_root"] / "scripts" / "calibrate_motionreward.py",
        Path(policy_python),
        Path(video_python),
        Path(landmark_python),
        Path(motionreward_python),
    ]
    missing = [str(p) for p in required if not p.exists()]
    if missing:
        raise FileNotFoundError(
            "Missing required dependencies:\n  " + "\n  ".join(missing)
        )
    print(
        f"[Preflight] All {len(required)} required assets, checkpoints, and runtimes verified!",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="End-to-end 20-stage + 2-soup training from public CLIP MLD."
    )
    p.add_argument(
        "--work-dir",
        type=Path,
        default=REPO_ROOT / "runs" / "mld_rendering_rl",
        help="Working directory for all 20 stages, model soups, and logs.",
    )
    p.add_argument(
        "--gpu",
        "--gpu-uuid",
        dest="gpu",
        default="0",
        help="CUDA device index or GPU UUID (default: 0).",
    )
    p.add_argument(
        "--recipe",
        type=Path,
        default=REPO_ROOT / "configs" / "recipe_stages.json",
        help="Path to the 20-stage + 2-soup recipe JSON.",
    )
    p.add_argument(
        "--cfg-train",
        type=Path,
        default=REPO_ROOT / "configs" / "config_mld_humanml3d_train.yaml",
    )
    p.add_argument(
        "--cfg-eval",
        type=Path,
        default=REPO_ROOT / "configs" / "config_mld_humanml3d.yaml",
    )
    p.add_argument(
        "--cfg-assets",
        type=Path,
        default=REPO_ROOT / "configs" / "assets.yaml",
    )
    p.add_argument(
        "--base-checkpoint",
        type=Path,
        default=REPO_ROOT / "checkpoints" / "1222_mld_humanml3d_FID041.ckpt",
    )
    p.add_argument(
        "--cogvideo-model",
        type=Path,
        default=REPO_ROOT / "deps" / "CogVideoX-2b",
    )
    p.add_argument(
        "--smpl-rig",
        type=Path,
        default=REPO_ROOT / "deps" / "plain_smpl_rig.npz",
    )
    p.add_argument(
        "--t5-path",
        type=Path,
        default=REPO_ROOT / "deps" / "sentence-t5-large",
    )
    p.add_argument(
        "--motionreward-dir",
        type=Path,
        default=REPO_ROOT / "deps" / "motionreward",
        help="Root directory containing MotionReward repo, checkpoints, stats, and T5 caches.",
    )
    p.add_argument("--motionreward-repo", type=Path, default=None)
    p.add_argument("--mr-stage1", type=Path, default=None)
    p.add_argument("--mr-critic-lora", type=Path, default=None)
    p.add_argument("--mr-critic-head", type=Path, default=None)
    p.add_argument("--mr-ai-lora", type=Path, default=None)
    p.add_argument("--mr-ai-head", type=Path, default=None)
    p.add_argument("--mr-panel", type=Path, default=None)
    p.add_argument("--mr-mean", type=Path, default=None)
    p.add_argument("--mr-std", type=Path, default=None)
    p.add_argument("--text-cache", type=Path, default=None)
    p.add_argument("--paraphrase-cache", type=Path, default=None)

    p.add_argument(
        "--policy-python",
        default=os.environ.get("PYTHON_BIN") or sys.executable,
        help="Python executable for the MLD policy training environment.",
    )
    p.add_argument(
        "--video-python",
        default=os.environ.get("VIDEO_PYTHON")
        or os.environ.get("COGVIDEO_PYTHON")
        or sys.executable,
        help="Python executable for the CogVideoX-2b reward worker.",
    )
    p.add_argument(
        "--landmark-python",
        default=os.environ.get("LANDMARK_PYTHON") or sys.executable,
        help="Python executable for the MediaPipe landmark worker.",
    )
    p.add_argument(
        "--motionreward-python",
        default=os.environ.get("MOTIONREWARD_PYTHON") or sys.executable,
        help="Python executable for the MotionReward auxiliary worker.",
    )
    p.add_argument(
        "--policy-mem-limit-gb",
        type=float,
        default=6.0,
        help="GPU memory cap (GiB) for the policy process when sharing one GPU (<=0 disables).",
    )
    p.add_argument(
        "--video-mem-limit-gb",
        type=float,
        default=12.0,
        help="GPU memory cap (GiB) for the CogVideoX worker (<=0 disables wrapper).",
    )
    p.add_argument(
        "--final-output-name",
        default=None,
        help="Optional override for the final soup checkpoint filename.",
    )
    p.add_argument(
        "--skip-existing",
        action="store_true",
        default=True,
        help="Skip stages whose target output checkpoints already exist (default: True).",
    )
    p.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Verify dependencies and materialize all 20 stage configs without running GPU training.",
    )
    p.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Skip asset existence checks (useful for offline --dry-run config validation).",
    )
    p.add_argument(
        "--eval-s1295",
        action="store_true",
        help="After producing the final soup checkpoint, run HumanML3D test evaluation with seed=1295.",
    )
    return p


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)

    work_dir = args.work_dir.resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    paths = resolve_paths(args)

    policy_py = resolve_executable(args.policy_python)
    video_py = resolve_executable(args.video_python)
    landmark_py = resolve_executable(args.landmark_python)
    motionreward_py = resolve_executable(args.motionreward_python)

    if not args.skip_preflight:
        verify_dependencies(paths, policy_py, video_py, landmark_py, motionreward_py)

    recipe = json.loads(paths["recipe"].read_text(encoding="utf-8"))
    video_launcher = ensure_video_worker_launcher(
        work_dir, video_py, args.video_mem_limit_gb
    )
    env = make_env(work_dir, REPO_ROOT, args.gpu)

    soups_by_trigger = {s["after_stage"]: s for s in recipe["soups"]}
    t_total = time.monotonic()

    total_stages = len(recipe["stages"])
    for idx, stage in enumerate(recipe["stages"], 1):
        sid = stage["id"]
        needed = [stage["needed_output_ckpt"]] + list(
            stage.get("also_needed_ckpts") or []
        )
        needed_paths = [stage_ckpt_path(work_dir, sid, fn) for fn in needed]
        raw_ep_ckpt = stage_ckpt_path(work_dir, sid, f"ddpo_epoch={stage['num_epochs']}.pt")

        if args.dry_run:
            tjson = rewrite_stage_configs(
                stage,
                work_dir,
                paths,
                args.gpu,
                video_launcher,
                landmark_py,
                motionreward_py,
            )
            print(
                f"[DRY-RUN {idx:02d}/{total_stages:02d}] {sid:14s} "
                f"ep<={stage['num_epochs']:2d} -> {needed} | config={tjson}",
                flush=True,
            )
        else:
            if args.skip_existing and all(p.is_file() for p in needed_paths):
                print(
                    f"[{idx:02d}/{total_stages:02d}] {sid}: all needed checkpoints already exist, skipping.",
                    flush=True,
                )
            else:
                tjson = rewrite_stage_configs(
                    stage,
                    work_dir,
                    paths,
                    args.gpu,
                    video_launcher,
                    landmark_py,
                    motionreward_py,
                )
                if not (args.skip_existing and raw_ep_ckpt.is_file()):
                    print(
                        f"[{idx:02d}/{total_stages:02d}] Running {sid} (up to epoch {stage['num_epochs']})...",
                        flush=True,
                    )
                    cmd = [
                        policy_py,
                        "-u",
                        str(REPO_ROOT / "scripts" / "run_train_worker.py"),
                        "--repo-root",
                        str(REPO_ROOT),
                        "--train-config",
                        str(tjson),
                        "--policy-gpu",
                        str(args.gpu),
                        "--policy-mem-limit-gb",
                        str(args.policy_mem_limit_gb),
                    ]
                    stage_env = make_env(work_dir / sid, REPO_ROOT, args.gpu)
                    sec = run_cmd(
                        cmd,
                        work_dir / sid / f"train_e{stage['num_epochs']}.log",
                        stage_env,
                        cwd=str(REPO_ROOT),
                    )
                    print(
                        f"[{idx:02d}/{total_stages:02d}] {sid} finished in {sec / 60.0:.1f} min.",
                        flush=True,
                    )
                for fn in needed:
                    if fn.endswith("_ema.pt"):
                        base_fn = fn.replace("_ema.pt", ".pt")
                        ema_p = stage_ckpt_path(work_dir, sid, fn)
                        if not ema_p.is_file():
                            extract_ema_checkpoint(
                                stage_ckpt_path(work_dir, sid, base_fn), ema_p
                            )

        if sid in soups_by_trigger:
            soup = soups_by_trigger[sid]
            soup_id = soup["id"]
            if soup_id == "SOUP1_35N74_35N78_30N81":
                soup_dir = work_dir / soup_id
                soup_train = soup_dir / "train"
                soup_out = soup_train / soup["output_filename"]
                if args.dry_run:
                    print(
                        f"[DRY-RUN SOUP] {soup_id} -> {soup_out} from {soup['components']}",
                        flush=True,
                    )
                else:
                    soup_train.mkdir(parents=True, exist_ok=True)
                    tmpl_dir = work_dir / soup["template_metadata_stage"]
                    shutil.copy2(tmpl_dir / "reward.json", soup_dir / "reward.json")
                    for jf in (tmpl_dir / "train").glob("resolved_*.json"):
                        shutil.copy2(jf, soup_train / jf.name)
                    for tj in tmpl_dir.glob("train_e*.json"):
                        shutil.copy2(tj, soup_dir / tj.name)
                    if not (args.skip_existing and soup_out.is_file()):
                        w_paths = [
                            (stage_ckpt_path(work_dir, c["stage"], c["ckpt"]), c["weight"])
                            for c in soup["components"]
                        ]
                        tmpl_ckpt = stage_ckpt_path(
                            work_dir, soup["template_metadata_stage"], "ddpo_epoch=42.pt"
                        )
                        build_model_soup(soup_out, w_paths, keep_metadata_from=tmpl_ckpt)
            else:
                final_dir = work_dir / "final"
                out_name = args.final_output_name or soup["output_filename"]
                final_ckpt = final_dir / out_name
                if args.dry_run:
                    print(
                        f"[DRY-RUN FINAL SOUP] {soup_id} -> {final_ckpt} from {soup['components']}",
                        flush=True,
                    )
                else:
                    w_paths = [
                        (stage_ckpt_path(work_dir, c["stage"], c["ckpt"]), c["weight"])
                        for c in soup["components"]
                    ]
                    build_model_soup(final_ckpt, w_paths, keep_metadata_from=None)
                    print(
                        f"\n=== TRAINING COMPLETE in {(time.monotonic() - t_total) / 3600.0:.2f} hours ===",
                        flush=True,
                    )
                    print(f"Final checkpoint: {final_ckpt}", flush=True)
                    print(f"SHA-256: {sha256_file(final_ckpt)}", flush=True)

                    if args.eval_s1295:
                        print(
                            "[Eval] Running native HumanML3D test split (seed=1295, 1 rep)...",
                            flush=True,
                        )
                        eval_out = final_dir / "eval_test_s1295"
                        eval_cmd = [
                            policy_py,
                            "-u",
                            str(REPO_ROOT / "scripts" / "evaluate_ddpo_text.py"),
                            "--cfg",
                            str(paths["cfg_eval"]),
                            "--cfg_assets",
                            str(paths["cfg_assets"]),
                            "--base_checkpoint",
                            str(paths["base_checkpoint"]),
                            "--ddpo_checkpoint",
                            str(final_ckpt),
                            "--split",
                            "test",
                            "--seed",
                            "1295",
                            "--replication_times",
                            "1",
                            "--device",
                            "0",
                            "--batch_size",
                            "32",
                            "--num_workers",
                            "0",
                            "--skip_multimodality",
                            "--output_dir",
                            str(eval_out),
                        ]
                        sec = run_cmd(
                            eval_cmd,
                            final_dir / "eval_test_s1295.log",
                            env,
                            cwd=str(REPO_ROOT),
                        )
                        print(
                            f"[Eval] Done in {sec:.1f}s. Log: {final_dir / 'eval_test_s1295.log'}",
                            flush=True,
                        )

    if args.dry_run:
        print(
            f"\n[DRY-RUN PASSED] All {total_stages} training stages + {len(recipe['soups'])} soups validated cleanly!",
            flush=True,
        )


if __name__ == "__main__":
    main()
