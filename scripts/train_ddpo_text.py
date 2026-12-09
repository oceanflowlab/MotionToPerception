import argparse
import copy
import json
import math
import os
import random
import sys
from collections import defaultdict
from pathlib import Path

# Visibility must be selected before NumPy/torch/Lightning (including their
# transitive imports) can discover GPUs or cache a native CUDA device count.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)


def _bootstrap_train_config(path, seen=None):
    absolute = os.path.abspath(path)
    seen = set() if seen is None else set(seen)
    if absolute in seen:
        raise ValueError(f"Circular DDPO train config inheritance: {absolute}")
    seen.add(absolute)
    with open(absolute, "r", encoding="utf-8") as handle:
        text = handle.read()
    try:
        config = json.loads(text)  # JSON is also valid YAML; no extra imports.
    except json.JSONDecodeError:
        import yaml  # PyYAML only; do not import OmegaConf/torch here.
        config = yaml.safe_load(text)
    if not isinstance(config, dict):
        raise ValueError("DDPO train config must contain a top-level mapping")
    parent = config.pop("extends", None)
    if parent is None:
        return config
    if not isinstance(parent, str):
        raise ValueError("DDPO train config 'extends' must be a file path string")
    if not os.path.isabs(parent):
        parent = os.path.join(os.path.dirname(absolute), parent)
    merged = _bootstrap_train_config(parent, seen)
    merged.update(config)
    return merged


def bootstrap_policy_cuda_visibility(argv=None, environ=None):
    """CLI > inherited YAML > existing environment, before any CUDA imports."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--train_config", default=None)
    parser.add_argument("--policy_cuda_visible_devices", default=None)
    args, _ = parser.parse_known_args(sys.argv[1:] if argv is None else argv)
    env = os.environ if environ is None else environ
    config = _bootstrap_train_config(args.train_config) if args.train_config else {}
    value = args.policy_cuda_visible_devices
    origin = "cli"
    if value is None:
        value = config.get("policy_cuda_visible_devices")
        origin = "train_config"
    if value is None:
        return {"origin":"environment", "value":env.get("CUDA_VISIBLE_DEVICES")}
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError("policy_cuda_visible_devices must be a string or integer")
    value = str(value)
    if "${" in value:
        raise ValueError("CUDA visibility interpolation cannot be resolved before torch imports; pass a literal UUID with --policy_cuda_visible_devices")
    env["CUDA_VISIBLE_DEVICES"] = value
    return {"origin":origin, "value":value}


_BOOTSTRAP_VISIBILITY = bootstrap_policy_cuda_visibility() if __name__ == "__main__" else None

import torch
from mld.utils.cuda import ensure_uuid_cuda_device_count
# Lightning may query/cache counts during import; repair the verified NVML bug
# before importing Lightning, while the intended visibility is already fixed.
_BOOTSTRAP_CUDA_COMPAT = ensure_uuid_cuda_device_count() if __name__ == "__main__" else None
import numpy as np
import pytorch_lightning as pl
from omegaconf import OmegaConf
from tqdm import tqdm
from torch.utils.data import DataLoader

import mld.ddpo.rewards as reward_lib
from mld.config import parse_args
from mld.data.get_data import get_datasets
from mld.ddpo.action_pipeline import move_batch_to_device
from mld.ddpo.ddim_with_logprob import ddim_step_with_logprob
from mld.ddpo.logging import default_log_path, tee_stdout_stderr
from mld.ddpo.text_pipeline import predict_noise_text, sample_text_with_logprob
from mld.models.get_model import get_model


def disable_t2m_evaluator_for_ddpo():
    from mld.models.modeltype.mld import MLD

    def _noop_get_t2m_evaluator(self, cfg):
        return None

    MLD._get_t2m_evaluator = _noop_get_t2m_evaluator

def load_ddpo_train_config(path, seen=None):
    """Load a flat DDPO config with optional single-file inheritance."""
    absolute_path = os.path.abspath(path)
    seen = set() if seen is None else set(seen)
    if absolute_path in seen:
        raise ValueError(f"Circular DDPO train config inheritance: {absolute_path}")
    seen.add(absolute_path)

    loaded = OmegaConf.to_container(OmegaConf.load(absolute_path), resolve=True)
    if not isinstance(loaded, dict):
        raise ValueError("DDPO train config must contain a top-level mapping")

    parent = loaded.pop("extends", None)
    if parent is None:
        return loaded
    if not isinstance(parent, str):
        raise ValueError("DDPO train config 'extends' must be a file path string")
    if not os.path.isabs(parent):
        parent = os.path.join(os.path.dirname(absolute_path), parent)
    merged = load_ddpo_train_config(parent, seen=seen)
    merged.update(loaded)
    return merged



def parse_ddpo_args():
    config_parser = argparse.ArgumentParser(add_help=False)
    config_parser.add_argument("--train_config", default=None)
    config_args, _ = config_parser.parse_known_args()

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--train_config",
        default=None,
        help="YAML/JSON file containing DDPO arguments; explicit CLI arguments override it",
    )
    parser.add_argument(
        "--policy_cuda_visible_devices",
        default=None,
        help="set CUDA_VISIBLE_DEVICES for the MLD process (use an empty string for CPU)",
    )
    parser.add_argument("--cfg", default="./configs/config_mld_humanml3d.yaml")
    parser.add_argument("--cfg_assets", default="./configs/assets.yaml")
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--device", type=int, nargs="+", default=None)
    parser.add_argument("--nodebug", action="store_true")
    parser.add_argument("--num_epochs", type=int, default=100)
    parser.add_argument("--sample_batches_per_epoch", type=int, default=2)
    parser.add_argument("--rollouts_per_prompt", type=int, default=1,
                        help="independent motion draws per exact condition instance; total batch calls stay fixed")
    parser.add_argument("--advantage_estimator", choices=["global", "prompt_rloo"], default="global")
    parser.add_argument("--optimizer_step_per_rollout", action="store_true",
                        help="accumulate all selected transitions and trajectories before one Adam step per inner epoch")
    parser.add_argument("--optimizer_motions_per_step", type=int, default=0,
                        help="accumulate all selected timesteps of this many motions per Adam step; 0 keeps legacy accumulation")
    parser.add_argument("--post_update_diagnostics", action="store_true",
                        help="replay selected stored transitions after each inner epoch using actual rollout means")
    parser.add_argument("--sample_steps", type=int, default=None)
    parser.add_argument("--eta", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--train_num_workers", type=int, default=None)
    parser.add_argument("--logprob_reduction", choices=["sum", "mean"], default="sum",
                        help="joint log density (paper) or historical dimension mean")
    parser.add_argument("--resume", default=None, help="resume a full training-state checkpoint")
    parser.add_argument("--resume_stage_config", default=None,
                        help="explicit JSON declaration of alternating-MR changes and optional paper learning_rate when resuming")
    parser.add_argument("--init_denoiser", default=None,
                        help="initialize policy weights from a legacy DDPO checkpoint, resetting optimizer/epoch")
    parser.add_argument("--reference_denoiser", default=None,
                        help="optional checkpoint['denoiser'] for the frozen reference; defaults to original pretrained weights")
    parser.add_argument("--motionreward_aux_config", default=None,
                        help="optional MotionReward auxiliary gradient; requires >=16 independent paper motions per Adam step; terminal rewards stay unchanged")
    parser.add_argument("--rollout_cache_out", default=None,
                        help="atomically save the original-policy, zero-update single-round rollout before optimization")
    parser.add_argument("--rollout_cache_in", default=None,
                        help="reuse a matching original-policy single-round rollout and its post-collection RNG")
    parser.add_argument("--train_batch_size", type=int, default=None)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=1)
    parser.add_argument("--num_inner_epochs", type=int, default=1)
    parser.add_argument("--timestep_fraction", type=float, default=1.0)
    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--adam_weight_decay", type=float, default=1e-4)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--clip_range", type=float, default=1e-3)
    parser.add_argument("--adv_clip_max", type=float, default=5.0)
    parser.add_argument("--lambda_text_reward", type=float, default=0.0, help="weight for T2M text-motion alignment reward")
    parser.add_argument("--lambda_base_kl", type=float, default=0.0, help="weight for approximate KL penalty to the frozen base denoiser")
    parser.add_argument("--reference_penalty_kind", choices=["sampled_logratio", "analytic_gaussian"],
                        default="sampled_logratio", help="reference penalty; historical Eq10 surrogate remains the default")
    parser.add_argument("--reward_fn", default="motion_naturalness_prior")
    parser.add_argument(
        "--reward_kwargs",
        default="{}",
        help="JSON kwargs passed to the reward factory, or @path/to/reward.json",
    )
    parser.add_argument(
        "--rewards",
        nargs="+",
        default=None,
        metavar="NAME=WEIGHT",
        help=(
            "composable rewards: video_naturalness, video_text, smoothness, "
            "foot_sliding, motion_naturalness"
        ),
    )
    parser.add_argument(
        "--cogvideo_config",
        default="configs/ddpo_cogvideo_reward.json",
        help="CogVideo worker/renderer JSON used by video_* rewards",
    )
    parser.add_argument("--cogvideo_gpus", default=None, help="override CogVideo CUDA_VISIBLE_DEVICES")
    parser.add_argument("--cogvideo_vae_device", default=None, help="worker-local device for the CogVideo VAE")
    parser.add_argument("--cogvideo_text_device", default=None, help="worker-local device for the CogVideo text encoder")
    parser.add_argument("--cogvideo_transformer_device", default=None, help="worker-local device for the CogVideo transformer")
    parser.add_argument("--video_timesteps", type=int, nargs="+", default=None)
    parser.add_argument("--video_noise_samples", type=int, default=None)
    parser.add_argument("--video_seed", type=int, default=None)
    parser.add_argument("--smooth_acceleration_weight", type=float, default=1.0)
    parser.add_argument("--smooth_jerk_weight", type=float, default=0.25)
    parser.add_argument("--motion_velocity_weight", type=float, default=0.05)
    parser.add_argument("--motion_acceleration_weight", type=float, default=1.0)
    parser.add_argument("--motion_jerk_weight", type=float, default=0.25)
    parser.add_argument("--motion_foot_sliding_weight", type=float, default=0.0)
    parser.add_argument("--pretrained", default=None)
    parser.add_argument("--save_dir", default="./experiments/ddpo_text_motion_naturalness")
    parser.add_argument("--save_freq", type=int, default=10)
    parser.add_argument(
        "--eval_freq",
        type=int,
        default=0,
        help="run one non-multimodality test evaluation every N epochs; 0 disables periodic evaluation",
    )
    parser.add_argument(
        "--eval_batch_size",
        type=int,
        default=32,
        help="batch size for periodic R-precision/FID evaluation",
    )
    parser.add_argument(
        "--eval_num_workers",
        type=int,
        default=8,
        help="number of dataloader workers for periodic evaluation",
    )
    parser.add_argument(
        "--eval_diversity_times",
        type=int,
        default=300,
        help="number of pairs used for Diversity during periodic evaluation",
    )
    parser.add_argument(
        "--eval_limit_test_batches",
        type=float,
        default=None,
        help="optional Lightning test-batch limit for a quick periodic-eval smoke test",
    )
    parser.add_argument("--log_file", default=None, help="path for a tee of stdout/stderr; defaults to save_dir/log_<time>_train.log")
    parser.add_argument("--no_cfg", action="store_true")
    parser.add_argument("--no_decode", action="store_true", help="skip VAE decode/recover during sampling")
    parser.add_argument("--skip_pretrained_vae", action="store_true", help="do not load TRAIN.PRETRAINED_VAE")
    if config_args.train_config:
        loaded = load_ddpo_train_config(config_args.train_config)
        if isinstance(loaded.get("rewards"), dict):
            loaded["rewards"] = [
                f"{name}={weight}" for name, weight in loaded["rewards"].items()
            ]
        valid_keys = {action.dest for action in parser._actions}
        unknown_keys = sorted(set(loaded) - valid_keys)
        if unknown_keys:
            raise ValueError(f"Unknown DDPO train config keys: {', '.join(unknown_keys)}")
        parser.set_defaults(**loaded)
    return parser.parse_args()


def load_cfg(ddpo_args):
    argv = ["train_ddpo_text.py", "--cfg", ddpo_args.cfg, "--cfg_assets", ddpo_args.cfg_assets]
    if ddpo_args.batch_size is not None:
        argv += ["--batch_size", str(ddpo_args.batch_size)]
    if ddpo_args.device is not None:
        argv += ["--device", *[str(device) for device in ddpo_args.device]]
    if ddpo_args.nodebug:
        argv += ["--nodebug"]

    old_argv = sys.argv
    try:
        sys.argv = argv
        cfg = parse_args()
    finally:
        sys.argv = old_argv
    return cfg


def load_pretrained(model, checkpoint_path):
    if not checkpoint_path:
        return
    state_dict = torch.load(checkpoint_path, map_location="cpu")["state_dict"]
    model.load_state_dict(state_dict, strict=False)

def load_reward_kwargs(value):
    if isinstance(value, dict):
        return copy.deepcopy(value)
    if not isinstance(value, str):
        raise TypeError("reward_kwargs must be a mapping, JSON string, or @file path")
    if value.startswith("@"):
        with open(value[1:], "r", encoding="utf-8") as handle:
            return json.load(handle)
    return json.loads(value)

REWARD_NAMES = {
    "video_naturalness",
    "video_text",
    "smoothness",
    "foot_sliding",
    "motion_naturalness",
}


def parse_reward_specs(specs):
    weights = {}
    for spec in specs:
        name, separator, value = spec.partition("=")
        if name not in REWARD_NAMES:
            choices = ", ".join(sorted(REWARD_NAMES))
            raise ValueError(f"Unknown reward {name!r}; choose from: {choices}")
        weight = float(value) if separator else 1.0
        weights[name] = weights.get(name, 0.0) + weight
    return weights


def build_reward_fn(ddpo_args):
    """Build the legacy single reward or the new composable reward."""
    if not ddpo_args.rewards:
        reward_kwargs = load_reward_kwargs(ddpo_args.reward_kwargs)
        return getattr(reward_lib, ddpo_args.reward_fn)(**reward_kwargs)

    weights = parse_reward_specs(ddpo_args.rewards)
    components = []
    video_naturalness = weights.get("video_naturalness", 0.0)
    video_text = weights.get("video_text", 0.0)
    if video_naturalness != 0.0 or video_text != 0.0:
        config_spec = ddpo_args.cogvideo_config
        if not config_spec.startswith("@"):
            config_spec = "@" + config_spec
        video_kwargs = load_reward_kwargs(config_spec)
        video_kwargs.pop("reward_scale", None)
        video_kwargs["reference_prompt"] = video_kwargs.pop("prompt", "")
        video_kwargs["naturalness_weight"] = video_naturalness
        video_kwargs["text_alignment_weight"] = video_text
        if ddpo_args.cogvideo_gpus is not None:
            video_kwargs["cuda_visible_devices"] = ddpo_args.cogvideo_gpus
        if ddpo_args.cogvideo_vae_device is not None:
            video_kwargs["vae_device"] = ddpo_args.cogvideo_vae_device
        if ddpo_args.cogvideo_text_device is not None:
            video_kwargs["text_device"] = ddpo_args.cogvideo_text_device
        if ddpo_args.cogvideo_transformer_device is not None:
            video_kwargs["transformer_device"] = ddpo_args.cogvideo_transformer_device
        if ddpo_args.video_timesteps is not None:
            video_kwargs["timesteps"] = ddpo_args.video_timesteps
        if ddpo_args.video_noise_samples is not None:
            video_kwargs["num_noise_samples"] = ddpo_args.video_noise_samples
        if ddpo_args.video_seed is not None:
            video_kwargs["seed"] = ddpo_args.video_seed
        components.append(
            {
                "name": "cogvideo_naturalness_and_text",
                "kwargs": video_kwargs,
            }
        )

    smoothness = weights.get("smoothness", 0.0)
    if smoothness != 0.0:
        components.append(
            {
                "name": "motion_naturalness_prior",
                "weight": smoothness,
                "kwargs": {
                    "velocity_weight": 0.0,
                    "acceleration_weight": ddpo_args.smooth_acceleration_weight,
                    "jerk_weight": ddpo_args.smooth_jerk_weight,
                    "foot_sliding_weight": 0.0,
                },
            }
        )

    foot_sliding = weights.get("foot_sliding", 0.0)
    if foot_sliding != 0.0:
        components.append(
            {
                "name": "motion_naturalness_prior",
                "weight": foot_sliding,
                "kwargs": {
                    "velocity_weight": 0.0,
                    "acceleration_weight": 0.0,
                    "jerk_weight": 0.0,
                    "foot_sliding_weight": 1.0,
                },
            }
        )

    motion_naturalness = weights.get("motion_naturalness", 0.0)
    if motion_naturalness != 0.0:
        components.append(
            {
                "name": "motion_naturalness_prior",
                "weight": motion_naturalness,
                "kwargs": {
                    "velocity_weight": ddpo_args.motion_velocity_weight,
                    "acceleration_weight": ddpo_args.motion_acceleration_weight,
                    "jerk_weight": ddpo_args.motion_jerk_weight,
                    "foot_sliding_weight": ddpo_args.motion_foot_sliding_weight,
                },
            }
        )

    if not components:
        raise ValueError("--rewards must contain at least one non-zero component")
    return reward_lib.combined_reward(components)



def freeze_for_ddpo(model):
    for param in model.parameters():
        param.requires_grad = False
    for param in model.denoiser.parameters():
        param.requires_grad = True
    if hasattr(model, "vae"):
        model.vae.eval()
    if hasattr(model, "text_encoder"):
        model.text_encoder.eval()
    # Eval mode is intentional even for the trainable denoiser: a transition
    # density must use the same deterministic network during rollout and replay.
    # requires_grad, rather than module.training, controls policy optimization.
    model.eval()


def freeze_module(module):
    module.eval()
    for param in module.parameters():
        param.requires_grad = False
    return module


def configure_periodic_evaluation(cfg, ddpo_args):
    if ddpo_args.eval_freq <= 0:
        return
    if ddpo_args.eval_batch_size <= 0:
        raise ValueError("--eval_batch_size must be positive")
    if ddpo_args.eval_num_workers <= 0:
        raise ValueError("--eval_num_workers must be positive because the test dataloader uses persistent workers")

    eval_dir = os.path.join(ddpo_args.save_dir, "periodic_eval")
    os.makedirs(eval_dir, exist_ok=True)
    cfg.TEST.BATCH_SIZE = ddpo_args.eval_batch_size
    cfg.TEST.NUM_WORKERS = ddpo_args.eval_num_workers
    cfg.TEST.REPLICATION_TIMES = 1
    cfg.TEST.NUM_SAMPLES = 1
    cfg.TEST.DIVERSITY_TIMES = ddpo_args.eval_diversity_times
    cfg.TEST.SAVE_PREDICTIONS = False
    cfg.TEST.COUNT_TIME = False
    cfg.TEST.REP_I = 0
    cfg.FOLDER = eval_dir
    cfg.FOLDER_EXP = eval_dir
    cfg.TIME = "periodic"


def build_periodic_evaluator(cfg, ddpo_args, device):
    if ddpo_args.eval_freq <= 0:
        return None
    accelerator = "gpu" if device.type == "cuda" else "cpu"
    devices = [device.index or 0] if device.type == "cuda" else 1
    return pl.Trainer(
        benchmark=False,
        accelerator=accelerator,
        devices=devices,
        default_root_dir=cfg.FOLDER_EXP,
        deterministic=False,
        detect_anomaly=False,
        enable_progress_bar=False,
        logger=None,
        limit_test_batches=(
            ddpo_args.eval_limit_test_batches
            if ddpo_args.eval_limit_test_batches is not None
            else 1.0
        ),
    )


def run_periodic_evaluation(trainer, model, datamodule, cfg, ddpo_args, epoch):
    epoch_number = epoch + 1
    eval_dir = os.path.join(ddpo_args.save_dir, "periodic_eval")
    cfg.TIME = f"epoch_{epoch_number:04d}"
    cfg.TEST.REP_I = 0
    datamodule.is_mm = False

    print(
        f"Running periodic evaluation at epoch {epoch_number}: "
        "one test generation, multimodality disabled."
    )
    training_device = next(model.denoiser.parameters()).device
    original_test_step = model.test_step

    def quiet_test_step(batch, batch_idx):
        previous_times = model.times
        model.times = []
        try:
            return original_test_step(batch, batch_idx)
        finally:
            model.times = previous_times

    model.test_step = quiet_test_step
    try:
        metrics = trainer.test(model, datamodule=datamodule)[0]
    finally:
        model.test_step = original_test_step
        model.to(training_device)
    metrics = {key: float(value) for key, value in metrics.items()}
    metrics["epoch"] = epoch_number

    metric_path = os.path.join(eval_dir, f"metrics_epoch_{epoch_number:04d}.json")
    with open(metric_path, "w", encoding="utf-8") as handle:
        json.dump(metrics, handle, indent=2, sort_keys=True)
    history_path = os.path.join(eval_dir, "metrics_history.jsonl")
    with open(history_path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(metrics, sort_keys=True) + "\n")
    print({"periodic_eval": metric_path, **metrics})

    model.eval()
    if hasattr(model, "vae"):
        model.vae.eval()
    if hasattr(model, "text_encoder"):
        model.text_encoder.eval()
    for name in ["t2m_moveencoder", "t2m_motionencoder", "t2m_textencoder"]:
        if hasattr(model, name):
            freeze_module(getattr(model, name))


def t2m_text_alignment_reward(model, datamodule, batch, sample):
    if sample.get("features") is None:
        raise ValueError("--lambda_text_reward requires decoded samples; do not use --no_decode.")
    if not all(hasattr(model, name) for name in ["t2m_moveencoder", "t2m_motionencoder", "t2m_textencoder"]):
        raise ValueError("--lambda_text_reward requires T2M evaluator modules to be loaded.")

    features = datamodule.renorm4t2m(sample["features"].detach())
    lengths = sample["lengths"].detach().long()
    word_embs = batch["word_embs"].detach().to(features.device)
    pos_ohot = batch["pos_ohot"].detach().to(features.device)
    text_lengths = batch["text_len"].detach().to(features.device)

    motion_sort_idx = torch.argsort(lengths, descending=True)
    motion_unsort_idx = torch.argsort(motion_sort_idx)
    motion_features = features[motion_sort_idx]
    motion_lengths = lengths[motion_sort_idx]
    motion_lengths = torch.div(
        motion_lengths,
        model.cfg.DATASET.HUMANML3D.UNIT_LEN,
        rounding_mode="floor",
    )

    text_sort_idx = torch.argsort(text_lengths, descending=True)
    text_unsort_idx = torch.argsort(text_sort_idx)
    text_word_embs = word_embs[text_sort_idx]
    text_pos_ohot = pos_ohot[text_sort_idx]
    sorted_text_lengths = text_lengths[text_sort_idx]

    with torch.no_grad():
        motion_mov = model.t2m_moveencoder(motion_features[..., :-4])
        motion_emb = model.t2m_motionencoder(motion_mov, motion_lengths)[motion_unsort_idx]
        text_emb = model.t2m_textencoder(text_word_embs, text_pos_ohot, sorted_text_lengths)[text_unsort_idx]
        reward = -torch.norm(text_emb - motion_emb, dim=1)
    return reward



def seed_data_worker(worker_id):
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)


def epoch_data_iterator(datamodule, ddpo_args, epoch):
    """Re-shuffle each rollout without caching old batches or persistent RNGs.

    Each rollout epoch has an independent loader generator, so checkpoints at
    epoch boundaries restore both policy RNG and data-worker randomness.
    """
    options = dict(datamodule.dataloader_options)
    if ddpo_args.train_num_workers is not None:
        options["num_workers"] = ddpo_args.train_num_workers
    generator = torch.Generator().manual_seed(ddpo_args.seed + epoch)
    loader = DataLoader(
        datamodule.train_dataset, shuffle=True, persistent_workers=False,
        generator=generator, worker_init_fn=seed_data_worker, **options,
    )
    if len(loader) == 0:
        raise ValueError("Training dataloader is empty")
    while True:
        yield from loader


def _load_training_file(path):
    # Full checkpoints contain Python/NumPy RNG state in addition to tensors.
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:  # torch releases before weights_only
        return torch.load(path, map_location="cpu")


def capture_rng_state(device=None):
    # Only the policy's logical device participates in this process. Querying
    # every visible GPU can initialize unrelated devices (or fail on a bad GPU).
    device = torch.device(device) if device is not None else torch.device("cpu")
    cuda_state = ({str(device): torch.cuda.get_rng_state(device)}
                  if device.type == "cuda" else None)
    return {
        "python": random.getstate(), "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(), "cuda": cuda_state,
    }


def restore_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        if isinstance(state["cuda"], dict):
            for device, value in state["cuda"].items():
                torch.cuda.set_rng_state(value, device=device)
        else:  # compatibility with early format-2 checkpoints
            torch.cuda.set_rng_state_all(state["cuda"])


def save_training_checkpoint(path, model, optimizer, cfg, ddpo_args,
                             completed_epochs, global_step, optimizer_step,
                             resolved_reward_kwargs=None, motionreward_aux_state=None,
                             resume_stage_history=None):
    state = {
        "format_version": 2, "denoiser": model.denoiser.state_dict(),
        "optimizer": optimizer.state_dict(), "epoch": completed_epochs,
        "global_step": global_step, "optimizer_step": optimizer_step,
        "rng_state": capture_rng_state(next(model.denoiser.parameters()).device),
        "train_args": vars(ddpo_args),
        "base_checkpoint": cfg.TRAIN.PRETRAINED,
        "cfg": OmegaConf.to_container(cfg, resolve=True),
        "resolved_reward_kwargs": copy.deepcopy(resolved_reward_kwargs),
        "motionreward_aux_state": copy.deepcopy(motionreward_aux_state),
        "resume_stage_history": copy.deepcopy(resume_stage_history or []),
    }
    temporary = path + ".tmp"
    torch.save(state, temporary)
    os.replace(temporary, path)


def _paper_stage_changes(spec):
    changes = spec.get("paper_changes", {})
    if not isinstance(changes, dict) or set(changes) - {"learning_rate"}:
        raise ValueError("Resume stage paper_changes may only declare learning_rate")
    if "learning_rate" in changes:
        value = changes["learning_rate"]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError("Resume stage paper learning_rate must be positive and finite")
    return changes


def _mr_optimizer_stage_changes(spec):
    if "optimizer_changes" not in spec:
        return None
    changes = spec["optimizer_changes"]
    required = {"restart_mr_adam", "restart_mr_warmup"}
    if not isinstance(changes, dict) or set(changes) != required or any(
            changes[key] is not True for key in required):
        raise ValueError("Resume stage optimizer_changes requires exactly restart_mr_adam=true and restart_mr_warmup=true; paper optimizer restart is forbidden")
    return changes


def load_resume_stage_spec(args):
    """Read an explicit MR stage with an optional declared paper LR change."""
    stage_path = getattr(args, "resume_stage_config", None)
    if stage_path is None:
        return None
    if not args.resume:
        raise ValueError("--resume_stage_config requires --resume")
    auxiliary_path = getattr(args, "motionreward_aux_config", None)
    if auxiliary_path is None:
        raise ValueError("--resume_stage_config requires alternating_adam MotionReward")
    with open(auxiliary_path, encoding="utf-8") as handle:
        auxiliary_options = json.load(handle)
    if not isinstance(auxiliary_options, dict) or auxiliary_options.get("update_mode") != "alternating_adam":
        raise ValueError("--resume_stage_config is restricted to alternating_adam MotionReward")
    with open(stage_path, encoding="utf-8") as handle:
        spec = json.load(handle)
    required = {"parent_checkpoint", "auxiliary_changes", "worker_changes", "reason"}
    if not isinstance(spec, dict) or not required.issubset(spec) or set(spec) - required - {"paper_changes", "optimizer_changes"}:
        raise ValueError("Resume stage JSON requires parent_checkpoint, auxiliary_changes, worker_changes, reason; only optional paper_changes and optimizer_changes are allowed")
    if not isinstance(spec["parent_checkpoint"], str) or not spec["parent_checkpoint"].strip():
        raise ValueError("Resume stage parent_checkpoint must be a nonempty path")
    if Path(spec["parent_checkpoint"]).expanduser().resolve() != Path(args.resume).expanduser().resolve():
        raise ValueError("Resume stage parent_checkpoint differs from --resume")
    if not isinstance(spec["reason"], str) or not spec["reason"].strip():
        raise ValueError("Resume stage reason must be nonempty")
    if not isinstance(spec["auxiliary_changes"], dict) or not isinstance(spec["worker_changes"], dict):
        raise ValueError("Resume stage auxiliary_changes and worker_changes must be JSON dictionaries")
    _paper_stage_changes(spec)
    _mr_optimizer_stage_changes(spec)
    return spec


def resume_training(path, model, optimizer, ddpo_args, base_checkpoint, motionreward_aux=None,
                    resume_stage_spec=None, resume_stage_history=None):
    from mld.ddpo.reward_sampling import reward_sampling_contract
    state = _load_training_file(path)
    required = {"optimizer", "epoch", "rng_state", "global_step", "train_args"}
    if not required.issubset(state):
        raise ValueError("Legacy weights-only checkpoint: use --init_denoiser instead of --resume")
    saved_args = state["train_args"]
    paper_learning_rate_override = None
    if resume_stage_spec is not None:
        if motionreward_aux is None or getattr(motionreward_aux, "update_mode", None) != "alternating_adam":
            raise ValueError("A resume stage may only change an alternating_adam MotionReward auxiliary")
        if Path(resume_stage_spec["parent_checkpoint"]).expanduser().resolve() != Path(path).expanduser().resolve():
            raise ValueError("Resume stage parent_checkpoint differs from loaded checkpoint")
        paper_changes = _paper_stage_changes(resume_stage_spec)
        optimizer_changes = _mr_optimizer_stage_changes(resume_stage_spec)
        if paper_changes:
            new_rate = paper_changes["learning_rate"]
            if "learning_rate" not in saved_args or saved_args["learning_rate"] == new_rate:
                raise ValueError("Declared paper learning_rate must differ from the saved learning_rate")
            if ddpo_args.learning_rate != new_rate:
                raise ValueError("Current paper learning_rate must exactly match its stage declaration")
            paper_learning_rate_override = float(new_rate)
        # Preserve all paper settings except an explicitly declared actor LR.
        paper_keys = (
            "cfg", "cfg_assets", "learning_rate", "adam_weight_decay", "max_grad_norm",
            "batch_size", "train_batch_size", "train_num_workers", "sample_batches_per_epoch",
            "num_inner_epochs", "gradient_accumulation_steps", "timestep_fraction",
            "clip_range", "adv_clip_max", "lambda_base_kl", "lambda_text_reward",
            "reward_fn", "rewards", "no_decode", "skip_pretrained_vae", "post_update_diagnostics", "eval_freq",
        )
        for key in paper_keys:
            if key == "learning_rate" and paper_changes:
                continue
            if key not in saved_args or saved_args[key] != getattr(ddpo_args, key):
                raise ValueError("MR-only resume stage changes or lacks paper setting provenance: " + key)
    for key in ("seed", "eta", "sample_steps", "logprob_reduction", "no_cfg"):
        if saved_args.get(key) != getattr(ddpo_args, key):
            raise ValueError(f"Resume changes {key}: {saved_args.get(key)!r} -> {getattr(ddpo_args, key)!r}")
    for key, default in (("rollouts_per_prompt", 1), ("advantage_estimator", "global"),
                         ("optimizer_step_per_rollout", False), ("optimizer_motions_per_step", 0),
                         ("reference_penalty_kind", "sampled_logratio")):
        if saved_args.get(key, default) != getattr(ddpo_args, key, default):
            raise ValueError(f"Resume changes {key}; use --init_denoiser for a new optimization stage")
    if os.path.abspath(state["base_checkpoint"]) != os.path.abspath(base_checkpoint):
        raise ValueError("Resume must use the same pretrained reference checkpoint")
    for key in ("reference_denoiser", "motionreward_aux_config"):
        previous_path = saved_args.get(key)
        current_path = getattr(ddpo_args, key, None)
        previous_path = os.path.abspath(previous_path) if previous_path is not None else None
        current_path = os.path.abspath(current_path) if current_path is not None else None
        if previous_path != current_path and not (key == "motionreward_aux_config" and resume_stage_spec is not None):
            raise ValueError(f"Resume changes {key}; use --init_denoiser for a new optimization stage")
    current_reward = load_reward_kwargs(ddpo_args.reward_kwargs)
    previous_reward = state.get("resolved_reward_kwargs")
    if previous_reward is None:
        sidecar = os.path.join(os.path.dirname(path), "resolved_reward_kwargs.json")
        if os.path.isfile(sidecar):
            with open(sidecar, encoding="utf-8") as handle:
                previous_reward = json.load(handle)
    if previous_reward is not None:
        if resume_stage_spec is not None and previous_reward != current_reward:
            raise ValueError("MR-only resume stage cannot change any frozen four-RGB reward kwargs")
        if reward_sampling_contract(previous_reward) != reward_sampling_contract(current_reward):
            raise ValueError("Resume changes the frozen video probe sampling contract; use --init_denoiser for a new stage")
    elif resume_stage_spec is not None:
        raise ValueError("MR-only resume stage requires complete frozen four-RGB reward provenance")
    elif reward_sampling_contract(current_reward)["mode"] != "fixed":
        raise ValueError("Resume lacks video sampling provenance; use --init_denoiser for a new stage")
    auxiliary_state = state.get("motionreward_aux_state")
    if motionreward_aux is None:
        if auxiliary_state is not None:
            raise ValueError("Resume disables the saved MotionReward auxiliary; use --init_denoiser for a new stage")
    else:
        if auxiliary_state is None:
            raise ValueError("Resume lacks frozen MotionReward auxiliary state; use --init_denoiser for a new stage")
        previous_history = copy.deepcopy(state.get("resume_stage_history", []))
        if "resume_stage_history" in state and previous_history != auxiliary_state.get("stage_history", []):
            raise ValueError("Checkpoint top-level and auxiliary resume stage histories disagree")
        if resume_stage_spec is None:
            motionreward_aux.load_state_dict(auxiliary_state)
        else:
            auxiliary_spec = {key: resume_stage_spec[key] for key in (
                "parent_checkpoint", "auxiliary_changes", "worker_changes", "reason")}
            if optimizer_changes is not None:
                auxiliary_spec["optimizer_changes"] = copy.deepcopy(optimizer_changes)
            motionreward_aux.load_state_dict(auxiliary_state, stage_override=auxiliary_spec)
            history = getattr(motionreward_aux, "stage_history", None)
            if not history or history[-1].get("stage_override") != auxiliary_spec:
                raise ValueError("Alternating auxiliary did not retain the complete resume stage declaration")
            history[-1]["full_stage_spec"] = copy.deepcopy(resume_stage_spec)
            history[-1]["paper_changes"] = copy.deepcopy(paper_changes)
            history[-1]["parent_completed_epochs"] = int(state["epoch"])
            history[-1]["parent_paper_optimizer_step"] = int(state.get("optimizer_step", 0))
            history[-1]["parent_global_step"] = int(state["global_step"])
    model.denoiser.load_state_dict(state["denoiser"], strict=True)
    optimizer.load_state_dict(state["optimizer"])
    if resume_stage_spec is not None:
        before_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        if paper_learning_rate_override is not None:
            for group in optimizer.param_groups:
                group["lr"] = paper_learning_rate_override
        after_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        history[-1].update(old_paper_learning_rate=saved_args["learning_rate"],
            new_paper_learning_rate=ddpo_args.learning_rate,
            old_paper_optimizer_lrs=before_lrs, new_paper_optimizer_lrs=after_lrs)
        if paper_learning_rate_override is not None:
            print({"resume_stage_paper_learning_rate": {"before": before_lrs, "after": after_lrs}}, flush=True)
    if resume_stage_history is not None:
        resume_stage_history[:] = copy.deepcopy(getattr(motionreward_aux, "stage_history",
                                                       state.get("resume_stage_history", [])))
    restore_rng_state(state["rng_state"])
    return int(state["epoch"]), int(state["global_step"]), int(state.get("optimizer_step", 0))


def validate_train_args(args):
    for key in ("num_epochs", "sample_batches_per_epoch", "gradient_accumulation_steps",
                "num_inner_epochs", "save_freq"):
        if getattr(args, key) <= 0:
            raise ValueError(f"--{key} must be positive")
    if not 0 < args.timestep_fraction <= 1:
        raise ValueError("--timestep_fraction must be in (0, 1]")
    if not 0 < args.eta <= 1:
        raise ValueError("DDPO requires stochastic sampling with --eta in (0, 1]")
    if args.train_batch_size is not None and args.train_batch_size <= 0:
        raise ValueError("--train_batch_size must be positive")
    if args.train_num_workers is not None and args.train_num_workers < 0:
        raise ValueError("--train_num_workers must be nonnegative")
    if args.resume and args.init_denoiser:
        raise ValueError("Use only one of --resume and --init_denoiser")
    if getattr(args, "resume_stage_config", None) is not None and not args.resume:
        raise ValueError("--resume_stage_config requires --resume")
    cache_out = getattr(args, "rollout_cache_out", None)
    cache_in = getattr(args, "rollout_cache_in", None)
    if cache_out and cache_in:
        raise ValueError("Use only one of --rollout_cache_out and --rollout_cache_in")
    if cache_out or cache_in:
        if args.num_epochs != 1 or args.resume or args.init_denoiser or getattr(args, "reference_denoiser", None):
            raise ValueError("Rollout caching requires one epoch, original pretrained policy/reference, and no resume/init")
        if getattr(args, "reward_fn", None) != "paper_rendering_reward" or args.lambda_text_reward != 0.0:
            raise ValueError("Rollout caching is restricted to the four-RGB paper reward without evaluator reward")
        if cache_out and os.path.exists(cache_out):
            raise FileExistsError("Preserve the existing initial rollout cache; choose another output path")
    repeats = getattr(args, "rollouts_per_prompt", 1)
    if isinstance(repeats, bool) or not isinstance(repeats, int) or repeats < 1:
        raise ValueError("--rollouts_per_prompt must be a positive integer")
    if args.sample_batches_per_epoch % repeats:
        raise ValueError("--sample_batches_per_epoch must be divisible by --rollouts_per_prompt")
    estimator = getattr(args, "advantage_estimator", "global")
    if estimator not in ("global", "prompt_rloo") or (estimator == "prompt_rloo" and repeats < 2):
        raise ValueError("--advantage_estimator prompt_rloo requires --rollouts_per_prompt >= 2")
    if not isinstance(getattr(args, "optimizer_step_per_rollout", False), bool):
        raise ValueError("--optimizer_step_per_rollout must be a boolean")
    motions_per_step = getattr(args, "optimizer_motions_per_step", 0)
    if isinstance(motions_per_step, bool) or not isinstance(motions_per_step, int) or motions_per_step < 0:
        raise ValueError("--optimizer_motions_per_step must be a nonnegative integer")
    if motions_per_step and getattr(args, "optimizer_step_per_rollout", False):
        raise ValueError("--optimizer_motions_per_step and --optimizer_step_per_rollout are mutually exclusive")
    if motions_per_step and args.train_batch_size is not None and motions_per_step % args.train_batch_size:
        raise ValueError("--optimizer_motions_per_step must be a multiple of --train_batch_size")
    if getattr(args, "motionreward_aux_config", None) is not None and motions_per_step and motions_per_step < 16:
        raise ValueError("MotionReward auxiliary updates require at least 16 independent paper motions per Adam step")
    if not isinstance(getattr(args, "post_update_diagnostics", False), bool):
        raise ValueError("--post_update_diagnostics must be a boolean")
    if getattr(args, "reference_penalty_kind", "sampled_logratio") not in ("sampled_logratio", "analytic_gaussian"):
        raise ValueError("Unknown --reference_penalty_kind")
    return load_resume_stage_spec(args)


def train(ddpo_args):
    import hashlib
    import time
    from mld.ddpo.advantages import estimate_advantages, grouped_rollout_batches, validate_group_conditions
    resume_stage_spec = validate_train_args(ddpo_args)
    pl.seed_everything(ddpo_args.seed, workers=True)
    cfg = load_cfg(ddpo_args)
    train_batch_size = ddpo_args.train_batch_size or cfg.TRAIN.BATCH_SIZE
    motions_per_step = getattr(ddpo_args, "optimizer_motions_per_step", 0)
    if motions_per_step and motions_per_step % train_batch_size:
        raise ValueError("--optimizer_motions_per_step must be a multiple of the effective train_batch_size")
    if cfg.model.condition not in ["text", "text_uncond"]:
        raise ValueError(f"scripts/train_ddpo_text.py expects text/text_uncond config, got {cfg.model.condition}")
    if ddpo_args.pretrained is not None:
        cfg.TRAIN.PRETRAINED = ddpo_args.pretrained

    os.makedirs(ddpo_args.save_dir, exist_ok=True)
    if resume_stage_spec is not None:
        stage_destination = os.path.join(ddpo_args.save_dir, "resolved_resume_stage_config.json")
        with open(stage_destination + ".tmp", "w", encoding="utf-8") as handle:
            json.dump(resume_stage_spec, handle, indent=2, sort_keys=True, allow_nan=False)
        os.replace(stage_destination + ".tmp", stage_destination)
        print({"resume_stage_config": str(Path(ddpo_args.resume_stage_config).resolve()),
               "resume_stage_spec": resume_stage_spec}, flush=True)
    configure_periodic_evaluation(cfg, ddpo_args)
    OmegaConf.save(cfg, os.path.join(ddpo_args.save_dir, "resolved_config.yaml"))
    with open(os.path.join(ddpo_args.save_dir, "reward_run_args.json"), "w", encoding="utf-8") as handle:
        json.dump(vars(ddpo_args), handle, indent=2, sort_keys=True)
    # Freeze @file contents in the experiment: the source JSON may be edited
    # before a later run, while this run must remain independently reviewable.
    resolved_reward_kwargs = load_reward_kwargs(ddpo_args.reward_kwargs)
    with open(os.path.join(ddpo_args.save_dir, "resolved_reward_kwargs.json"), "w", encoding="utf-8") as handle:
        json.dump(resolved_reward_kwargs, handle, indent=2, sort_keys=True)

    device = torch.device(f"cuda:{cfg.DEVICE[0]}" if cfg.ACCELERATOR == "gpu" and torch.cuda.is_available() else "cpu")
    datasets = get_datasets(cfg, phase="train")
    datamodule = datasets[0]
    datamodule.setup("fit")

    if ddpo_args.lambda_text_reward == 0.0 and ddpo_args.eval_freq <= 0:
        disable_t2m_evaluator_for_ddpo()
    model = get_model(cfg, datamodule)
    if cfg.TRAIN.PRETRAINED_VAE and not ddpo_args.skip_pretrained_vae:
        vae_state = torch.load(cfg.TRAIN.PRETRAINED_VAE, map_location="cpu")["state_dict"]
        vae_state = {key.replace("vae.", ""): value for key, value in vae_state.items() if key.startswith("vae.")}
        model.vae.load_state_dict(vae_state, strict=True)
    load_pretrained(model, cfg.TRAIN.PRETRAINED)
    model.to(device)
    freeze_for_ddpo(model)
    if ddpo_args.lambda_text_reward != 0.0 or ddpo_args.eval_freq > 0:
        freeze_module(model.t2m_moveencoder)
        freeze_module(model.t2m_motionencoder)
        freeze_module(model.t2m_textencoder)
    base_denoiser = None
    if ddpo_args.lambda_base_kl != 0.0:
        base_denoiser = copy.deepcopy(model.denoiser)
        if getattr(ddpo_args, "reference_denoiser", None) is not None:
            reference_state = _load_training_file(ddpo_args.reference_denoiser)
            base_denoiser.load_state_dict(reference_state["denoiser"], strict=True)
            del reference_state
        base_denoiser = freeze_module(base_denoiser).to(device)

    optimizer = torch.optim.AdamW(
        model.denoiser.parameters(),
        lr=ddpo_args.learning_rate,
        weight_decay=ddpo_args.adam_weight_decay,
    )
    reward_fn = build_reward_fn(ddpo_args)
    motionreward_aux = None
    alternating_motionreward = False
    if getattr(ddpo_args, "motionreward_aux_config", None) is not None:
        import atexit
        with open(ddpo_args.motionreward_aux_config, encoding="utf-8") as handle:
            auxiliary_options = json.load(handle)
        if auxiliary_options.get("update_mode") == "alternating_adam":
            if base_denoiser is None or getattr(ddpo_args, "reference_denoiser", None) is not None:
                raise ValueError("Alternating MotionReward requires the fixed original pretrained reference and enabled Eq10; do not override reference_denoiser")
            from mld.ddpo.motionreward_alternating import AlternatingMotionRewardAuxiliary
            motionreward_aux = AlternatingMotionRewardAuxiliary(
                ddpo_args.motionreward_aux_config, model, base_denoiser, datamodule=datamodule)
            alternating_motionreward = True
        else:
            from mld.ddpo.motionreward_aux import MotionRewardAuxiliary
            motionreward_aux = MotionRewardAuxiliary(ddpo_args.motionreward_aux_config)
        atexit.register(motionreward_aux.close)
    periodic_evaluator = build_periodic_evaluator(cfg, ddpo_args, device)
    start_epoch, global_step, optimizer_step = 0, 0, 0
    resume_stage_history = []
    if ddpo_args.init_denoiser:
        state = _load_training_file(ddpo_args.init_denoiser)
        model.denoiser.load_state_dict(state["denoiser"], strict=True)
    if ddpo_args.resume:
        start_epoch, global_step, optimizer_step = resume_training(
            ddpo_args.resume, model, optimizer, ddpo_args, cfg.TRAIN.PRETRAINED,
            motionreward_aux=motionreward_aux,
            resume_stage_spec=resume_stage_spec, resume_stage_history=resume_stage_history,
        )
        print({"resumed_from": ddpo_args.resume, "completed_epochs": start_epoch,
               "global_step": global_step, "optimizer_step": optimizer_step})

    if motionreward_aux is not None:
        auxiliary_state = motionreward_aux.state_dict()
        for filename, contents in (
                ("resolved_motionreward_aux_config.json", auxiliary_state["options"]),
                ("resolved_motionreward_worker_config.json", auxiliary_state["worker_options"])):
            destination = os.path.join(ddpo_args.save_dir, filename)
            with open(destination + ".tmp", "w", encoding="utf-8") as handle:
                json.dump(contents, handle, indent=2, sort_keys=True, allow_nan=False)
            os.replace(destination + ".tmp", destination)

    use_cfg = not ddpo_args.no_cfg
    sample_steps = ddpo_args.sample_steps or cfg.model.scheduler.num_inference_timesteps
    repeats = getattr(ddpo_args, "rollouts_per_prompt", 1)
    advantage_estimator = getattr(ddpo_args, "advantage_estimator", "global")
    one_update = getattr(ddpo_args, "optimizer_step_per_rollout", False)
    reference_penalty_kind = getattr(ddpo_args, "reference_penalty_kind", "sampled_logratio")
    post_update_diagnostics = getattr(ddpo_args, "post_update_diagnostics", False)
    cache_in = getattr(ddpo_args, "rollout_cache_in", None)
    cache_out = getattr(ddpo_args, "rollout_cache_out", None)
    cache_enabled = bool(cache_in or cache_out)
    collect_transition_stats = post_update_diagnostics or cache_enabled
    cache_contract = None
    if cache_enabled:
        if start_epoch != 0 or optimizer_step != 0 or global_step != 0 or optimizer.state:
            raise ValueError("Only the zero-update original behavior policy may produce or consume an initial rollout cache")
        digest = hashlib.sha256()
        for name, tensor in sorted(model.denoiser.state_dict().items()):
            value = tensor.detach().cpu().contiguous()
            digest.update(json.dumps([name, str(value.dtype), list(value.shape)]).encode("utf-8"))
            digest.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
        cache_contract = {
            "policy_origin": "original_pretrained", "policy_sha256": digest.hexdigest(),
            "pretrained": os.path.abspath(cfg.TRAIN.PRETRAINED),
            "pretrained_vae": cfg.TRAIN.PRETRAINED_VAE if not ddpo_args.skip_pretrained_vae else None,
            "model_config": OmegaConf.to_container(cfg.model, resolve=True),
            "dataset_config": OmegaConf.to_container(cfg.DATASET, resolve=True),
            "scheduler_config": {key: value for key, value in dict(model.scheduler.config).items() if not key.startswith("_")},
            "guidance_scale": float(model.guidance_scale), "seed": ddpo_args.seed,
            "eta": ddpo_args.eta, "sample_steps": sample_steps, "no_cfg": ddpo_args.no_cfg,
            "no_decode": ddpo_args.no_decode, "logprob_reduction": ddpo_args.logprob_reduction,
            "batch_size": datamodule.dataloader_options.get("batch_size", cfg.TRAIN.BATCH_SIZE),
            "train_num_workers": (ddpo_args.train_num_workers if ddpo_args.train_num_workers is not None
                                  else datamodule.dataloader_options.get("num_workers", 0)),
            "sample_batches_per_epoch": ddpo_args.sample_batches_per_epoch, "rollouts_per_prompt": repeats,
            "reward_fn": ddpo_args.reward_fn, "lambda_text_reward": ddpo_args.lambda_text_reward,
            "reward_kwargs": resolved_reward_kwargs,
        }
        cache_contract = json.loads(json.dumps(cache_contract, sort_keys=True, allow_nan=False))

    def _cache_cpu(value):
        if torch.is_tensor(value):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: _cache_cpu(item) for key, item in value.items()}
        if isinstance(value, list):
            return [_cache_cpu(item) for item in value]
        if isinstance(value, tuple):
            return tuple(_cache_cpu(item) for item in value)
        return copy.deepcopy(value)

    for epoch in range(start_epoch, ddpo_args.num_epochs):
        epoch_started = time.perf_counter()
        model.eval()
        paper_rollouts_reused = bool(cache_in)
        cached_collection_timing = None
        if paper_rollouts_reused:
            # Fresh sampling normally initializes this scheduler state. Replay
            # still needs the same step count to evaluate transition densities.
            model.scheduler.set_timesteps(sample_steps)
            cached = _load_training_file(cache_in)
            if cached.get("format_version") != 1 or cached.get("optimizer_step") != 0 or cached.get("epoch") != 0:
                raise ValueError("Cache must originate from an original-policy zero-update collection")
            if cached.get("sampling_contract") != cache_contract:
                raise ValueError("Initial rollout cache sampling contract differs from this candidate")
            cached_samples = cached["samples"]
            required = {"rewards", "lengths", "cond_embeds", "timesteps", "latents", "next_latents", "log_probs",
                        "condition_group_ids", "reference_motion", "old_transition_means", "old_transition_stds"}
            if not required.issubset(cached_samples) or any(not torch.is_tensor(value) for value in cached_samples.values()):
                raise ValueError("Initial rollout cache lacks complete sampled tensor rows")
            count = len(cached_samples["lengths"])
            trajectory_group_ids = list(cached["trajectory_group_ids"])
            condition_keys = list(cached["condition_keys"])
            rollout_audit = copy.deepcopy(cached["rollout_audit"])
            if any(len(value) != count for value in cached_samples.values()) or len(trajectory_group_ids) != count or len(condition_keys) != count or sum(len(row["reward"]) for row in rollout_audit) != count:
                raise ValueError("Initial rollout cache row/group/audit counts differ")
            if len(rollout_audit) != ddpo_args.sample_batches_per_epoch or cached_samples["condition_group_ids"].tolist() != trajectory_group_ids:
                raise ValueError("Initial rollout cache batch/group identity differs")
            samples = {key: value.to(device) for key, value in cached_samples.items()}
            reward_metrics = defaultdict(list, copy.deepcopy(cached["reward_metrics"]))
            cached_collection_timing = copy.deepcopy(cached["collection_timing"])
            warm_metadata = {"paper_rollouts_reused": True, "cache_path": os.path.abspath(cache_in),
                             "source_warm_metadata": cached["warm_metadata"]}
            warm_seconds, sample_seconds, reward_seconds = 0.0, 0.0, 0.0
            restore_rng_state(cached["rng_state_after_collection"])
        else:
            data_iter = epoch_data_iterator(datamodule, ddpo_args, epoch)
            model.eval()
            samples = []
            reward_metrics = defaultdict(list)
            # Collect this round's CPU batches first, so a frozen video prior can
            # encode every new text in one offload cycle before scoring any video.
            rollout_plan = grouped_rollout_batches(data_iter, ddpo_args.sample_batches_per_epoch, repeats)
            rollout_batches = [entry[0] for entry in rollout_plan]
            if motionreward_aux is not None or cache_enabled:
                reference_motion_frames = max(batch["motion"].shape[1] for batch in rollout_batches)
            warm_started = time.perf_counter()
            warm_texts = getattr(reward_fn, "warm_texts", None)
            warm_metadata = (warm_texts([text for batch in rollout_batches for text in batch["text"]])
                             if callable(warm_texts) else {})
            warm_seconds = time.perf_counter() - warm_started
            sample_seconds, reward_seconds = 0.0, 0.0
            rollout_audit = []
            trajectory_group_ids, condition_keys = [], []
            sampled_tensor_batches = []
            for batch_index in tqdm(range(len(rollout_batches)), desc=f"epoch {epoch} sample"):
                _, group_ids, replica_index = rollout_plan[batch_index]
                batch = move_batch_to_device(rollout_batches[batch_index], device)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                sample_started = time.perf_counter()
                sample = sample_text_with_logprob(
                    model,
                    batch,
                    num_inference_steps=sample_steps,
                    eta=ddpo_args.eta,
                    use_cfg=use_cfg,
                    decode=not ddpo_args.no_decode,
                    logprob_reduction=ddpo_args.logprob_reduction,
                    **({"collect_transition_stats": True} if collect_transition_stats else {}),
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                sample_seconds += time.perf_counter() - sample_started
                stochastic_mask = sample["stochastic_mask"]
                if not stochastic_mask.any():
                    raise ValueError("Sampling schedule has no positive-variance DDPO transitions")
                reward_started = time.perf_counter()
                # Derive video probes from stable, pre-shuffle trajectory context;
                # asynchronous CPU completion never determines reward randomness.
                sample["reward_context"] = {"epoch": epoch, "batch_index": batch_index}
                try:
                    rewards, reward_meta = reward_fn(model, batch, sample)
                except Exception as error:
                    # Preserve the actual failed observation; never replace a
                    # missing detector/prior result with a fabricated reward.
                    failure_dir = os.path.join(ddpo_args.save_dir, "failures",
                                               f"epoch={epoch + 1}_batch={batch_index}")
                    os.makedirs(failure_dir, exist_ok=True)
                    for key in ("joints", "lengths"):
                        value = sample.get(key)
                        if torch.is_tensor(value):
                            np.save(os.path.join(failure_dir, key + ".npy"),
                                    value.detach().cpu().numpy(), allow_pickle=False)
                    with open(os.path.join(failure_dir, "observation.json"), "w", encoding="utf-8") as handle:
                        json.dump({"epoch": epoch, "batch_index": batch_index,
                                   "text": list(batch["text"]), "error_type": type(error).__name__,
                                   "error": str(error), "render": sample.get("paper_render_metadata")},
                                  handle, indent=2, default=str)
                    raise
                if ddpo_args.lambda_text_reward != 0.0:
                    text_rewards = t2m_text_alignment_reward(model, datamodule, batch, sample)
                    rewards = rewards + ddpo_args.lambda_text_reward * text_rewards
                    reward_meta["text_alignment_reward"] = text_rewards.detach()
                rewards = torch.as_tensor(rewards, device=device, dtype=torch.float32)
                if rewards.shape != sample["lengths"].shape or not torch.isfinite(rewards).all():
                    raise ValueError("Reward must return one finite scalar per trajectory")
                audit_row = {"batch_index": batch_index, "text": list(batch["text"]),
                             "length": sample["lengths"].detach().cpu().tolist(),
                             "reward": rewards.detach().cpu().tolist(), "components": {},
                             "condition_group_ids": [f"epoch={epoch}/condition={value}" for value in group_ids],
                             "rollout_replica_index": replica_index}
                if len(group_ids) != len(audit_row["text"]) or len(group_ids) != len(audit_row["length"]):
                    raise ValueError("Rollout changed the number of condition instances")
                trajectory_group_ids.extend(group_ids)
                condition_keys.extend(zip(audit_row["text"], audit_row["length"]))
                if "paper_video_probe_records" in sample:
                    audit_row["video_probes"] = sample["paper_video_probe_records"]
                for key, value in reward_meta.items():
                    if torch.is_tensor(value):
                        reward_metrics[key].append(float(value.float().mean().detach().cpu()))
                        audit_row["components"][key] = value.detach().cpu().tolist()
                    elif isinstance(value, (float, int)):
                        reward_metrics[key].append(float(value))
                        audit_row["components"][key] = value
                rollout_audit.append(audit_row)
                reward_seconds += time.perf_counter() - reward_started
                del reward_meta
                entry = {
                    "lengths": sample["lengths"].detach(),
                    "cond_embeds": sample["cond_embeds"].detach(),
                    "timesteps": sample["timesteps"][:, stochastic_mask].detach(),
                    "latents": sample["latents"][:, :-1][:, stochastic_mask].detach(),
                    "next_latents": sample["latents"][:, 1:][:, stochastic_mask].detach(),
                    "log_probs": sample["log_probs"][:, stochastic_mask].detach(),
                    "rewards": rewards.detach(),
                    "condition_group_ids": torch.as_tensor(group_ids, device=device, dtype=torch.long),
                }
                if sample["uncond_embeds"] is not None:
                    entry["uncond_embeds"] = sample["uncond_embeds"].detach()
                if motionreward_aux is not None or cache_enabled:
                    # Existing MotionReward M2M requires the true paired training
                    # motion. Padding only makes different rollout batches stack;
                    # actual valid lengths and condition IDs remain unchanged.
                    reference_motion = batch["motion"].detach()
                    entry["reference_motion"] = torch.nn.functional.pad(reference_motion,
                        (0, 0, 0, reference_motion_frames - reference_motion.shape[1]))
                if collect_transition_stats:
                    for source, target in (("transition_means", "old_transition_means"),
                                           ("transition_stds", "old_transition_stds")):
                        if source not in sample:
                            raise ValueError("Sampling did not return requested transition statistics: " + source)
                        entry[target] = sample[source][:, stochastic_mask].detach()
                samples.append(entry)
                if cache_enabled:
                    sampled_tensor_batches.append(_cache_cpu({key: value for key, value in sample.items()
                        if torch.is_tensor(value) and not key.startswith("paper_") and key != "video"}))

        condition_groups = validate_group_conditions(trajectory_group_ids, condition_keys, repeats)
        condition_text_by_id = {group_id: condition_keys[indices[0]][0]
                                for group_id, indices in condition_groups.items()}
        rollout_digest = hashlib.sha256(json.dumps(
            [{"text": row["text"], "length": row["length"]} for row in rollout_audit],
            sort_keys=True).encode()).hexdigest()
        audit_path = os.path.join(ddpo_args.save_dir, f"rollouts_epoch={epoch + 1}.json")
        with open(audit_path + ".tmp", "w", encoding="utf-8") as handle:
            json.dump({"epoch": epoch, "status": "old_policy_rollout_complete",
                       "trajectory_count": sum(len(row["reward"]) for row in rollout_audit),
                       "paper_rollouts_reused": paper_rollouts_reused,
                       "fresh_paper_motions_this_round": 0 if paper_rollouts_reused else sum(len(row["reward"]) for row in rollout_audit),
                       "cached_collection_timing": cached_collection_timing,
                       "rollouts_per_prompt": repeats, "advantage_estimator": advantage_estimator,
                       "condition_groups": [{"id": f"epoch={epoch}/condition={group_id}",
                                             "text": condition_keys[indices[0]][0], "length": condition_keys[indices[0]][1],
                                             "trajectory_count": len(indices)} for group_id, indices in condition_groups.items()],
                       "text_length_sha256": rollout_digest, "warm_metadata": warm_metadata,
                       "warm_seconds": warm_seconds, "sample_seconds": sample_seconds,
                       "reward_seconds": reward_seconds, "batches": rollout_audit},
                      handle, sort_keys=True, allow_nan=False)
        os.replace(audit_path + ".tmp", audit_path)
        if not paper_rollouts_reused:
            del rollout_batches, rollout_plan
            samples = {key: torch.cat([sample[key] for sample in samples], dim=0) for key in samples[0]}
        if cache_out:
            cached = _cache_cpu({"format_version": 1, "epoch": 0, "optimizer_step": 0,
                "sampling_contract": cache_contract, "samples": samples,
                "sampled_tensor_batches": sampled_tensor_batches,
                "trajectory_group_ids": trajectory_group_ids, "condition_keys": condition_keys,
                "rollout_audit": rollout_audit, "reward_metrics": dict(reward_metrics),
                "warm_metadata": warm_metadata,
                "collection_timing": {"warm_seconds": warm_seconds, "sample_seconds": sample_seconds,
                                      "reward_seconds": reward_seconds},
                "rng_state_after_collection": capture_rng_state(device)})
            cache_path = os.path.abspath(cache_out)
            os.makedirs(os.path.dirname(cache_path), exist_ok=True)
            if os.path.exists(cache_path):
                raise FileExistsError("Initial rollout cache already exists")
            torch.save(cached, cache_path + ".tmp")
            os.replace(cache_path + ".tmp", cache_path)
            del cached
        rewards_np = samples["rewards"].detach().cpu().numpy()
        advantages = estimate_advantages(rewards_np, advantage_estimator,
                                        trajectory_group_ids, condition_keys, repeats)
        samples["advantages"] = torch.as_tensor(advantages, device=device, dtype=torch.float32)
        del samples["rewards"]

        total_batch_size, num_timesteps = samples["timesteps"].shape
        if total_batch_size < 2:
            raise ValueError("Rollout needs at least two trajectories to standardize advantages")
        if motionreward_aux is not None:
            if total_batch_size < 16 or (motions_per_step and 0 < total_batch_size % motions_per_step < 16):
                raise ValueError("Every auxiliary Adam step, including the final motion group, needs >=16 paper motions")
        num_train_timesteps = max(1, int(num_timesteps * ddpo_args.timestep_fraction))
        perm = torch.randperm(total_batch_size, device=device)
        samples = {key: value[perm] for key, value in samples.items()}

        for inner_epoch in range(ddpo_args.num_inner_epochs):
            inner_optimizer_start = optimizer_step
            perms = torch.stack([torch.randperm(num_timesteps, device=device) for _ in range(total_batch_size)])
            time_keys = ["timesteps", "latents", "next_latents", "log_probs"]
            if post_update_diagnostics:
                time_keys.extend(["old_transition_means", "old_transition_stds"])
            for key in time_keys:
                samples[key] = samples[key][torch.arange(total_batch_size, device=device)[:, None], perms]

            info = defaultdict(list)
            optimizer.zero_grad()
            num_minibatches = int(np.ceil(total_batch_size / train_batch_size))
            total_transition_steps = num_minibatches * num_train_timesteps
            accumulation_steps = (total_transition_steps if one_update else
                                  (motions_per_step // train_batch_size) * num_train_timesteps if motions_per_step else
                                  ddpo_args.gradient_accumulation_steps)
            transition_step = 0
            update_motions, update_conditions = set(), set()
            for minibatch_idx in tqdm(range(num_minibatches), desc=f"epoch {epoch}.{inner_epoch} train"):
                start = minibatch_idx * train_batch_size
                end = min(start + train_batch_size, total_batch_size)
                sample = {key: value[start:end] for key, value in samples.items()}
                lengths = sample["lengths"].detach().cpu().tolist()
                cond_embeds = sample["cond_embeds"]
                uncond_embeds = sample.get("uncond_embeds")
                minibatch_group_ids = sample["condition_group_ids"].detach().cpu().tolist()

                for timestep_idx in range(num_train_timesteps):
                    latents_t = sample["latents"][:, timestep_idx]
                    timesteps_t = sample["timesteps"][:, timestep_idx]
                    next_latents_t = sample["next_latents"][:, timestep_idx]
                    noise_pred = predict_noise_text(
                        model,
                        latents_t,
                        timesteps_t,
                        cond_embeds,
                        uncond_embeds,
                        lengths,
                        use_cfg=use_cfg,
                    )
                    _, log_prob, current_transition = ddim_step_with_logprob(
                        model.scheduler,
                        noise_pred,
                        timesteps_t,
                        latents_t,
                        eta=ddpo_args.eta,
                        prev_sample=next_latents_t,
                        logprob_reduction=ddpo_args.logprob_reduction,
                        return_stats=True,
                    )

                    base_kl = log_prob.new_tensor(0.0)
                    reference_loss = base_kl
                    if base_denoiser is not None:
                        with torch.no_grad():
                            base_noise_pred = predict_noise_text(
                                model,
                                latents_t,
                                timesteps_t,
                                cond_embeds,
                                uncond_embeds,
                                lengths,
                                use_cfg=use_cfg,
                                denoiser=base_denoiser,
                            )
                            _, base_log_prob, reference_transition = ddim_step_with_logprob(
                                model.scheduler,
                                base_noise_pred,
                                timesteps_t,
                                latents_t,
                                eta=ddpo_args.eta,
                                prev_sample=next_latents_t,
                                logprob_reduction=ddpo_args.logprob_reduction,
                                return_stats=True,
                            )
                        base_kl = 0.5 * ((log_prob - base_log_prob) ** 2).mean()
                        # Exact joint Gaussian KL is action-independent. Keep
                        # the paper's sampled logratio surrogate as a separate
                        # metric and as the default regularizer.
                        current_mean = current_transition["mean"].float()
                        reference_mean = reference_transition["mean"].float()
                        transition_std = current_transition["std"].float()
                        if not (transition_std > 0).all():
                            raise ValueError("Reference KL received a deterministic transition")
                        analytic_kl = .5 * ((current_mean-reference_mean)/transition_std).square()
                        analytic_kl = analytic_kl.flatten(1).sum(1).mean()
                        reference_loss = analytic_kl if reference_penalty_kind == "analytic_gaussian" else base_kl

                    advantages_t = torch.clamp(sample["advantages"], -ddpo_args.adv_clip_max, ddpo_args.adv_clip_max)
                    ratio = torch.exp(log_prob - sample["log_probs"][:, timestep_idx])
                    unclipped_loss = -advantages_t * ratio
                    clipped_loss = -advantages_t * torch.clamp(ratio, 1.0 - ddpo_args.clip_range, 1.0 + ddpo_args.clip_range)
                    policy_loss = torch.maximum(unclipped_loss, clipped_loss).mean()
                    loss = policy_loss + ddpo_args.lambda_base_kl * reference_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Non-finite DDPO loss; policy update aborted")
                    group_start = (transition_step // accumulation_steps) * accumulation_steps
                    group_size = min(accumulation_steps, total_transition_steps - group_start)
                    # A complete rollout update averages motions uniformly,
                    # including a final partial minibatch. Legacy accumulation
                    # retains its original transition-call averaging exactly.
                    if one_update:
                        (loss * ((end - start) / (total_batch_size * num_train_timesteps))).backward()
                    elif motions_per_step:
                        motion_group_start = (start // motions_per_step) * motions_per_step
                        motion_group_size = min(motions_per_step, total_batch_size - motion_group_start)
                        (loss * ((end - start) / (motion_group_size * num_train_timesteps))).backward()
                    else:
                        (loss / group_size).backward()
                    update_motions.update(range(start, end))
                    update_conditions.update(minibatch_group_ids)

                    info["loss"].append(loss.detach())
                    info["policy_loss"].append(policy_loss.detach())
                    if base_denoiser is not None:
                        info["base_kl"].append(base_kl.detach())
                        info["base_analytic_kl"].append(analytic_kl.detach())
                        info["reference_loss"].append(reference_loss.detach())
                    info["approx_kl"].append(0.5 * ((log_prob - sample["log_probs"][:, timestep_idx]) ** 2).mean().detach())
                    info["clipfrac"].append((torch.abs(ratio - 1.0) > ddpo_args.clip_range).float().mean().detach())
                    info["ratio_mean"].append(ratio.mean().detach())
                    info["ratio_std"].append(ratio.std(unbiased=False).detach())

                    transition_step += 1
                    should_step = (transition_step % accumulation_steps == 0
                                   or transition_step == total_transition_steps)
                    if motions_per_step:
                        should_step = (timestep_idx == num_train_timesteps - 1 and
                                       (end % motions_per_step == 0 or end == total_batch_size))
                    if should_step:
                        if motionreward_aux is not None and len(update_motions) < 16:
                            raise ValueError("MotionReward auxiliary update received fewer than 16 independent paper motions")
                        if motionreward_aux is not None and not alternating_motionreward:
                            auxiliary_indices = torch.as_tensor(sorted(update_motions), device=device, dtype=torch.long)
                            auxiliary_samples = {key: value.index_select(0, auxiliary_indices) for key, value in samples.items()}
                            auxiliary_group_ids = auxiliary_samples["condition_group_ids"].detach().cpu().tolist()
                            auxiliary_texts = [condition_text_by_id[group_id] for group_id in auxiliary_group_ids]
                            auxiliary_lengths = auxiliary_samples["lengths"].detach().cpu().tolist()
                            auxiliary_metrics = motionreward_aux.combine_gradients(
                                model, auxiliary_samples, auxiliary_texts, auxiliary_lengths)
                            if not isinstance(auxiliary_metrics, dict) or any(
                                    not isinstance(key, str) or not isinstance(value, (float, int)) or not np.isfinite(value)
                                    for key, value in auxiliary_metrics.items()):
                                raise ValueError("MotionReward auxiliary metrics must be named finite scalars")
                            for key, value in auxiliary_metrics.items():
                                metric_key = key if key.startswith("mr_aux_") else "mr_aux_" + key
                                info[metric_key].append(log_prob.new_tensor(float(value)))
                            del auxiliary_samples
                        grad_norm = torch.nn.utils.clip_grad_norm_(model.denoiser.parameters(), ddpo_args.max_grad_norm)
                        if not torch.isfinite(grad_norm):
                            raise FloatingPointError("Non-finite DDPO gradient; policy update aborted")
                        info["gradient_norm"].append(grad_norm.detach())
                        info["optimizer_independent_motions_mean"].append(log_prob.new_tensor(float(len(update_motions))))
                        info["optimizer_condition_instances_mean"].append(log_prob.new_tensor(float(len(update_conditions))))
                        optimizer.step()
                        optimizer.zero_grad()
                        update_motions.clear()
                        update_conditions.clear()
                        optimizer_step += 1
                    global_step += 1

            if alternating_motionreward and inner_epoch == ddpo_args.num_inner_epochs - 1:
                # Finish every paper inner/minibatch update before the one
                # independent MR round. Texts follow the current motion order,
                # not the original rollout order or the shuffled timesteps.
                auxiliary_group_ids = samples["condition_group_ids"].detach().cpu().tolist()
                auxiliary_texts = [condition_text_by_id[group_id] for group_id in auxiliary_group_ids]
                auxiliary_lengths = samples["lengths"].detach().cpu().tolist()
                auxiliary_metrics = motionreward_aux.run_round(
                    model, samples, auxiliary_texts, auxiliary_lengths)
                if not isinstance(auxiliary_metrics, dict) or any(
                        not isinstance(key, str) or not isinstance(value, (float, int)) or not np.isfinite(value)
                        for key, value in auxiliary_metrics.items()):
                    raise ValueError("Alternating MotionReward metrics must be named finite scalars")
                for key, value in auxiliary_metrics.items():
                    metric_key = key if key.startswith("mr_aux_") else "mr_aux_" + key
                    info[metric_key].append(log_prob.new_tensor(float(value)))

            probe_metrics = {}
            if post_update_diagnostics:
                from mld.ddpo.update_diagnostics import evaluate_update_probe
                probe_metrics = evaluate_update_probe(
                    model, samples, base_denoiser, num_train_timesteps,
                    train_batch_size, ddpo_args.eta, use_cfg=use_cfg)
                if not isinstance(probe_metrics, dict) or any(
                        not isinstance(value, (float, int)) or not np.isfinite(value)
                        for value in probe_metrics.values()):
                    raise ValueError("Post-update diagnostic must return finite scalar metrics")
            epoch_metrics = {
                "epoch": epoch,
                "inner_epoch": inner_epoch,
                "reward_mean": float(rewards_np.mean()),
                "reward_std": float(rewards_np.std()),
                **{key: float(np.mean(value)) for key, value in reward_metrics.items()},
                **{key: float(torch.stack(value).mean().cpu()) for key, value in info.items()},
                "optimizer_step": optimizer_step,
                "optimizer_steps_this_inner_epoch": optimizer_step - inner_optimizer_start,
                "effective_learning_rate": optimizer.param_groups[0]["lr"],
                "stochastic_timesteps": num_timesteps,
                "optimized_timesteps": num_train_timesteps,
                "rollout_trajectories": total_batch_size,
                "paper_rollouts_reused": paper_rollouts_reused,
                "fresh_paper_motions_this_round": 0 if paper_rollouts_reused else total_batch_size,
                "rollout_condition_instances": len(condition_groups),
                "rollouts_per_prompt": repeats,
                "advantage_estimator": advantage_estimator,
                "optimizer_step_per_rollout": one_update,
                "optimizer_motions_per_step": motions_per_step,
                "motionreward_aux_enabled": motionreward_aux is not None,
                "motionreward_aux_min_paper_motions": 16 if motionreward_aux is not None else 0,
                "reference_penalty_kind": reference_penalty_kind,
                "post_update_diagnostics": post_update_diagnostics,
                "effective_gradient_accumulation_steps": accumulation_steps,
                "optimizer_independent_motions_min": float(torch.stack(info["optimizer_independent_motions_mean"]).min().cpu()),
                "optimizer_independent_motions_max": float(torch.stack(info["optimizer_independent_motions_mean"]).max().cpu()),
                "prompt_warm_seconds": warm_seconds,
                "sampling_seconds": sample_seconds,
                "reward_seconds": reward_seconds,
                "elapsed_epoch_seconds": time.perf_counter() - epoch_started,
                "policy_peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                                if device.type == "cuda" else 0),
                **probe_metrics,
            }
            print(epoch_metrics)
            with open(os.path.join(ddpo_args.save_dir, "train_metrics.jsonl"), "a", encoding="utf-8") as handle:
                handle.write(json.dumps(epoch_metrics, sort_keys=True) + "\n")

        if periodic_evaluator is not None and (epoch + 1) % ddpo_args.eval_freq == 0:
            run_periodic_evaluation(
                periodic_evaluator,
                model,
                datamodule,
                cfg,
                ddpo_args,
                epoch,
            )
        # Save after evaluation because it can consume RNG state. Always retain
        # the last epoch, including short smoke runs with save_freq > num_epochs.
        if (epoch + 1) % ddpo_args.save_freq == 0 or epoch + 1 == ddpo_args.num_epochs:
            ckpt_path = os.path.join(ddpo_args.save_dir, f"ddpo_epoch={epoch + 1}.pt")
            save_training_checkpoint(ckpt_path, model, optimizer, cfg, ddpo_args,
                                     epoch + 1, global_step, optimizer_step,
                                     resolved_reward_kwargs=resolved_reward_kwargs,
                                     motionreward_aux_state=motionreward_aux.state_dict() if motionreward_aux is not None else None,
                                     resume_stage_history=resume_stage_history)

    if motionreward_aux is not None:
        motionreward_aux.close()


def main():
    ddpo_args = parse_ddpo_args()
    if (ddpo_args.policy_cuda_visible_devices is not None and
            os.environ.get("CUDA_VISIBLE_DEVICES") != str(ddpo_args.policy_cuda_visible_devices)):
        raise RuntimeError("CUDA visibility differs from bootstrap configuration; set CUDA_VISIBLE_DEVICES before starting Python and restart the process")
    log_file = ddpo_args.log_file or default_log_path(ddpo_args.save_dir)
    with tee_stdout_stderr(log_file):
        if _BOOTSTRAP_VISIBILITY is not None:
            print({"cuda_visibility_bootstrap":_BOOTSTRAP_VISIBILITY}, flush=True)
        if _BOOTSTRAP_CUDA_COMPAT and _BOOTSTRAP_CUDA_COMPAT["applied"]:
            print({"cuda_count_compatibility":_BOOTSTRAP_CUDA_COMPAT}, flush=True)
        cuda_compat = ensure_uuid_cuda_device_count()
        if cuda_compat["applied"]:
            print({"cuda_count_compatibility": cuda_compat}, flush=True)
        train(ddpo_args)


if __name__ == "__main__":
    main()
