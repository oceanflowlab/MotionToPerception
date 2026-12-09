"""Independent video naturalness evaluation with the official Wan2.1 prior.

This implements a named substitute, not the paper's unidentified Wan3.1 metric.
It scores native flow-velocity prediction error (lower is better), using an
empty text condition, posterior mode and the checkpoint's latent mean/std.

References (official implementations, checked 2026-12-01):
  https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/wan/pipeline_wan_video2video.py
  https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/pipelines/wan/pipeline_wan.py
  https://github.com/huggingface/diffusers/blob/v0.39.0/src/diffusers/schedulers/scheduling_flow_match_euler_discrete.py
  https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B-Diffusers

For linear flow corruption h_sigma=(1-sigma)h_0+sigma*noise, the native vector
field dh_sigma/dsigma is noise-h_0. This is inferred from the official flow
scheduler's state equation, rather than substituting an epsilon target.
"""
import gc
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from .viclip_evaluator import canonical_rgb_batch

WAN_MODEL_ID = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
WAN_METRIC_NAME = "Vid-Nat-Wan2.1-1.3B-flow-MSE"


def _torch_dtype(value):
    if isinstance(value, torch.dtype):
        return value
    aliases = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}
    name = aliases.get(value, value)
    if name not in {"float32", "float16", "bfloat16"}:
        raise ValueError("dtype must be float32, float16 or bfloat16")
    return getattr(torch, name)


def _freeze(module, device, dtype=None):
    # Native from_pretrained loaders already honor protected FP32 submodules.
    # A blanket dtype cast here would destroy that mixed-precision contract.
    if dtype is None:
        module.to(device=device)
    else:
        module.to(device=device, dtype=dtype)
    module.eval()
    module.requires_grad_(False)
    return module


def normalize_wan_latents(latents, vae_config):
    """Normalize posterior modes exactly as the native Wan video2video path."""
    z = latents.float()
    mean = torch.as_tensor(vae_config.latents_mean, device=z.device, dtype=torch.float32)
    std = torch.as_tensor(vae_config.latents_std, device=z.device, dtype=torch.float32)
    if len(mean) != z.shape[1] or len(std) != z.shape[1] or (std <= 0).any():
        raise ValueError("Wan checkpoint latent statistics do not match the encoded channels")
    return (z - mean.view(1, -1, 1, 1, 1)) / std.view(1, -1, 1, 1, 1)


def flow_corruption_and_target(clean, noise, sigma):
    """Native flow-matching observation and velocity target, in float32."""
    clean, noise = clean.float(), noise.float()
    return (1 - sigma) * clean + sigma * noise, noise - clean


def prepare_wan_video(video, source_fps=2.0, target_fps=2.0, height=480, width=832,
                      num_frames=None, max_frames=81, pad_value=1.0):
    """Convert one [3,T,H,W] RGB clip to a letterboxed [-1,1] Wan observation.

    Temporal sampling preserves elapsed time. Only the final frame is repeated
    to meet Wan's 4k+1 constraint. Explicit num_frames/max_frames can truncate
    long clips; no uniform time compression is performed.
    """
    video = torch.as_tensor(video).detach().cpu()
    if video.ndim != 4 or video.shape[0] != 3 or min(video.shape[1:]) < 1:
        raise ValueError("video must have shape [3, T, H, W]")
    if video.dtype == torch.uint8:
        video = video.float() / 255
    else:
        video = video.float()
    if not torch.isfinite(video).all() or video.min() < -1e-5 or video.max() > 1 + 1e-5:
        raise ValueError("RGB observations must be finite and in [0,1]")
    if source_fps <= 0 or target_fps <= 0:
        raise ValueError("source_fps and target_fps must be positive")
    if height <= 0 or width <= 0 or height % 16 or width % 16:
        raise ValueError("Wan observation height and width must be positive multiples of 16")
    if max_frames < 1 or (max_frames - 1) % 4:
        raise ValueError("max_frames must be 4k+1")
    if num_frames is not None and (num_frames < 1 or (num_frames - 1) % 4):
        raise ValueError("num_frames must be 4k+1")

    count = max(1, math.ceil(video.shape[1] * target_fps / source_fps))
    indices = (torch.arange(count, dtype=torch.float64) * source_fps / target_fps).floor().long()
    indices = indices.clamp(max=video.shape[1] - 1)
    video = video[:, indices]
    limit = min(num_frames if num_frames is not None else max_frames, max_frames)
    video = video[:, :limit]
    target_count = num_frames if num_frames is not None else 4 * math.ceil((video.shape[1] - 1) / 4) + 1
    target_count = min(target_count, max_frames)
    if target_count > video.shape[1]:
        video = torch.cat([video, video[:, -1:].expand(-1, target_count - video.shape[1], -1, -1)], dim=1)

    frames = video.permute(1, 0, 2, 3)
    ratio = min(height / frames.shape[-2], width / frames.shape[-1])
    resized_h = min(height, max(1, round(frames.shape[-2] * ratio)))
    resized_w = min(width, max(1, round(frames.shape[-1] * ratio)))
    frames = F.interpolate(frames, size=(resized_h, resized_w), mode="bilinear", align_corners=False)
    top, left = (height - resized_h) // 2, (width - resized_w) // 2
    canvas = frames.new_full((frames.shape[0], 3, height, width), pad_value)
    canvas[:, :, top:top + resized_h, left:left + resized_w] = frames
    return canvas.permute(1, 0, 2, 3).unsqueeze(0).contiguous().clamp(0, 1) * 2 - 1


class WanVideoNaturalness:
    """Frozen Wan2.1 prior, loaded lazily on the first scoring request.

    Pass local official Diffusers weights via model_path. Transformer, text and
    VAE placement are independent; e.g. device='cuda:5', text_device='cpu',
    vae_device='cpu'. The VAE defaults to float32 as in official examples.
    """
    def __init__(self, model_path=WAN_MODEL_ID, model_id=WAN_MODEL_ID,
                 device="cuda:0", text_device="cpu", vae_device="cpu",
                 dtype="bfloat16", vae_dtype="float32", text_dtype=None,
                 timesteps=(500,), num_noise_samples=1, seed=42,
                 target_fps=2.0, height=480, width=832, num_frames=None,
                 max_frames=81, max_sequence_length=512, local_files_only=True,
                 revision=None, enable_vae_tiling=True, release_text_encoder=True,
                 _components=None):
        if model_id != WAN_MODEL_ID:
            raise ValueError(f"This adapter supports only {WAN_MODEL_ID}; do not label it Wan3.1")
        self.model_path, self.model_id = str(model_path), model_id
        self.device, self.text_device, self.vae_device = map(torch.device, (device, text_device, vae_device))
        from mld.utils.cuda import ensure_uuid_cuda_device_count
        self.cuda_count_compatibility = (ensure_uuid_cuda_device_count(torch)
            if any(item.type == "cuda" for item in (self.device,self.text_device,self.vae_device))
            else {"applied":False,"reason":"cpu_evaluator"})
        self.dtype, self.vae_dtype = _torch_dtype(dtype), _torch_dtype(vae_dtype)
        self.text_dtype = _torch_dtype(text_dtype) if text_dtype is not None else self.dtype
        self.timesteps = tuple(float(t) for t in timesteps)
        if not self.timesteps or num_noise_samples < 1:
            raise ValueError("Provide at least one timestep and noise sample")
        self.num_noise_samples, self.seed = int(num_noise_samples), int(seed)
        self.target_fps, self.height, self.width = target_fps, height, width
        self.num_frames, self.max_frames = num_frames, max_frames
        self.max_sequence_length = max_sequence_length
        self.local_files_only, self.revision = local_files_only, revision
        self.enable_vae_tiling, self.release_text_encoder = enable_vae_tiling, release_text_encoder
        self._components, self._loaded = _components, False

    @torch.no_grad()
    def _load(self):
        if self._loaded:
            return
        if self._components is None:
            from diffusers import AutoencoderKLWan, WanTransformer3DModel, UniPCMultistepScheduler
            from transformers import AutoTokenizer, UMT5EncoderModel
            common = {"local_files_only": self.local_files_only}
            if self.revision is not None:
                common["revision"] = self.revision
            self.vae = AutoencoderKLWan.from_pretrained(self.model_path, subfolder="vae",
                                                        torch_dtype=self.vae_dtype, **common)
            self.transformer = WanTransformer3DModel.from_pretrained(
                self.model_path, subfolder="transformer", torch_dtype=self.dtype, **common)
            tokenizer = AutoTokenizer.from_pretrained(self.model_path, subfolder="tokenizer", **common)
            text_encoder = UMT5EncoderModel.from_pretrained(
                self.model_path, subfolder="text_encoder", torch_dtype=self.text_dtype, **common)
            schedule = UniPCMultistepScheduler.from_pretrained(self.model_path, subfolder="scheduler", **common)
            if getattr(schedule.config, "prediction_type", None) != "flow_prediction":
                raise ValueError("Wan checkpoint scheduler must declare prediction_type=flow_prediction")
            self.num_train_timesteps = int(schedule.config.num_train_timesteps)
        else:
            self.vae = self._components["vae"]
            self.transformer = self._components["transformer"]
            tokenizer, text_encoder = self._components["tokenizer"], self._components["text_encoder"]
            self.num_train_timesteps = int(self._components.get("num_train_timesteps", 1000))
        if any(t <= 0 or t > self.num_train_timesteps for t in self.timesteps):
            raise ValueError("Wan timesteps must be in (0, num_train_timesteps]")
        injected = self._components is not None
        _freeze(self.vae, self.vae_device, self.vae_dtype if injected else None)
        _freeze(self.transformer, self.device, self.dtype if injected else None)
        _freeze(text_encoder, self.text_device, self.text_dtype if injected else None)
        self.parameter_dtype_numel = {}
        for component, module in (("vae", self.vae), ("transformer", self.transformer), ("text_encoder", text_encoder)):
            if callable(getattr(module, "named_parameters", None)):
                counts = {}
                for _, parameter in module.named_parameters():
                    key = str(parameter.dtype)
                    counts[key] = counts.get(key, 0) + int(parameter.numel())
                self.parameter_dtype_numel[component] = counts
        if self.enable_vae_tiling and hasattr(self.vae, "enable_tiling"):
            self.vae.enable_tiling()
        if hasattr(self.vae, "enable_slicing"):
            self.vae.enable_slicing()

        # Only valid T5 token outputs are retained by native Wan; encoding the
        # empty prompt at its real length avoids computing 511 masked tokens on
        # CPU. Then pad the embedding with zeros to the native context length.
        tokens = tokenizer([""], padding=True, max_length=self.max_sequence_length,
                           truncation=True, add_special_tokens=True,
                           return_attention_mask=True, return_tensors="pt")
        mask = tokens.attention_mask.to(self.text_device)
        encoded = text_encoder(tokens.input_ids.to(self.text_device), attention_mask=mask).last_hidden_state
        length = int(mask[0].sum())
        valid = encoded[:, :length]
        self.empty_prompt_embeds = F.pad(valid, (0, 0, 0, self.max_sequence_length - length)).to(
            device=self.device, dtype=self.dtype)
        self.text_encoder = None if self.release_text_encoder else text_encoder
        if self.release_text_encoder:
            del text_encoder
            gc.collect()
        self._loaded = True

    @torch.no_grad()
    def __call__(self, videos, texts=None, source_fps=None, seed=None):
        """Score [B,3,T,H,W] RGB clips, returning per-video positive flow MSE.

        Input clips are sampled at source_fps (default: target_fps=2). `texts`
        is accepted for generic evaluator interfaces but naturalness always uses
        the model's empty prompt. The same CPU-generated noise is used for every
        sample of a given shape, ensuring batch-order-independent comparisons.
        """
        self._load()
        videos = torch.as_tensor(videos)
        if videos.ndim != 5 or videos.shape[1] != 3:
            raise ValueError("videos must have shape [B,3,T,H,W]")
        scores, encoded_frames = [], []
        chosen_seed = self.seed if seed is None else int(seed)
        for video in videos:
            observation = prepare_wan_video(
                video, source_fps=self.target_fps if source_fps is None else source_fps,
                target_fps=self.target_fps, height=self.height, width=self.width,
                num_frames=self.num_frames, max_frames=self.max_frames,
            ).to(device=self.vae_device, dtype=self.vae_dtype)
            latent = self.vae.encode(observation).latent_dist.mode()
            clean = normalize_wan_latents(latent, self.vae.config).to(self.device)
            losses = []
            for noise_index in range(self.num_noise_samples):
                # CPU generation gives identical noise regardless of GPU used.
                generator = torch.Generator(device="cpu").manual_seed(chosen_seed + noise_index)
                noise = torch.randn(clean.shape, generator=generator, dtype=torch.float32).to(self.device)
                for timestep in self.timesteps:
                    sigma = timestep / self.num_train_timesteps
                    corrupted, target = flow_corruption_and_target(clean, noise, sigma)
                    prediction = self.transformer(
                        hidden_states=corrupted.to(self.dtype),
                        timestep=torch.full((1,), timestep, device=self.device, dtype=torch.float32),
                        encoder_hidden_states=self.empty_prompt_embeds,
                        return_dict=False,
                    )[0]
                    loss = F.mse_loss(prediction.float(), target, reduction="mean")
                    if not torch.isfinite(loss):
                        raise FloatingPointError("Wan prior returned non-finite prediction error")
                    losses.append(loss.detach().cpu())
            scores.append(torch.stack(losses).mean())
            encoded_frames.append(observation.shape[2])
        return {"vid_nat": torch.stack(scores), "metric": WAN_METRIC_NAME,
                "model_id": self.model_id, "lower_is_better": True,
                "definition": "mean squared native flow velocity error, empty prompt",
                "timesteps": list(self.timesteps), "num_noise_samples": self.num_noise_samples,
                "seed": chosen_seed, "target_fps": self.target_fps,
                "encoded_frames": encoded_frames, "height": self.height, "width": self.width,
                "parameter_dtype_numel": self.parameter_dtype_numel}


def wan_video_naturalness(**kwargs):
    """Factory returning a lazy, frozen WanVideoNaturalness callable."""
    return WanVideoNaturalness(**kwargs)


_FILE_EVALUATORS = {}


def _read_saved_rgb(video_path, config):
    """Single-sample NPY contract: CTHW/BCTHW, uint8 or finite RGB floats01."""
    import numpy as np
    video = canonical_rgb_batch(np.load(video_path, allow_pickle=False), config.get("layout"))
    if video.shape[0] != 1:
        raise ValueError("one manifest sample requires B=1 in the saved RGB array; export per-item files")
    source_fps = float(config.get("source_fps", 20.0))
    if not math.isfinite(source_fps) or source_fps <= 0:
        raise ValueError("source_fps must be positive and finite")
    return video, source_fps


def wan_video_naturalness_file(video_path, text="", seed=42, config=None):
    """File plugin for scripts/evaluate_rendered_motion.py; caches loaded models.

    config accepts checkpoint/model_path plus the factory parameters. Metadata
    fields family/definition/training_reward_model_id are preserved by the
    caller and are not forwarded as model arguments.
    """
    import json
    config = dict(config or {})
    accepted = {"model_path", "model_id", "device", "text_device", "vae_device", "dtype", "vae_dtype",
                "text_dtype", "timesteps", "num_noise_samples", "target_fps", "height", "width",
                "num_frames", "max_frames", "max_sequence_length", "local_files_only", "revision",
                "enable_vae_tiling", "release_text_encoder"}
    kwargs = {key: value for key, value in config.items() if key in accepted}
    if "model_path" not in kwargs:
        kwargs["model_path"] = config.get("checkpoint", config.get("model_id", WAN_MODEL_ID))
    cache_key = json.dumps(kwargs, sort_keys=True)
    if cache_key not in _FILE_EVALUATORS:
        _FILE_EVALUATORS[cache_key] = wan_video_naturalness(**kwargs)
    if Path(video_path).suffix.lower() == ".npy":
        rgb, source_fps = _read_saved_rgb(video_path, config)
        video = torch.from_numpy(rgb)
    else:
        import imageio.v2 as imageio
        reader = imageio.get_reader(str(video_path))
        try:
            source_fps = float(reader.get_meta_data().get("fps", config.get("source_fps", 20)))
            frames = [torch.from_numpy(frame[:, :, :3].copy()) for frame in reader]
        finally:
            reader.close()
        if not frames:
            raise ValueError(f"Video has no RGB frames: {video_path}")
        video = torch.stack(frames).permute(3, 0, 1, 2).unsqueeze(0)
    result = _FILE_EVALUATORS[cache_key](video, texts=[text], source_fps=source_fps, seed=seed)
    return {"value": float(result.pop("vid_nat")[0]), "source_fps": source_fps, **result}
