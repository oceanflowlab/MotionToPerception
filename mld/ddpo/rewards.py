import importlib
import numpy as np
from typing import Any, Callable, Dict, List, Optional

import torch
import torch.nn.functional as F


VIDEO_KEY_ERROR = (
    "Video naturalness rewards need rendered video. Pass a renderer callable "
    "with renderer='pkg.module:function', store sample['video'], or use "
    "motion_naturalness_prior for a non-rendered fallback."
)


def _as_batch_scores(value, batch_size, device):
    if isinstance(value, (tuple, list)):
        value = value[0]
    if not torch.is_tensor(value):
        value = torch.as_tensor(value, device=device)
    value = value.to(device=device, dtype=torch.float32)
    if value.ndim == 0:
        value = value.repeat(batch_size)
    elif value.ndim > 1:
        value = value.reshape(value.shape[0], -1).mean(dim=1)
    return value.reshape(batch_size)


def _load_callable(spec: Optional[str]) -> Optional[Callable]:
    if not spec:
        return None
    if ":" not in spec:
        raise ValueError(f"Callable spec must be 'module:function', got {spec!r}")
    module_name, attr_name = spec.split(":", 1)
    module = importlib.import_module(module_name)
    obj = module
    for part in attr_name.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"Loaded object is not callable: {spec}")
    return obj


def _load_torch_module(path: Optional[str], device):
    if not path:
        return None
    module = torch.jit.load(path, map_location=device)
    module.eval()
    for param in module.parameters():
        param.requires_grad_(False)
    return module


def _render_video(model, batch, sample, renderer: Optional[Callable], renderer_kwargs: Optional[Dict[str, Any]] = None):
    if "video" in sample and sample["video"] is not None:
        return sample["video"]
    if renderer is None:
        raise ValueError(VIDEO_KEY_ERROR)
    video = renderer(model=model, batch=batch, sample=sample, **(renderer_kwargs or {}))
    if not torch.is_tensor(video):
        video = torch.as_tensor(video)
    return video.to(sample["latents"].device)


def _normalize_video(video: torch.Tensor) -> torch.Tensor:
    """Return video as [B, C, T, H, W] float tensor in a model-friendly range."""
    if video.ndim != 5:
        raise ValueError(f"Expected video with 5 dims, got shape {tuple(video.shape)}")
    # Accept [B, T, H, W, C] and convert to [B, C, T, H, W].
    if video.shape[1] not in (1, 3, 4) and video.shape[-1] in (1, 3, 4):
        video = video.permute(0, 4, 1, 2, 3).contiguous()
    if video.dtype == torch.uint8:
        video = video.float() / 255.0
    return video.float()


def _features_to_sequence(features: torch.Tensor) -> torch.Tensor:
    if features.ndim != 3:
        raise ValueError(f"Expected motion features [B, T, F], got {tuple(features.shape)}")
    return features.float()


def _joints_to_sequence(joints: torch.Tensor) -> torch.Tensor:
    """Normalize common MLD joint layouts to [B, T, J, 3]."""
    if joints.ndim == 5 and joints.shape[0] == 1:
        joints = joints.squeeze(0)
    if joints.ndim == 4:
        # Action path often returns [B, J, 3, T].
        if joints.shape[2] == 3:
            return joints.permute(0, 3, 1, 2).float().contiguous()
        # Text path commonly returns [B, T, J, 3].
        if joints.shape[-1] == 3:
            return joints.float().contiguous()
    if joints.ndim == 3:
        return joints.float().unsqueeze(2)
    raise ValueError(f"Unsupported joints shape: {tuple(joints.shape)}")


def _length_mask(lengths, timesteps, device):
    if lengths is None:
        return torch.ones(1, timesteps, device=device, dtype=torch.bool)
    if torch.is_tensor(lengths):
        lengths = lengths.to(device=device, dtype=torch.long)
    else:
        lengths = torch.as_tensor(lengths, device=device, dtype=torch.long)
    idx = torch.arange(timesteps, device=device).unsqueeze(0)
    return idx < lengths.unsqueeze(1)


def fid_anchored_paper_reward(motion_anchor_weight, motion_anchor_norm_weight=.1, **paper_kwargs):
    """FID-oriented extension: four video rewards plus a train-pair VAE anchor.

    Additional GT supervision is explicit; this must not be labeled an exact
    implementation of the manuscript's four-reward-only objective.
    """
    from mld.ddpo.motion_anchor import add_paired_motion_anchor
    return add_paired_motion_anchor(paper_rendering_reward(**paper_kwargs), motion_anchor_weight,
                                   norm_weight=motion_anchor_norm_weight)


def zero_reward():
    """Placeholder reward for wiring DDPO before a task reward is implemented."""

    def _fn(model, batch, sample):
        rewards = torch.zeros(sample["latents"].shape[0], device=sample["latents"].device)
        return rewards, {}

    return _fn


def motion_l2_to_reference():
    """Simple optional reward: negative feature-space MSE to the dataset motion."""

    def _fn(model, batch, sample):
        if "motion" not in batch or sample.get("features") is None:
            raise ValueError("motion_l2_to_reference requires batch['motion'] and decoded sample['features'].")
        pred = sample["features"]
        ref = batch["motion"].to(pred.device)
        min_len = min(pred.shape[1], ref.shape[1])
        rewards = -((pred[:, :min_len] - ref[:, :min_len]) ** 2).mean(dim=(1, 2))
        return rewards, {}

    return _fn


def motion_naturalness_prior(
    velocity_weight: float = 0.05,
    acceleration_weight: float = 1.0,
    jerk_weight: float = 0.25,
    foot_sliding_weight: float = 0.0,
    reward_scale: float = 1.0,
):
    """Non-rendered naturalness prior for fast debugging and regularization.

    This is not the final video prior. It penalizes high temporal acceleration and
    jerk on decoded joints when available, otherwise decoded motion features. It
    is useful as a fallback when the renderer/video prior is not ready.
    """

    def _fn(model, batch, sample):
        device = sample["latents"].device
        if sample.get("joints") is not None:
            seq = _joints_to_sequence(sample["joints"]).to(device)
            flat = seq.reshape(seq.shape[0], seq.shape[1], -1)
        elif sample.get("features") is not None:
            flat = _features_to_sequence(sample["features"]).to(device)
        else:
            raise ValueError("motion_naturalness_prior requires sample['joints'] or sample['features']; do not use --no_decode.")

        lengths = sample.get("lengths", batch.get("length"))
        mask = _length_mask(lengths, flat.shape[1], device)

        vel = flat[:, 1:] - flat[:, :-1]
        acc = vel[:, 1:] - vel[:, :-1]
        jerk = acc[:, 1:] - acc[:, :-1]
        vel_mask = mask[:, 1:]
        acc_mask = mask[:, 2:]
        jerk_mask = mask[:, 3:]

        vel_penalty = (vel.pow(2).mean(dim=-1) * vel_mask).sum(dim=1) / vel_mask.sum(dim=1).clamp_min(1)
        acc_penalty = (acc.pow(2).mean(dim=-1) * acc_mask).sum(dim=1) / acc_mask.sum(dim=1).clamp_min(1)
        jerk_penalty = (jerk.pow(2).mean(dim=-1) * jerk_mask).sum(dim=1) / jerk_mask.sum(dim=1).clamp_min(1)

        sliding_penalty = torch.zeros_like(acc_penalty)
        if foot_sliding_weight > 0 and sample.get("joints") is not None:
            joints = _joints_to_sequence(sample["joints"]).to(device)
            if joints.shape[2] >= 8:
                foot = joints[:, :, [7, 8, 10, 11]]
                foot_vel = foot[:, 1:] - foot[:, :-1]
                foot_height = foot[:, 1:, :, 1].abs()
                contact = (foot_height < 0.05).float()
                sliding = foot_vel[..., [0, 2]].pow(2).sum(dim=-1) * contact
                sliding_penalty = (sliding.mean(dim=-1) * vel_mask).sum(dim=1) / vel_mask.sum(dim=1).clamp_min(1)

        penalty = (
            velocity_weight * vel_penalty
            + acceleration_weight * acc_penalty
            + jerk_weight * jerk_penalty
            + foot_sliding_weight * sliding_penalty
        )
        rewards = -reward_scale * penalty
        metadata = {
            "natural_velocity_penalty": vel_penalty.detach(),
            "natural_acceleration_penalty": acc_penalty.detach(),
            "natural_jerk_penalty": jerk_penalty.detach(),
            "natural_foot_sliding_penalty": sliding_penalty.detach(),
        }
        return rewards, metadata

    return _fn


def video_discriminator_naturalness(
    discriminator_path: Optional[str] = None,
    discriminator: Optional[str] = None,
    renderer: Optional[str] = None,
    reward_scale: float = 1.0,
    renderer_kwargs: Optional[Dict[str, Any]] = None,
):
    """Reward = D(renderer(motion)).

    `discriminator_path` loads a TorchScript module. `discriminator` and
    `renderer` are optional Python callables in 'module:function' form. The
    discriminator should return one scalar per video or logits shaped [B, ...].
    """
    disc_callable = _load_callable(discriminator)
    renderer_callable = _load_callable(renderer)
    torch_module = None

    def _fn(model, batch, sample):
        nonlocal torch_module
        device = sample["latents"].device
        if torch_module is None:
            torch_module = _load_torch_module(discriminator_path, device)
        video = _normalize_video(_render_video(model, batch, sample, renderer_callable, renderer_kwargs)).to(device)
        with torch.no_grad():
            if torch_module is not None:
                raw_score = torch_module(video)
            elif disc_callable is not None:
                raw_score = disc_callable(video=video, model=model, batch=batch, sample=sample)
            else:
                raise ValueError("video_discriminator_naturalness requires discriminator_path or discriminator callable.")
        rewards = reward_scale * _as_batch_scores(raw_score, video.shape[0], device)
        return rewards, {"naturalness_score": rewards.detach()}

    return _fn


def video_autoencoder_naturalness(
    autoencoder_path: Optional[str] = None,
    autoencoder: Optional[str] = None,
    renderer: Optional[str] = None,
    reward_scale: float = 1.0,
    renderer_kwargs: Optional[Dict[str, Any]] = None,
):
    """Reward = - reconstruction_error(video_autoencoder, renderer(motion))."""
    ae_callable = _load_callable(autoencoder)
    renderer_callable = _load_callable(renderer)
    torch_module = None

    def _fn(model, batch, sample):
        nonlocal torch_module
        device = sample["latents"].device
        if torch_module is None:
            torch_module = _load_torch_module(autoencoder_path, device)
        video = _normalize_video(_render_video(model, batch, sample, renderer_callable, renderer_kwargs)).to(device)
        with torch.no_grad():
            if torch_module is not None:
                recon = torch_module(video)
            elif ae_callable is not None:
                recon = ae_callable(video=video, model=model, batch=batch, sample=sample)
            else:
                raise ValueError("video_autoencoder_naturalness requires autoencoder_path or autoencoder callable.")
            if isinstance(recon, (tuple, list)):
                recon = recon[0]
            error = F.mse_loss(recon.float(), video.float(), reduction="none").reshape(video.shape[0], -1).mean(dim=1)
        rewards = -reward_scale * error
        return rewards, {"video_reconstruction_error": error.detach()}

    return _fn


def video_diffusion_prior_naturalness(
    diffusion_prior_path: Optional[str] = None,
    diffusion_prior: Optional[str] = None,
    renderer: Optional[str] = None,
    reward_scale: float = 1.0,
    renderer_kwargs: Optional[Dict[str, Any]] = None,
):
    """Reward = - denoising_loss(video_diffusion_prior, renderer(motion)).

    The prior callable/module may either return a scalar loss per video, or a
    dict containing `loss` / `denoising_loss`.
    """
    prior_callable = _load_callable(diffusion_prior)
    renderer_callable = _load_callable(renderer)
    torch_module = None

    def _extract_loss(output, batch_size, device):
        if isinstance(output, dict):
            output = output.get("loss", output.get("denoising_loss"))
        return _as_batch_scores(output, batch_size, device)

    def _fn(model, batch, sample):
        nonlocal torch_module
        device = sample["latents"].device
        if torch_module is None:
            torch_module = _load_torch_module(diffusion_prior_path, device)
        video = _normalize_video(_render_video(model, batch, sample, renderer_callable, renderer_kwargs)).to(device)
        with torch.no_grad():
            if torch_module is not None:
                prior_out = torch_module(video)
            elif prior_callable is not None:
                prior_out = prior_callable(video=video, model=model, batch=batch, sample=sample)
            else:
                raise ValueError("video_diffusion_prior_naturalness requires diffusion_prior_path or diffusion_prior callable.")
            denoising_loss = _extract_loss(prior_out, video.shape[0], device)
        rewards = -reward_scale * denoising_loss
        return rewards, {"video_denoising_loss": denoising_loss.detach()}

    return _fn


def cogvideo_diffusion_prior_naturalness(
    renderer: str = "mld.ddpo.renderers:render_skeleton_video",
    reward_scale: float = 1.0,
    renderer_kwargs: Optional[Dict[str, Any]] = None,
    python: Optional[str] = None,
    model_path: Optional[str] = None,
    worker_script: Optional[str] = None,
    cuda_visible_devices: Optional[str] = None,
    vae_device: str = "cuda:0",
    transformer_device: str = "cuda:1",
    text_device: Optional[str] = None,
    dtype: str = "float16",
    prompt: str = "",
    num_noise_samples: int = 1,
    seed: int = 0,
    timesteps: Optional[List[int]] = None,
    micro_batch_size: int = 1,
    input_frames: int = 49,
    input_height: int = 480,
    input_width: int = 720,
):
    """Reward = negative frozen CogVideoX denoising loss.

    CogVideoX runs in a persistent subprocess because the MLD and CogVideo
    environments use incompatible diffusers versions. The default empty prompt
    intentionally makes this a motion-naturalness prior rather than a semantic
    text-alignment reward.
    """
    from mld.ddpo.cogvideo_prior import (
        DEFAULT_COGVIDEO_MODEL,
        DEFAULT_COGVIDEO_PYTHON,
        CogVideoPriorClient,
    )

    renderer_callable = _load_callable(renderer)
    client = CogVideoPriorClient(
        python=python or DEFAULT_COGVIDEO_PYTHON,
        model_path=model_path or DEFAULT_COGVIDEO_MODEL,
        worker_script=worker_script,
        cuda_visible_devices=cuda_visible_devices,
        vae_device=vae_device,
        transformer_device=transformer_device,
        text_device=text_device,
        dtype=dtype,
        prompt=prompt,
        num_noise_samples=num_noise_samples,
        seed=seed,
        timesteps=timesteps,
        micro_batch_size=micro_batch_size,
        input_frames=input_frames,
        input_height=input_height,
        input_width=input_width,
    )

    def _fn(model, batch, sample):
        policy_device = sample["latents"].device
        video = _normalize_video(
            _render_video(model, batch, sample, renderer_callable, renderer_kwargs)
        )
        with torch.no_grad():
            denoising_loss = client.score(video)
        rewards = -float(reward_scale) * denoising_loss.to(policy_device)
        return rewards, {
            "cogvideo_denoising_loss": denoising_loss.detach().to(policy_device),
            "cogvideo_prior_reward": rewards.detach(),
        }

    return _fn
def cogvideo_naturalness_and_text(
    naturalness_weight: float = 1.0,
    text_alignment_weight: float = 0.0,
    renderer: str = "mld.ddpo.renderers:render_skeleton_video",
    renderer_kwargs: Optional[Dict[str, Any]] = None,
    python: Optional[str] = None,
    model_path: Optional[str] = None,
    worker_script: Optional[str] = None,
    cuda_visible_devices: Optional[str] = None,
    vae_device: str = "cuda:0",
    transformer_device: str = "cuda:1",
    text_device: Optional[str] = None,
    dtype: str = "float16",
    reference_prompt: str = "",
    num_noise_samples: int = 1,
    seed: int = 0,
    timesteps: Optional[List[int]] = None,
    micro_batch_size: int = 1,
    input_frames: int = 49,
    input_height: int = 480,
    input_width: int = 720,
    relative_text_alignment: bool = True,
    prompt_template: str = "{text}",
):
    """Combine video naturalness and contrastive text-video alignment.

    Naturalness is negative loss under the empty prompt. Text alignment is the
    empty-prompt loss minus the motion-text loss under identical VAE latents,
    timestep, and noise.
    """
    if naturalness_weight == 0.0 and text_alignment_weight == 0.0:
        raise ValueError("At least one CogVideo reward weight must be non-zero")

    from mld.ddpo.cogvideo_prior import (
        DEFAULT_COGVIDEO_MODEL,
        DEFAULT_COGVIDEO_PYTHON,
        CogVideoPriorClient,
    )

    renderer_callable = _load_callable(renderer)
    client = CogVideoPriorClient(
        python=python or DEFAULT_COGVIDEO_PYTHON,
        model_path=model_path or DEFAULT_COGVIDEO_MODEL,
        worker_script=worker_script,
        cuda_visible_devices=cuda_visible_devices,
        vae_device=vae_device,
        transformer_device=transformer_device,
        text_device=text_device,
        dtype=dtype,
        prompt=reference_prompt,
        num_noise_samples=num_noise_samples,
        seed=seed,
        timesteps=timesteps,
        micro_batch_size=micro_batch_size,
        input_frames=input_frames,
        input_height=input_height,
        input_width=input_width,
    )

    def _fn(model, batch, sample):
        policy_device = sample["latents"].device
        video = _normalize_video(
            _render_video(model, batch, sample, renderer_callable, renderer_kwargs)
        )
        if text_alignment_weight != 0.0:
            texts = sample.get("texts")
            if texts is None:
                texts = batch.get("text")
            if texts is None:
                raise ValueError(
                    "CogVideo text alignment requires sample['texts'] or batch['text']"
                )
            conditioned_loss, reference_loss = client.score_with_prompts(
                video,
                prompts=[prompt_template.format(text=str(text)) for text in texts],
                reference_prompts=reference_prompt,
            )
        else:
            reference_loss = client.score(video)
            conditioned_loss = reference_loss

        reference_loss = reference_loss.to(policy_device)
        conditioned_loss = conditioned_loss.to(policy_device)
        naturalness_reward = -reference_loss
        text_alignment_reward = reference_loss - conditioned_loss
        if relative_text_alignment:
            text_alignment_reward = text_alignment_reward / reference_loss.clamp_min(1e-8)
        rewards = (
            float(naturalness_weight) * naturalness_reward
            + float(text_alignment_weight) * text_alignment_reward
        )
        return rewards, {
            "cogvideo_empty_prompt_loss": reference_loss.detach(),
            "cogvideo_text_prompt_loss": conditioned_loss.detach(),
            "cogvideo_naturalness_reward": naturalness_reward.detach(),
            "cogvideo_text_alignment_reward": text_alignment_reward.detach(),
            "cogvideo_combined_reward": rewards.detach(),
        }

    return _fn


def cogvideo_text_alignment(reward_scale: float = 1.0, **kwargs):
    """Contrastive text-video reward using the motion condition as prompt."""
    return cogvideo_naturalness_and_text(
        naturalness_weight=0.0,
        text_alignment_weight=reward_scale,
        **kwargs,
    )


def combined_reward(components: List[Dict[str, Any]]):
    """Weighted sum of reward factories.

    Each component is ``{"name": factory_name, "weight": 1, "kwargs": {}}``.
    Metadata keys are namespaced so component behavior remains visible in logs.
    """
    if not components:
        raise ValueError("combined_reward requires at least one component")
    built = []
    for index, config in enumerate(components):
        name = config["name"]
        if name == "combined_reward":
            raise ValueError("combined_reward cannot directly contain itself")
        factory = globals().get(name)
        if factory is None or not callable(factory):
            raise ValueError(f"Unknown reward factory: {name}")
        built.append((name, float(config.get("weight", 1.0)), factory(**config.get("kwargs", {}))))

    def _fn(model, batch, sample):
        total = None
        metadata = {}
        for index, (name, weight, reward_fn) in enumerate(built):
            reward, component_meta = reward_fn(model, batch, sample)
            weighted = weight * reward
            total = weighted if total is None else total + weighted
            prefix = f"component_{index}_{name}"
            metadata[prefix + "_weighted_reward"] = weighted.detach()
            for key, value in component_meta.items():
                metadata[prefix + "_" + key] = value.detach() if torch.is_tensor(value) else value
        return total, metadata

    return _fn


def video_landmark_regularizers(points, confidence, ground_mask, fps=20., lowpass_window=5,
                                foot_indices=(27,28,29,30,31,32),
                                contact_height_threshold=.025,
                                contact_velocity_threshold=.12, epsilon=1e-8):
    """Paper Eq.6/7 from RGB detections and the visible rendered floor region.

    Coordinates are normalized image x/y. A fixed local-linear low-pass filter
    preserves linear travel (including at boundaries) while removing jitter.
    Ground distances are measured against actual floor pixels in each RGB frame.
    """
    if lowpass_window < 3 or lowpass_window % 2 != 1:
        raise ValueError("lowpass_window must be an odd integer >= 3")
    points = torch.as_tensor(points,dtype=torch.float32)
    confidence = torch.as_tensor(confidence,dtype=torch.float32).to(points.device)
    if points.ndim != 3 or points.shape[-1] != 2 or confidence.shape != points.shape[:2]:
        raise ValueError("Expected RGB landmarks [T,J,2] and confidence [T,J]")
    finite = torch.isfinite(points).all(-1) & torch.isfinite(confidence)
    confidence = torch.where(finite,confidence.clamp(0,1),torch.zeros_like(confidence))
    points = torch.nan_to_num(points)
    smooth = torch.zeros_like(points)
    half = lowpass_window//2
    # Weighted local regression is a fixed linear low-pass when all detections
    # are valid, and masks unavailable observations as specified in the paper.
    for frame in range(len(points)):
        start,stop=max(0,frame-half),min(len(points),frame+half+1)
        x = torch.arange(start-frame,stop-frame,device=points.device,dtype=points.dtype)[:,None]
        w = confidence[start:stop] * (1-x.abs()/(half+1))
        a0,a1,a2=w.sum(0),(w*x).sum(0),(w*x*x).sum(0)
        b0=(w[...,None]*points[start:stop]).sum(0)
        b1=(w[...,None]*x[...,None]*points[start:stop]).sum(0)
        determinant=a0*a2-a1*a1
        linear=(a2[:,None]*b0-a1[:,None]*b1)/determinant[:,None].clamp_min(epsilon)
        mean=b0/a0[:,None].clamp_min(epsilon)
        smooth[frame]=torch.where((determinant>epsilon)[:,None],linear,mean)
    temporal=((points-smooth).square().sum(-1)*confidence).sum()/(confidence.sum()+epsilon)

    mask = torch.as_tensor(ground_mask,dtype=torch.bool).cpu().numpy()
    if mask.ndim != 3 or mask.shape[0] != len(points):
        raise ValueError("ground_mask must be actual rendered RGB floor pixels [T,H,W]")
    if not mask.reshape(len(mask),-1).any(1).all():
        raise ValueError("The rendered ground must be visible in every frame")
    try:
        from scipy.ndimage import distance_transform_edt
    except ImportError as exc:
        raise ImportError("Paper contact reward needs scipy.ndimage for RGB ground distance") from exc
    foot_indices = tuple(int(j) for j in foot_indices)
    if not foot_indices or max(foot_indices)>=points.shape[1]:
        raise ValueError("Invalid RGB detector foot indices")
    foot=points[:,foot_indices]
    foot_confidence=confidence[:,foot_indices]
    height,width=mask.shape[1:]
    pixel=foot.detach().cpu().numpy()*np.array([width-1,height-1])
    # Out-of-frame observations are invalid, not clamped detections.
    in_bounds=((foot>=0)&(foot<=1)).all(-1)
    pixel=np.rint(pixel).astype(np.int64)
    pixel[...,0]=np.clip(pixel[...,0],0,width-1)
    pixel[...,1]=np.clip(pixel[...,1],0,height-1)
    distances=np.stack([distance_transform_edt(~frame_mask)[frame_xy[:,1],frame_xy[:,0]]/height
                         for frame_mask,frame_xy in zip(mask,pixel)])
    distance=torch.as_tensor(distances,device=points.device,dtype=points.dtype)
    vertical_velocity=torch.zeros_like(foot[...,1])
    vertical_velocity[1:]=(foot[1:,:,1]-foot[:-1,:,1])*float(fps)
    contact=(distance<float(contact_height_threshold)) & (vertical_velocity.abs()<float(contact_velocity_threshold))
    contact &= (foot_confidence>0)&in_bounds
    contact[0]=False
    contact[1:] &= (foot_confidence[:-1]>0)&in_bounds[:-1]
    support=contact[1:]&contact[:-1]
    horizontal_drift=(foot[1:,:,0]-foot[:-1,:,0]).square()
    contact_penalty=(horizontal_drift*support).sum()/(support.sum()+epsilon)
    return -temporal,-contact_penalty,{
        "temporal_residual":temporal.detach(),"contact_horizontal_drift":contact_penalty.detach(),
        "landmark_observation_fraction":(confidence>0).float().mean().detach(),
        "support_transition_fraction":support.float().mean().detach() if support.numel() else torch.tensor(0.),
        "foot_ground_distance":distance.mean().detach(),
    }


def paper_rendering_reward(
    renderer="mld.ddpo.paper_rendering:render_smpl_mesh_video", renderer_kwargs=None,
    landmark_detector="external_mediapipe", landmark_kwargs=None,
    fps=20., video_fps=2., lowpass_window=5, foot_indices=None,
    contact_height_threshold=.025, contact_velocity_threshold=.12,
    min_detection_fraction=.1, naturalness_weight=1., text_alignment_weight=1.,
    temporal_weight=1., contact_weight=1.,
    prompt_template="A full-body human is shown performing this action: {text}. Fixed camera, plain background.",
    relative_text_epsilon=1e-8, auxiliary_workers=1, prior_batch_size=1,
    video_probe_seed_mode="fixed", **video_kwargs,
):
    """One terminal render; paper Eq.2--7 with explicit plain-SMPL appearance.

    Prior observes true 2-FPS samples. Auxiliary rewards observe full-rate RGB,
    never decoded joints or projected ground-truth keypoints. Rendering uses
    plain SMPL meshes rather than the manuscript's clothed human.
    ``video_kwargs`` are CogVideoPriorClient options, including separate Python.
    ``prior_batch_size > 1`` batches paired prior requests only when the sampled
    CTHW shapes and both request seeds match exactly; it never adds padding.
    """
    import numpy as np
    from mld.ddpo.paper_rendering import MediaPipeVideoLandmarks, ExternalVideoLandmarks
    from mld.ddpo.reward_sampling import derive_video_probe_seeds
    if video_probe_seed_mode not in ("fixed","per_round_sha256_v1","per_trajectory_sha256_v1"):
        raise ValueError("Unknown video probe seed mode")
    base_video_seed=int(video_kwargs.get("seed",0))
    if fps <= 0 or video_fps <= 0 or video_fps > fps:
        raise ValueError("Require 0 < video_fps <= fps")
    if not isinstance(auxiliary_workers,int) or isinstance(auxiliary_workers,bool) or auxiliary_workers < 1:
        raise ValueError("auxiliary_workers must be a positive integer")
    if not isinstance(prior_batch_size,int) or isinstance(prior_batch_size,bool) or prior_batch_size < 1:
        raise ValueError("prior_batch_size must be a positive integer")
    renderer_fn=_load_callable(renderer)
    if renderer_fn is None:
        raise ValueError("Paper reward requires an explicit RGB mesh renderer")
    detector=None
    def _make_detector():
        if landmark_detector == "external_mediapipe":
            return ExternalVideoLandmarks(**(landmark_kwargs or {}))
        if landmark_detector == "mediapipe":
            return MediaPipeVideoLandmarks(**(landmark_kwargs or {}))
        return _load_callable(landmark_detector)(**(landmark_kwargs or {}))
    if temporal_weight != 0 or contact_weight != 0:
        detector=_make_detector()
        if foot_indices is None:
            foot_indices=getattr(detector,"foot_indices",None)
        if foot_indices is None:
            raise ValueError("Fixed RGB detector must provide foot_indices")
    client=None
    if naturalness_weight != 0 or text_alignment_weight != 0:
        from mld.ddpo.cogvideo_prior import CogVideoPriorClient
        video_kwargs.setdefault("input_frames",-1)
        video_kwargs.setdefault("preserve_temporal_samples",True)
        client=CogVideoPriorClient(**video_kwargs)

    auxiliary_executor=None
    detector_instances=[detector] if detector is not None else []
    if detector is not None and auxiliary_workers > 1:
        import atexit
        import threading
        from concurrent.futures import ThreadPoolExecutor
        auxiliary_executor=ThreadPoolExecutor(max_workers=auxiliary_workers,thread_name_prefix="rgb_aux")
        detector_local=threading.local()
        detector_lock=threading.Lock()
        first_detector=[detector]

        def _thread_detector():
            instance=getattr(detector_local,"instance",None)
            if instance is None:
                with detector_lock:
                    if first_detector:
                        instance=first_detector.pop()
                    else:
                        instance=_make_detector()
                        detector_instances.append(instance)
                detector_local.instance=instance
            return instance

    def _auxiliary(clip,ground_mask,length,instance):
        points,confidence=instance(clip)
        if points.shape[0] != length:
            raise ValueError("RGB detector must return one landmark observation per original frame")
        fraction=(confidence>0).float().mean()
        if fraction < min_detection_fraction:
            raise RuntimeError(f"RGB landmark coverage {float(fraction):.3f} below {min_detection_fraction}; refuse unobserved auxiliary rewards")
        if ground_mask is None:
            raise ValueError("Mesh renderer must return visible RGB ground masks")
        return video_landmark_regularizers(points,confidence,ground_mask,
            fps=fps,lowpass_window=lowpass_window,foot_indices=foot_indices,
            contact_height_threshold=contact_height_threshold,
            contact_velocity_threshold=contact_velocity_threshold)

    def _parallel_auxiliary(clip,ground_mask,length):
        # Each executor thread owns a different persistent RPC client. The
        # external worker still resets Pose for every clip, exactly as before.
        return _auxiliary(clip,ground_mask,length,_thread_detector())

    def _close_auxiliary():
        if auxiliary_executor is not None:
            auxiliary_executor.shutdown(wait=True)
        for instance in detector_instances:
            if hasattr(instance,"close"):
                instance.close()

    if auxiliary_executor is not None:
        atexit.register(_close_auxiliary)

    def _video_prompt(text):
        # Shared by warmup and scoring: even punctuation/whitespace handling
        # must match, otherwise an apparent cache hit can still trigger swaps.
        return prompt_template.format(text=str(text).rstrip(". "))

    def _warm_texts(texts):
        """Precache this rollout's video prompts and native empty branch once."""
        if client is None:
            return {"video_prior_enabled":False,"cache_entries":0,
                    "text_offload_cycles_delta":0}
        texts=[texts] if isinstance(texts,str) else list(texts)
        prompts=[_video_prompt(text) for text in texts] if text_alignment_weight != 0 else []
        return client.warm_prompts(prompts,reference_prompts="")

    def _fn(model,batch,sample):
        policy_device=sample["latents"].device
        rendered=sample.get("video")
        if rendered is None:
            rendered=renderer_fn(model=model,batch=batch,sample=sample,**(renderer_kwargs or {}))
        if not torch.is_tensor(rendered):
            rendered=torch.as_tensor(rendered)
        # RGB analysis and the cross-environment prior exchange are CPU based;
        # avoid copying a full-rate video onto the policy GPU and back.
        full=_normalize_video(rendered).cpu()
        metadata=sample.get("paper_render_metadata",{})
        if metadata.get("source") not in ("plain_smpl","textured_clothed_rig") or not metadata.get("fixed_camera"):
            raise ValueError("Paper reward requires an auditable fixed-appearance mesh renderer")
        lengths=sample.get("lengths",batch.get("length",[full.shape[2]]*len(full)))
        if torch.is_tensor(lengths):
            lengths=lengths.tolist()
        texts=sample.get("texts",batch.get("text"))
        if text_alignment_weight != 0 and texts is None:
            raise ValueError("Video text reward requires original motion descriptions")
        ground_masks=sample.get("paper_ground_mask")
        context=sample.get("reward_context")
        if client is not None and video_probe_seed_mode != "fixed":
            if context is None or "epoch" not in context or "batch_index" not in context:
                raise ValueError("Stochastic video probes require stable epoch/batch reward_context")
        probe_records=[]
        auxiliary_futures=None
        if auxiliary_executor is not None:
            # Submit CPU work before the first GPU prior request. CogVideo is
            # called only by this main thread; outputs keep original order.
            valid_lengths=[int(length) for length in lengths]
            if any(not 1 <= length <= full.shape[2] for length in valid_lengths):
                raise ValueError("Invalid full-rate video length")
            auxiliary_futures=[auxiliary_executor.submit(_parallel_auxiliary,
                full[i,:,:length],None if ground_masks is None else ground_masks[i,:length],length)
                for i,length in enumerate(valid_lengths)]
        values=[]
        logs={}
        pending_rows=[]

        def _record(naturalness,alignment,temporal,contact,row):
            total=naturalness_weight*naturalness+text_alignment_weight*alignment+temporal_weight*temporal+contact_weight*contact
            values.append(total)
            row.update(video_naturalness=naturalness,video_text=alignment,video_temporal=temporal,video_contact=contact,
                       plain_smpl_deviation=torch.tensor(float(metadata.get("appearance_deviation",False))))
            for key,value in row.items():
                logs.setdefault(key,[]).append(torch.as_tensor(value).detach().cpu())

        batched_priors=None
        if client is not None and prior_batch_size > 1 and text_alignment_weight != 0:
            # Exact sampled shapes only: no temporal/spatial padding is added
            # here. The worker keeps its native preprocessing and broadcasts
            # the same request-local noise to every clip in one bucket.
            buckets={}
            for i,length in enumerate(lengths):
                length=int(length)
                if not 1<=length<=full.shape[2]:
                    raise ValueError("Invalid full-rate video length")
                probe_kwargs={}
                if video_probe_seed_mode != "fixed":
                    probe_kwargs=derive_video_probe_seeds(video_probe_seed_mode,base_video_seed,
                        context["epoch"],context["batch_index"],i)
                indices=torch.arange(0,length,float(fps)/float(video_fps)).round().long().clamp(max=length-1).unique()
                sampled=full[i,:,:length].index_select(1,indices)
                key=(tuple(sampled.shape),probe_kwargs.get("noise_seed",base_video_seed),
                     probe_kwargs.get("timestep_seed",base_video_seed))
                buckets.setdefault(key,[]).append((i,sampled,_video_prompt(texts[i]),probe_kwargs))
            batched_priors={}
            for entries in buckets.values():
                for start in range(0,len(entries),prior_batch_size):
                    chunk=entries[start:start+prior_batch_size]
                    videos=torch.stack([entry[1] for entry in chunk])
                    prompts=[entry[2] for entry in chunk]
                    conditioned,unconditioned=client.score_with_prompts(videos,prompts,
                        reference_prompts="",**chunk[0][3])
                    conditioned,unconditioned=conditioned.reshape(-1),unconditioned.reshape(-1)
                    if conditioned.numel() != len(chunk) or unconditioned.numel() != len(chunk):
                        raise ValueError("Video prior must return one paired loss per clip")
                    probe_metadata=getattr(client,"last_score_metadata",{})
                    for slot,entry in enumerate(chunk):
                        batched_priors[entry[0]]=(conditioned[slot:slot+1],
                            unconditioned[slot:slot+1],entry[1].shape[1],entry[3],probe_metadata)

        for i,length in enumerate(lengths):
            length=int(length)
            if not 1<=length<=full.shape[2]:
                raise ValueError("Invalid full-rate video length")
            clip=full[i,:,:length]
            naturalness=torch.tensor(0.)
            alignment=torch.tensor(0.)
            temporal=torch.tensor(0.)
            contact=torch.tensor(0.)
            row={}
            if client is not None:
                if batched_priors is not None:
                    conditioned,unconditioned,input_frames,probe_kwargs,probe_metadata=batched_priors[i]
                    alignment=(unconditioned-conditioned)/unconditioned.clamp_min(relative_text_epsilon)
                    row["conditioned_video_loss"]=conditioned[0].detach()
                else:
                    probe_kwargs={}
                    if video_probe_seed_mode != "fixed":
                        probe_kwargs=derive_video_probe_seeds(video_probe_seed_mode,base_video_seed,
                            context["epoch"],context["batch_index"],i)
                    indices=torch.arange(0,length,float(fps)/float(video_fps)).round().long().clamp(max=length-1).unique()
                    sampled=clip.index_select(1,indices).unsqueeze(0)
                    if text_alignment_weight != 0:
                        prompt=_video_prompt(texts[i])
                        conditioned,unconditioned=client.score_with_prompts(sampled,[prompt],reference_prompts="",**probe_kwargs)
                        alignment=(unconditioned-conditioned)/unconditioned.clamp_min(relative_text_epsilon)
                        row["conditioned_video_loss"]=conditioned[0].detach()
                    else:
                        unconditioned=client.score(sampled,**probe_kwargs)
                    input_frames=len(indices)
                    probe_metadata=getattr(client,"last_score_metadata",{})
                naturalness=-unconditioned
                naturalness,alignment=naturalness.reshape(-1)[0].cpu(),alignment.reshape(-1)[0].cpu()
                row["unconditioned_video_loss"]=unconditioned[0].detach().cpu()
                row["video_prior_input_frames"]=torch.tensor(input_frames,dtype=torch.float32)
                probe_records.append({"mode":video_probe_seed_mode,"context":context,
                    "trajectory_index":i,"noise_seed":probe_kwargs.get("noise_seed",base_video_seed),
                    "timestep_seed":probe_kwargs.get("timestep_seed",base_video_seed),
                    "requested_timesteps":video_kwargs.get("timesteps"),
                    "evaluated_timesteps":probe_metadata.get("evaluated_timesteps"),
                    "denoising_trials_per_video":probe_metadata.get("denoising_trials_per_video")})
            if detector is not None:
                if auxiliary_futures is None:
                    temporal,contact,aux=_auxiliary(clip,
                        None if ground_masks is None else ground_masks[i,:length],length,detector)
                    row.update(aux)
                else:
                    # Do not join clip i here: finish *all* sequential GPU
                    # scoring before a slow first CPU clip can block it.
                    pending_rows.append((naturalness,alignment,row))
                    continue
            _record(naturalness,alignment,temporal,contact,row)
        if auxiliary_futures is not None:
            for i,(naturalness,alignment,row) in enumerate(pending_rows):
                temporal,contact,aux=auxiliary_futures[i].result()
                row.update(aux)
                _record(naturalness,alignment,temporal,contact,row)
        sample["paper_video_probe_records"]=probe_records
        return torch.stack(values).to(policy_device),{key:torch.stack(value).to(policy_device) for key,value in logs.items()}
    _fn.warm_texts=_warm_texts
    _fn.close=_close_auxiliary
    return _fn
