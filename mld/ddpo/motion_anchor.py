"""Optional train-pair motion anchor for the explicitly extended FID study.

This is additional supervision, not one of the manuscript's four video rewards.
It uses the frozen motion VAE, never the FID/retrieval evaluation encoder.
"""
import math
import torch
import torch.nn.functional as F


def _posterior_mean(vae, features, lengths):
    if vae.training or any(parameter.requires_grad for parameter in vae.parameters()):
        raise ValueError("The motion anchor requires a frozen VAE in eval mode")
    device = features.device
    devices = [device.index if device.index is not None else torch.cuda.current_device()] if device.type == "cuda" else []
    # MLD's encode() calls rsample even when we only need its distribution.
    # Restore RNG so reward evaluation cannot change later policy draws.
    with torch.no_grad(), torch.random.fork_rng(devices=devices):
        # Native MLD constructs its attention mask to max(lengths).
        _, posterior = vae.encode(features[:, :max(lengths)], lengths)
        mean = posterior.mean
    if mean.ndim != 3 or mean.shape[1] != len(features):
        raise ValueError("Expected MLD posterior mean [latent_tokens,batch,latent_dim]")
    return mean.permute(1, 0, 2).flatten(1).detach()


def paired_motion_anchor(model, batch, sample, norm_weight=.1, epsilon=1e-8):
    """Match full-feature motion representations to paired training motions.

    Cosine measures direction; a log-norm penalty also constrains radial drift.
    Both embeddings see all decoded channels, including rotation and velocity.
    No framewise L2 alignment, FID encoder, or evaluation-set target is used.
    """
    if not math.isfinite(norm_weight) or norm_weight < 0 or epsilon <= 0:
        raise ValueError("Invalid motion-anchor scale or epsilon")
    prediction = sample.get("features")
    if prediction is None or "motion" not in batch or not hasattr(model, "vae"):
        raise ValueError("Motion anchor needs decoded features, paired training motion and the frozen VAE")
    reference = batch["motion"].to(device=prediction.device, dtype=prediction.dtype)
    lengths = sample.get("lengths", batch.get("length"))
    lengths = lengths.detach().cpu().tolist() if torch.is_tensor(lengths) else list(lengths)
    if prediction.ndim != 3 or reference.ndim != 3 or prediction.shape[0] != reference.shape[0] or prediction.shape[2] != reference.shape[2]:
        raise ValueError("Expected compatible normalized full-feature motion batches [B,T,F]")
    if len(lengths) != len(prediction) or any(length < 1 or length > min(prediction.shape[1], reference.shape[1]) for length in lengths):
        raise ValueError("Anchor lengths must cover exactly the valid paired motions")
    predicted_mean = _posterior_mean(model.vae, prediction, lengths)
    reference_mean = _posterior_mean(model.vae, reference, lengths)
    if not torch.isfinite(predicted_mean).all() or not torch.isfinite(reference_mean).all():
        raise FloatingPointError("Nonfinite motion-anchor embedding")
    predicted_norm = predicted_mean.norm(dim=1)
    reference_norm = reference_mean.norm(dim=1)
    if (predicted_norm <= epsilon).any() or (reference_norm <= epsilon).any():
        raise ValueError("A zero-norm motion embedding has no usable cosine anchor")
    cosine = F.cosine_similarity(predicted_mean, reference_mean, dim=1, eps=epsilon)
    norm_penalty = (predicted_norm.log()-reference_norm.log()).square()
    reward = cosine - norm_weight * norm_penalty
    return reward.detach(), {"motion_anchor_cosine": cosine.detach(),
                             "motion_anchor_log_norm_penalty": norm_penalty.detach(),
                             "motion_anchor_reward": reward.detach()}


def add_paired_motion_anchor(base_reward, weight, norm_weight=.1):
    if not math.isfinite(weight) or weight <= 0:
        raise ValueError("An explicitly enabled motion-anchor weight must be finite and positive")

    def reward(model, batch, sample):
        original, metrics = base_reward(model, batch, sample)
        anchor, anchor_metrics = paired_motion_anchor(model, batch, sample, norm_weight=norm_weight)
        combined = original + weight * anchor.to(original.device)
        return combined, {**metrics, **anchor_metrics,
                          "motion_anchor_weight": torch.full_like(anchor, weight)}

    if hasattr(base_reward, "warm_texts"):
        reward.warm_texts = base_reward.warm_texts
    if hasattr(base_reward, "close"):
        reward.close = base_reward.close
    reward.method_metadata = {"method_family": "fid_target_extension",
        "supervision": "paired training motion; frozen MLD VAE posterior means",
        "uses_FID_encoder": False, "manuscript_four_reward_only": False}
    return reward
