"""Stochastic DDIM transitions used by DDPO.

Deterministic transitions are sampled normally but receive the sentinel log
probability zero.  Callers must exclude them using ``ddim_stochastic_mask``:
Dirac transitions have no Gaussian density and cannot enter a likelihood ratio.
"""
import math
from typing import Optional, Tuple, Union

import torch
from diffusers.schedulers.scheduling_ddim import DDIMScheduler, DDIMSchedulerOutput
try:
    from diffusers.utils import randn_tensor
except ImportError:  # newer diffusers moved this helper
    from diffusers.utils.torch_utils import randn_tensor


def _left_broadcast(tensor, shape):
    assert tensor.ndim <= len(shape)
    return tensor.reshape(tensor.shape + (1,) * (len(shape) - tensor.ndim)).broadcast_to(shape)


def _alpha_products(scheduler, timestep, prev_timestep):
    alphas = scheduler.alphas_cumprod.to(timestep.device)
    alpha_t = alphas[timestep]
    # torch.where evaluates both branches: clamp only the gather index, never
    # prev_timestep itself, so the scheduler's final-alpha setting is respected.
    alpha_prev = torch.where(
        prev_timestep >= 0,
        alphas[prev_timestep.clamp(min=0)],
        torch.as_tensor(scheduler.final_alpha_cumprod, device=timestep.device, dtype=alphas.dtype),
    )
    return alpha_t, alpha_prev


def _get_variance(scheduler: DDIMScheduler, timestep, prev_timestep):
    alpha_t, alpha_prev = _alpha_products(scheduler, timestep, prev_timestep)
    return ((1 - alpha_prev) / (1 - alpha_t) * (1 - alpha_t / alpha_prev)).clamp(min=0)


def ddim_stochastic_mask(scheduler, timestep, eta=1.0):
    """Identify positive-variance transitions, retaining the scheduler boundary."""
    timestep = torch.as_tensor(timestep, dtype=torch.long)
    prev_timestep = timestep - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    return (eta > 0) & (_get_variance(scheduler, timestep, prev_timestep) > 0)


def ddim_step_with_logprob(
    scheduler: DDIMScheduler,
    model_output: torch.FloatTensor,
    timestep: Union[int, torch.LongTensor],
    sample: torch.FloatTensor,
    eta: float = 0.0,
    use_clipped_model_output: bool = False,
    generator=None,
    prev_sample: Optional[torch.FloatTensor] = None,
    logprob_reduction: str = "sum",
    return_stats: bool = False,
) -> Union[DDIMSchedulerOutput, Tuple[torch.FloatTensor, torch.FloatTensor]]:
    """Return the DDIM sample and its per-example Gaussian log density.

    ``sum`` computes the joint transition density in Eq. 1 of the paper.
    ``mean`` is retained explicitly for compatibility with historical DDPO runs.
    Zero-variance transitions return log probability zero as a sentinel; this
    value is not a density and must be masked out during policy optimization.
    """
    if not isinstance(scheduler, DDIMScheduler):
        raise TypeError("DDPO log-prob sampling requires diffusers.DDIMScheduler.")
    if scheduler.num_inference_steps is None:
        raise ValueError("Call scheduler.set_timesteps(...) first.")
    if eta < 0:
        raise ValueError("eta must be nonnegative; DDPO training requires eta > 0.")
    if logprob_reduction not in {"sum", "mean"}:
        raise ValueError("logprob_reduction must be 'sum' or 'mean'.")

    timestep = torch.as_tensor(timestep, device=sample.device, dtype=torch.long)
    if timestep.ndim == 0:
        timestep = timestep.expand(sample.shape[0])
    if timestep.shape != (sample.shape[0],):
        raise ValueError("timestep must be scalar or contain one timestep per example.")
    prev_timestep = timestep - scheduler.config.num_train_timesteps // scheduler.num_inference_steps
    alpha_t, alpha_prev = _alpha_products(scheduler, timestep, prev_timestep)
    alpha_prod_t = _left_broadcast(alpha_t, sample.shape)
    alpha_prod_t_prev = _left_broadcast(alpha_prev, sample.shape)
    beta_prod_t = 1 - alpha_prod_t

    prediction_type = scheduler.config.prediction_type
    if prediction_type == "epsilon":
        pred_original_sample = (sample - beta_prod_t.sqrt() * model_output) / alpha_prod_t.sqrt()
        pred_epsilon = model_output
    elif prediction_type == "sample":
        pred_original_sample = model_output
        pred_epsilon = (sample - alpha_prod_t.sqrt() * pred_original_sample) / beta_prod_t.sqrt()
    elif prediction_type == "v_prediction":
        pred_original_sample = alpha_prod_t.sqrt() * sample - beta_prod_t.sqrt() * model_output
        pred_epsilon = alpha_prod_t.sqrt() * model_output + beta_prod_t.sqrt() * sample
    else:
        raise ValueError(f"Unsupported prediction_type: {prediction_type}")

    if getattr(scheduler.config, "thresholding", False):
        pred_original_sample = scheduler._threshold_sample(pred_original_sample)
    elif scheduler.config.clip_sample:
        clip_range = getattr(scheduler.config, "clip_sample_range", 1.0)
        pred_original_sample = pred_original_sample.clamp(-clip_range, clip_range)

    variance = _get_variance(scheduler, timestep, prev_timestep)
    std_dev_t = _left_broadcast(eta * variance.sqrt(), sample.shape)
    if use_clipped_model_output:
        pred_epsilon = (sample - alpha_prod_t.sqrt() * pred_original_sample) / beta_prod_t.sqrt()

    direction_variance = 1 - alpha_prod_t_prev - std_dev_t**2
    if torch.any(direction_variance < -1e-6):
        raise ValueError("eta gives an invalid DDIM variance; use eta in [0, 1].")
    pred_sample_direction = direction_variance.clamp(min=0).sqrt() * pred_epsilon
    prev_sample_mean = alpha_prod_t_prev.sqrt() * pred_original_sample + pred_sample_direction

    if prev_sample is not None and generator is not None:
        raise ValueError("Pass either generator or prev_sample, not both.")
    if prev_sample is None:
        variance_noise = randn_tensor(
            model_output.shape, generator=generator,
            device=model_output.device, dtype=model_output.dtype,
        ) if eta > 0 else torch.zeros_like(model_output)
        prev_sample = prev_sample_mean + std_dev_t * variance_noise

    # Avoid evaluating 0/0 even on the masked deterministic branch, which can
    # otherwise yield NaN gradients through torch.where.
    safe_std = torch.where(std_dev_t > 0, std_dev_t, torch.ones_like(std_dev_t))
    log_prob = (
        -0.5 * ((prev_sample.detach() - prev_sample_mean) / safe_std).square()
        - safe_std.log() - 0.5 * math.log(2 * math.pi)
    )
    reduce_dims = tuple(range(1, log_prob.ndim))
    log_prob = getattr(log_prob, logprob_reduction)(dim=reduce_dims)
    is_stochastic = (eta > 0) & (variance > 0)
    log_prob = torch.where(is_stochastic, log_prob, torch.zeros_like(log_prob))
    if return_stats:
        return prev_sample.type(sample.dtype), log_prob, {
            "mean": prev_sample_mean, "std": std_dev_t,
            "stochastic_mask": is_stochastic,
        }
    return prev_sample.type(sample.dtype), log_prob


def gaussian_transition_kl(mean, reference_mean, std, reduction="sum"):
    """Exact per-example KL of equal-covariance Gaussian transitions.

    Unlike squared sampled log-density differences, this quantity is independent
    of the sampled next action. Deterministic transitions must be excluded.
    ``sum`` is joint Gaussian KL; ``mean`` is explicitly per-coordinate scaling.
    """
    if mean.shape != reference_mean.shape or mean.ndim < 2:
        raise ValueError("Expected matching transition means [batch,...]")
    if reduction not in ("sum", "mean"):
        raise ValueError("KL reduction must be sum or mean")
    dtype = torch.float64 if mean.dtype == torch.float64 or reference_mean.dtype == torch.float64 else torch.float32
    mean, reference_mean = mean.to(dtype), reference_mean.to(dtype)
    std = torch.as_tensor(std, device=mean.device, dtype=dtype)
    if std.shape == (len(mean),):
        std = _left_broadcast(std, mean.shape)
    else:
        std = torch.broadcast_to(std, mean.shape)
    if not torch.isfinite(mean).all() or not torch.isfinite(reference_mean).all() or not torch.isfinite(std).all():
        raise ValueError("Gaussian KL requires finite means and standard deviations")
    if (std <= 0).any():
        raise ValueError("Gaussian KL requires positive variance; exclude deterministic transitions")
    terms = .5 * ((mean-reference_mean)/std).square()
    return getattr(terms, reduction)(dim=tuple(range(1, terms.ndim)))
