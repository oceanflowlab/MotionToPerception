import inspect

import torch

from mld.ddpo.ddim_with_logprob import ddim_step_with_logprob, ddim_stochastic_mask
from mld.ddpo.action_pipeline import lengths_as_list, move_batch_to_device


def _encode_text_condition(model, texts, use_cfg=True):
    if model.condition not in ["text", "text_uncond"]:
        raise ValueError(f"Text DDPO requires condition text/text_uncond, got {model.condition}")
    if use_cfg and model.guidance_scale > 1.0:
        uncond_tokens = [""] * len(texts)
        if model.condition == "text":
            cond_tokens = list(texts)
        else:
            cond_tokens = uncond_tokens
        tokens = uncond_tokens + cond_tokens
        embeds = model.text_encoder(tokens)
        uncond_embeds, cond_embeds = embeds.chunk(2, dim=0)
        return cond_embeds, uncond_embeds
    return model.text_encoder(texts), None


def predict_noise_text(model, latents, timesteps, cond_embeds, uncond_embeds, lengths, use_cfg=True, guidance_scale=None, denoiser=None):
    if use_cfg and model.guidance_scale > 1.0:
        latent_model_input = torch.cat([latents] * 2, dim=0)
        lengths_model = lengths_as_list(lengths) * 2
        timesteps = torch.cat([timesteps] * 2, dim=0)
        encoder_hidden_states = torch.cat([uncond_embeds, cond_embeds], dim=0)
    else:
        latent_model_input = latents
        lengths_model = lengths_as_list(lengths)
        encoder_hidden_states = cond_embeds

    denoiser = model.denoiser if denoiser is None else denoiser
    noise_pred = denoiser(
        sample=latent_model_input,
        timestep=timesteps,
        encoder_hidden_states=encoder_hidden_states,
        lengths=lengths_model,
        return_dict=False,
    )[0]

    if use_cfg and model.guidance_scale > 1.0:
        noise_pred_uncond, noise_pred_text = noise_pred.chunk(2)
        scale = model.guidance_scale if guidance_scale is None else guidance_scale
        noise_pred = noise_pred_uncond + scale * (noise_pred_text - noise_pred_uncond)
    return noise_pred


@torch.no_grad()
def sample_text_with_logprob(
    model,
    batch,
    num_inference_steps=None,
    eta=None,
    use_cfg=True,
    decode=True,
    logprob_reduction="sum",
    collect_transition_stats=False,
):
    texts = list(batch["text"])
    lengths = lengths_as_list(batch["length"])
    batch_size = len(texts)
    dtype = next(model.denoiser.parameters()).dtype

    cond_embeds, uncond_embeds = _encode_text_condition(model, texts, use_cfg=use_cfg)
    cond_embeds = cond_embeds.to(model.device)
    if uncond_embeds is not None:
        uncond_embeds = uncond_embeds.to(model.device)

    if model.vae_type == "no":
        latent_shape = (batch_size, max(lengths), model.cfg.DATASET.NFEATS)
    else:
        latent_shape = (batch_size, model.latent_dim[0], model.latent_dim[-1])
    latents = torch.randn(latent_shape, device=model.device, dtype=dtype) * model.scheduler.init_noise_sigma

    steps = num_inference_steps or model.cfg.model.scheduler.num_inference_timesteps
    eta = model.cfg.model.scheduler.eta if eta is None else eta
    model.scheduler.set_timesteps(steps)
    timesteps = model.scheduler.timesteps.to(model.device)

    extra_step_kwargs = {}
    if "eta" in set(inspect.signature(model.scheduler.step).parameters.keys()):
        extra_step_kwargs["eta"] = eta

    all_latents = [latents]
    all_log_probs = []
    all_means, all_stds = [], []
    for timestep in timesteps:
        t_batch = timestep.expand(batch_size)
        noise_pred = predict_noise_text(
            model,
            latents,
            t_batch,
            cond_embeds,
            uncond_embeds,
            lengths,
            use_cfg=use_cfg,
        )
        transition = ddim_step_with_logprob(
            model.scheduler,
            noise_pred,
            t_batch,
            latents,
            logprob_reduction=logprob_reduction,
            **extra_step_kwargs,
            **({"return_stats": True} if collect_transition_stats else {}),
        )
        latents, log_prob = transition[:2]
        if collect_transition_stats:
            all_means.append(transition[2]["mean"].detach())
            all_stds.append(transition[2]["std"].detach())
        all_latents.append(latents)
        all_log_probs.append(log_prob)

    result = {
        "texts": texts,
        "lengths": torch.as_tensor(lengths, device=model.device, dtype=torch.long),
        "cond_embeds": cond_embeds.detach(),
        "uncond_embeds": None if uncond_embeds is None else uncond_embeds.detach(),
        "timesteps": timesteps.repeat(batch_size, 1).detach(),
        "latents": torch.stack(all_latents, dim=1).detach(),
        "log_probs": torch.stack(all_log_probs, dim=1).detach(),
        "stochastic_mask": ddim_stochastic_mask(model.scheduler, timesteps, eta).detach(),
        "features": None,
        "joints": None,
    }
    if collect_transition_stats:
        result["transition_means"] = torch.stack(all_means, dim=1)
        result["transition_stds"] = torch.stack(all_stds, dim=1)

    if decode:
        z = latents.permute(1, 0, 2)
        if model.vae_type in ["mld", "vposert", "actor"]:
            features = model.vae.decode(z, lengths)
        elif model.vae_type == "no":
            features = z.permute(1, 0, 2)
        else:
            raise TypeError("Unsupported VAE type for DDPO sampling.")
        result["features"] = features.detach()
        if hasattr(model, "feats2joints"):
            result["joints"] = model.feats2joints(features.detach())

    return result
