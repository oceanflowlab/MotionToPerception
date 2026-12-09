import inspect

import torch

from mld.ddpo.ddim_with_logprob import ddim_step_with_logprob


def move_batch_to_device(batch, device):
    moved = {}
    for key, value in batch.items():
        moved[key] = value.to(device) if torch.is_tensor(value) else value
    return moved


def lengths_as_list(lengths):
    if torch.is_tensor(lengths):
        return lengths.detach().cpu().tolist()
    return list(lengths)


def prepare_action_condition(model, actions, use_cfg=True):
    if model.condition != "action":
        raise ValueError("This DDPO pipeline is for action-conditioned MLD models.")
    if use_cfg and model.guidance_scale > 1.0:
        return torch.cat((torch.zeros_like(actions), actions), dim=0)
    return actions


def predict_noise(model, latents, timesteps, cond_emb, lengths, use_cfg=True, guidance_scale=None):
    if use_cfg and model.guidance_scale > 1.0:
        latent_model_input = torch.cat([latents] * 2, dim=0)
        lengths_model = lengths_as_list(lengths) * 2
        timesteps = torch.cat([timesteps] * 2, dim=0)
    else:
        latent_model_input = latents
        lengths_model = lengths_as_list(lengths)

    noise_pred = model.denoiser(
        sample=latent_model_input,
        timestep=timesteps,
        encoder_hidden_states=cond_emb,
        lengths=lengths_model,
        return_dict=False,
    )[0]

    if use_cfg and model.guidance_scale > 1.0:
        noise_pred_uncond, noise_pred_action = noise_pred.chunk(2)
        scale = model.guidance_scale if guidance_scale is None else guidance_scale
        noise_pred = noise_pred_uncond + scale * (noise_pred_action - noise_pred_uncond)
    return noise_pred


@torch.no_grad()
def sample_action_with_logprob(
    model,
    batch,
    num_inference_steps=None,
    eta=None,
    use_cfg=True,
    decode=True,
):
    """Generate action-conditioned motion latents and collect DDPO trajectory data."""
    actions = batch["action"].to(model.device)
    lengths = lengths_as_list(batch["length"])
    batch_size = actions.shape[0]
    dtype = next(model.denoiser.parameters()).dtype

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

    cond_emb = prepare_action_condition(model, actions, use_cfg=use_cfg)
    all_latents = [latents]
    all_log_probs = []
    for timestep in timesteps:
        t_batch = timestep.expand(batch_size)
        noise_pred = predict_noise(model, latents, t_batch, cond_emb, lengths, use_cfg=use_cfg)
        latents, log_prob = ddim_step_with_logprob(
            model.scheduler,
            noise_pred,
            t_batch,
            latents,
            **extra_step_kwargs,
        )
        all_latents.append(latents)
        all_log_probs.append(log_prob)

    result = {
        "actions": actions.detach(),
        "lengths": torch.as_tensor(lengths, device=model.device, dtype=torch.long),
        "timesteps": timesteps.repeat(batch_size, 1).detach(),
        "latents": torch.stack(all_latents, dim=1).detach(),
        "log_probs": torch.stack(all_log_probs, dim=1).detach(),
        "features": None,
        "joints": None,
    }

    if decode:
        z = latents.permute(1, 0, 2)
        if model.vae_type in ["mld", "vposert", "actor"]:
            features = model.vae.decode(z, lengths)
        elif model.vae_type == "no":
            features = z.permute(1, 0, 2)
        else:
            raise TypeError("Unsupported VAE type for DDPO sampling.")
        result["features"] = features.detach()
        if model.condition == "action" and "mask" in batch:
            result["joints"] = model.feats2joints(features.detach(), batch["mask"].to(model.device))

    return result
