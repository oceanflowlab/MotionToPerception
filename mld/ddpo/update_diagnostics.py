"""Post-optimizer replay on the same stored stochastic transitions."""
import math
import torch
from mld.ddpo.ddim_with_logprob import ddim_step_with_logprob, gaussian_transition_kl
from mld.ddpo.text_pipeline import predict_noise_text


@torch.no_grad()
def evaluate_update_probe(model, samples, base_denoiser, num_train_timesteps,
                          train_batch_size, eta, use_cfg=True):
    """Measure actual post-update joint KL; training pre-step ratios are not it.

    The old means/stds originate from the rollout itself, not from a network
    already modified during minibatch updates. No draws or RNG changes occur.
    """
    if "old_transition_means" not in samples or "old_transition_stds" not in samples:
        raise ValueError("Post-update diagnostics require stats saved by the original rollout")
    if model.denoiser.training or (base_denoiser is not None and base_denoiser.training):
        raise ValueError("Replay diagnostics require deterministic network eval mode")
    batch = len(samples["lengths"])
    steps = min(num_train_timesteps, samples["timesteps"].shape[1])
    if batch < 1 or steps < 1 or train_batch_size < 1:
        raise ValueError("Empty update probe")
    policy_kl, reference_kl, logratio = [], [], []
    for start in range(0, batch, train_batch_size):
        stop = min(start+train_batch_size, batch)
        lengths = samples["lengths"][start:stop].cpu().tolist()
        conditional = samples["cond_embeds"][start:stop]
        unconditional = samples.get("uncond_embeds")
        unconditional = None if unconditional is None else unconditional[start:stop]
        for step in range(steps):
            state = samples["latents"][start:stop, step]
            timestep = samples["timesteps"][start:stop, step]
            action = samples["next_latents"][start:stop, step]
            output = predict_noise_text(model, state, timestep, conditional, unconditional, lengths, use_cfg=use_cfg)
            _, density, stats = ddim_step_with_logprob(model.scheduler, output, timestep, state,
                eta=eta, prev_sample=action, logprob_reduction="sum", return_stats=True)
            old_std = samples["old_transition_stds"][start:stop, step]
            if not torch.allclose(stats["std"], old_std):
                raise ValueError("Replay changed the rollout Gaussian variance")
            policy_kl.append(gaussian_transition_kl(stats["mean"],
                samples["old_transition_means"][start:stop, step], old_std))
            # Original training supports legacy per-coordinate log densities;
            # recompute the old joint density from its stored Gaussian stats so
            # this diagnostic's delta always has joint-density units.
            old_mean = samples["old_transition_means"][start:stop, step]
            old_density = (-.5*((action-old_mean)/old_std).square() - old_std.log()
                           -.5*math.log(2*math.pi)).flatten(1).sum(1)
            logratio.append(density-old_density)
            if base_denoiser is not None:
                base_output = predict_noise_text(model, state, timestep, conditional, unconditional,
                    lengths, use_cfg=use_cfg, denoiser=base_denoiser)
                _, _, base_stats = ddim_step_with_logprob(model.scheduler, base_output, timestep, state,
                    eta=eta, prev_sample=action, logprob_reduction="sum", return_stats=True)
                reference_kl.append(gaussian_transition_kl(stats["mean"], base_stats["mean"], old_std))
    values, deltas = torch.cat(policy_kl), torch.cat(logratio)
    output = {"post_update_policy_kl": float(values.mean()), "post_update_policy_kl_max": float(values.max()),
              "post_update_delta_logp_mean": float(deltas.mean()),
              "post_update_delta_logp_std": float(deltas.std(unbiased=False)),
              "post_update_stochastic_transitions": batch*steps,
              "post_update_independent_motions": batch}
    if reference_kl:
        output["post_update_reference_kl"] = float(torch.cat(reference_kl).mean())
    return output
