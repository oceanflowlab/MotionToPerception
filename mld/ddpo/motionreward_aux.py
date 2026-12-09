"""Differentiable MotionReward gradient auxiliary for four-RGB terminal DDPO.

The caller has already accumulated the paper PPO + reference gradients. This
module does not change that reward/advantage or perform an optimizer step. A
fresh eta-zero trajectory supplies selected late-step pred_x0 observations;
each transition is detached before the next step. Selected-step reward gradients
are averaged, then scaled to ``mr_ratio * ||paper_gradient||`` before addition.

JSON example (all paths may be relative to this configuration file):
  {"python": "/path/to/motionreward_cpu_python", "config": "worker.json",
   "worker_script": "motionreward_bridge.py", "mr_ratio": 0.5,
   "max_conditions": 16, "num_inference_steps": 50,
   "gradient_span": 10, "gradient_steps": 2, "gradient_selection": "spread", "use_cfg": true,
   "time_scale_compensation": "none"}

Optional ``ddim_x0`` compensation divides each selected-step surrogate by the
native unclipped x0 Jacobian magnitude with respect to the model prediction
(minimum 1e-4). This changes time weighting of the auxiliary gradient, never
the actual MotionReward observations or the outer gradient-norm matching.
Optional ``gradient_selection=uniform_one`` requires ``gradient_steps=1`` and
draws one index uniformly from the final ``gradient_span`` transitions using
the checkpointed global CPU Torch RNG. Default ``spread`` consumes no RNG.

The worker configuration retains retrieval + paired TRAIN M2M posterior-mean
reward. M2M uses the real stored normalized TRAIN reference_motion; no added
supervised GT, VAE-anchor, or evaluator loss is used. No private active random
generator is introduced: fresh policy noise uses the checkpointed global Torch
RNG. The CPU worker must select means, so its unused internal rsample draws do
not affect the selected reward or feature gradient.
"""
import copy
import importlib.util
import json
import math
from pathlib import Path

import torch


def _gradient_norm(gradients):
    norms = [float(torch.linalg.vector_norm(value.detach().float()))
             for value in gradients if value is not None]
    norm = math.hypot(*norms) if norms else 0.
    if not math.isfinite(norm):
        raise RuntimeError('Nonfinite denoiser gradient norm')
    return norm


def _ddim_x0_coefficient(scheduler, timestep):
    """Absolute native DDIM d(pred_x0)/d(model_output), before clipping."""
    alpha = float(scheduler.alphas_cumprod[int(timestep)].detach())
    if not math.isfinite(alpha) or not 0. < alpha <= 1.:
        raise ValueError('DDIM x0 compensation requires alpha_cumprod in (0,1]')
    prediction_type = scheduler.config.prediction_type
    if prediction_type == 'epsilon':
        return math.sqrt((1. - alpha) / alpha)
    if prediction_type == 'v_prediction':
        return math.sqrt(1. - alpha)
    if prediction_type == 'sample':
        return 1.
    raise ValueError('Unsupported native DDIM prediction type for x0 compensation: ' + str(prediction_type))


def _merge_gradients(parameters, paper_gradients, ratio, epsilon=1e-12):
    """Combine actual parameter gradients, treating None as a zero vector."""
    auxiliary = [parameter.grad for parameter in parameters]
    paper_norm, auxiliary_norm = _gradient_norm(paper_gradients), _gradient_norm(auxiliary)
    dot = sum(float((left.detach().float() * right.detach().float()).sum())
              for left, right in zip(paper_gradients, auxiliary)
              if left is not None and right is not None)
    if not math.isfinite(dot):
        raise RuntimeError('Nonfinite paper/MotionReward gradient dot product')
    scale = ratio * paper_norm / auxiliary_norm if paper_norm > epsilon and auxiliary_norm > epsilon else 0.
    cosine = dot / (paper_norm * auxiliary_norm) if paper_norm > epsilon and auxiliary_norm > epsilon else 0.
    for parameter, paper, extra in zip(parameters, paper_gradients, auxiliary):
        if paper is None:
            parameter.grad = extra.detach().mul(scale) if extra is not None and scale else None
        elif extra is None or not scale:
            parameter.grad = paper
        else:
            parameter.grad = paper.add(extra.detach(), alpha=scale)
    return {'paper_grad_norm': paper_norm, 'mr_grad_norm': auxiliary_norm,
        'scale': scale, 'cosine': max(-1., min(1., cosine)),
        'weighted_mr_grad_norm': scale * auxiliary_norm,
        'combined_grad_norm': _gradient_norm([parameter.grad for parameter in parameters]),
        'ratio': float(ratio)}


def _gradient_positions(count, span, gradient_steps, selection):
    first = count - span
    if selection == 'uniform_one':
        return [int(torch.randint(first, count, (1,), device='cpu').item())]
    return ([first] if gradient_steps == 1 else [
        first + (index * (span - 1) + (gradient_steps - 1) // 2) // (gradient_steps - 1)
        for index in range(gradient_steps)])


class MotionRewardAuxiliary:
    def __init__(self, config_path):
        path = Path(config_path).resolve()
        options = json.loads(path.read_text())
        allowed = {'python', 'config', 'worker_script', 'mr_ratio', 'max_conditions',
                   'num_inference_steps', 'gradient_span', 'gradient_steps', 'use_cfg',
                   'time_scale_compensation', 'gradient_selection'}
        if set(options) - allowed:
            raise ValueError('Unknown MotionReward auxiliary settings: ' + ', '.join(sorted(set(options) - allowed)))
        self.ratio = float(options.get('mr_ratio', .5))
        self.max_conditions = options.get('max_conditions', 16)
        self.steps = options.get('num_inference_steps', 50)
        self.span = options.get('gradient_span', 10)
        self.gradient_steps = options.get('gradient_steps', 2)
        self.gradient_selection = options.get('gradient_selection', 'spread')
        self.use_cfg = options.get('use_cfg', True)
        self.time_scale_compensation = options.get('time_scale_compensation', 'none')
        if not math.isfinite(self.ratio) or self.ratio < 0:
            raise ValueError('mr_ratio must be finite and nonnegative')
        for name, value in (('max_conditions', self.max_conditions), ('num_inference_steps', self.steps),
                            ('gradient_span', self.span), ('gradient_steps', self.gradient_steps)):
            if type(value) is not int or value < 1:
                raise ValueError(name + ' must be a positive integer')
        if self.max_conditions > 16 or not 1 <= self.gradient_steps <= self.span <= self.steps:
            raise ValueError('Require max_conditions<=16 and gradient_steps<=gradient_span<=num_inference_steps')
        if self.gradient_selection not in ('spread', 'uniform_one'):
            raise ValueError('gradient_selection must be spread or uniform_one')
        if self.gradient_selection == 'uniform_one' and self.gradient_steps != 1:
            raise ValueError('gradient_selection=uniform_one requires gradient_steps=1')
        if self.gradient_selection == 'spread' and self.gradient_steps == 1 and self.span != 1:
            raise ValueError('A single selected step requires gradient_span=1')
        if type(self.use_cfg) is not bool:
            raise ValueError('use_cfg must be boolean')
        if self.time_scale_compensation not in ('none', 'ddim_x0'):
            raise ValueError('time_scale_compensation must be none or ddim_x0')

        def resolve(value):
            candidate = Path(value)
            return str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())

        worker_script = resolve(options['worker_script'])
        worker_config = resolve(options['config'])
        worker_options = json.loads(Path(worker_config).read_text())
        posterior_samples = worker_options.get('gradient_posterior_samples', 0)
        if type(posterior_samples) is not int or posterior_samples != 0 or \
                worker_options.get('gradient_quality_posterior', 'mean') != 'mean' or \
                worker_options.get('gradient_retrieval_objective', 'cosine') != 'cosine':
            raise ValueError('Reproducible MR auxiliary requires deterministic posterior means and cosine retrieval')
        self.options = {**options, 'python': resolve(options['python']),
            'config': worker_config, 'worker_script': worker_script,
            'mr_ratio': self.ratio, 'max_conditions': self.max_conditions,
            'num_inference_steps': self.steps, 'gradient_span': self.span,
            'gradient_steps': self.gradient_steps, 'use_cfg': self.use_cfg,
            'time_scale_compensation': self.time_scale_compensation,
            'gradient_selection': self.gradient_selection}
        self.worker_options = worker_options
        # Import only the existing RPC client/factory here. Its worker sets
        # CUDA_VISIBLE_DEVICES='' and runs the actual frozen scorer on CPU.
        spec = importlib.util.spec_from_file_location('_mld_motionreward_aux_bridge', worker_script)
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        self.reward = bridge.motionreward_reward(python=self.options['python'],
            config=worker_config, worker_script=worker_script)
        self.closed = False

    def state_dict(self):
        # Caches do not change posterior-mean scores. No random stream/counter
        # beyond the trainer's global Torch RNG needs restoration.
        return {'version': 1, 'options': self.options, 'worker_options': self.worker_options}

    def load_state_dict(self, state):
        state = copy.deepcopy(state)
        if isinstance(state, dict) and isinstance(state.get('options'), dict):
            state['options'].setdefault('time_scale_compensation', 'none')
            state['options'].setdefault('gradient_selection', 'spread')
        if state != self.state_dict():
            raise ValueError('MotionReward auxiliary settings changed on resume')

    def close(self):
        if not self.closed:
            self.reward.close()
            self.closed = True

    def combine_gradients(self, model, sample, texts, lengths):
        if self.closed:
            raise RuntimeError('MotionReward auxiliary is closed')
        if torch.is_inference_mode_enabled():
            raise RuntimeError('MotionReward auxiliary needs autograd outside inference_mode')
        texts, lengths = list(texts), [int(value) for value in lengths]
        count = len(texts)
        groups = sample.get('condition_group_ids')
        if torch.is_tensor(groups):
            groups = groups.detach().cpu().tolist()
        if groups is None or len(groups) != count or len(lengths) != count:
            raise ValueError('Require aligned complete motion conditions and condition_group_ids')
        selected, seen = [], {}
        for index, group in enumerate(groups):
            condition = (texts[index], lengths[index])
            if group in seen and seen[group] != condition:
                raise ValueError('A condition group changed text or length')
            if group not in seen and len(selected) < self.max_conditions:
                selected.append(index)
            seen[group] = condition
        if not selected or any(lengths[index] < 1 for index in selected):
            raise ValueError('Need nonempty valid auxiliary conditions')
        reference = sample.get('reference_motion')
        if not torch.is_tensor(reference) or reference.ndim != 3 or reference.shape[0] != count or reference.shape[-1] != 263:
            raise ValueError('MR paired TRAIN M2M requires actual normalized sample.reference_motion [B,T,263]')
        selected_lengths = [lengths[index] for index in selected]
        if max(selected_lengths) > reference.shape[1]:
            raise ValueError('Actual TRAIN reference is shorter than its condition')
        selected_texts = [texts[index] for index in selected]
        parameters = list(model.denoiser.parameters())
        if not parameters:
            raise ValueError('Policy has no denoiser parameters')
        device, dtype = parameters[0].device, parameters[0].dtype
        indices = torch.tensor(selected, dtype=torch.long, device=device)

        def cached(name):
            value = sample.get(name)
            if value is None:
                return None
            if value.shape[0] != count:
                raise ValueError('Cached text embeddings are not motion-aligned')
            return value.index_select(0, indices.to(value.device)).detach().to(device)

        condition, unconditional = cached('cond_embeds'), cached('uncond_embeds')
        if condition is None or (self.use_cfg and model.guidance_scale > 1. and unconditional is None):
            raise ValueError('Require the matching cached conditional/unconditional embeddings; CLIP is not re-encoded')
        reference = reference.index_select(0, indices.to(reference.device))[:, :max(selected_lengths)].detach()
        if not torch.isfinite(reference).all():
            raise ValueError('Nonfinite actual TRAIN M2M reference')
        batch = {'motion': reference, 'text': selected_texts, 'length': selected_lengths}
        paper_gradients = [None if parameter.grad is None else parameter.grad.detach().clone()
                           for parameter in parameters]
        _gradient_norm(paper_gradients)
        modes = [(module, module.training) for module in model.modules()]
        vae_flags = [(parameter, parameter.requires_grad) for parameter in model.vae.parameters()]
        from mld.ddpo.text_pipeline import predict_noise_text
        # A separate scheduler prevents set_timesteps/step from altering the
        # paper transition-density replay state on model.scheduler.
        scheduler = copy.deepcopy(model.scheduler)
        scheduler.set_timesteps(self.steps)
        timesteps = scheduler.timesteps.to(device)
        positions = _gradient_positions(len(timesteps), self.span, self.gradient_steps, self.gradient_selection)
        if len(timesteps) != self.steps or len(set(positions)) != self.gradient_steps:
            raise ValueError('Native scheduler did not provide the configured late-step selection')
        enabled_positions = set(positions)
        observed = {}
        time_scale_factors = []
        try:
            for parameter in parameters:
                parameter.grad = None
            model.eval()
            for parameter, _ in vae_flags:
                parameter.requires_grad_(False)
            self.reward.warm_texts(selected_texts)
            size = len(selected)
            latent = torch.randn(size, model.latent_dim[0], model.latent_dim[-1],
                device=device, dtype=dtype) * scheduler.init_noise_sigma
            for index, timestep in enumerate(timesteps):
                enabled = index in enabled_positions
                with torch.set_grad_enabled(enabled):
                    noise = predict_noise_text(model, latent, timestep.expand(size), condition,
                        unconditional, selected_lengths, use_cfg=self.use_cfg)
                    transition = scheduler.step(noise, int(timestep), latent, eta=0.)
                    following = transition.prev_sample.detach()
                    if enabled:
                        # Frozen VAE parameters still permit d(features)/d(z).
                        features = model.vae.decode(transition.pred_original_sample.permute(1, 0, 2), selected_lengths)
                        measured = self.reward.score_with_gradient(batch, {'features': features,
                            'lengths': torch.tensor(selected_lengths, device=device), 'texts': selected_texts})
                        gradient = measured['gradient'].detach().to(features)
                        if gradient.shape != features.shape or not torch.isfinite(gradient).all() or not features.requires_grad:
                            raise RuntimeError('Invalid real MotionReward feature gradient or disconnected VAE decode')
                        if self.time_scale_compensation == 'ddim_x0':
                            divisor = max(_ddim_x0_coefficient(scheduler, timestep), 1e-4)
                            loss = -(features * gradient).sum() / divisor / (size * self.gradient_steps)
                            time_scale_factors.append(1. / divisor)
                        else:
                            # Keep the default arithmetic identical to the
                            # original uncompensated auxiliary implementation.
                            loss = -(features * gradient).sum() / (size * self.gradient_steps)
                            time_scale_factors.append(1.)
                        loss.backward()
                        for key in ('reward', 'retrieval', 'm2m'):
                            if key in measured:
                                value = measured[key].detach().float().mean()
                                if not torch.isfinite(value):
                                    raise RuntimeError('Nonfinite MotionReward observation')
                                observed[key] = observed.get(key, 0.) + float(value) / self.gradient_steps
                        del features, measured, gradient, loss
                latent = following
                del noise, transition
            metrics = _merge_gradients(parameters, paper_gradients, self.ratio)
            metrics.update(aux_motions=float(size), gradient_steps=float(self.gradient_steps),
                gradient_span=float(self.span), denoising_steps=float(self.steps),
                first_gradient_index=float(positions[0]), last_gradient_index=float(positions[-1]),
                gradient_selection_uniform_one=float(self.gradient_selection == 'uniform_one'),
                selected_gradient_index=float(positions[0]) if self.gradient_selection == 'uniform_one' else -1.,
                paired_train_m2m=1.,
                time_scale_compensation_enabled=float(self.time_scale_compensation == 'ddim_x0'),
                time_scale_factor_mean=sum(time_scale_factors) / len(time_scale_factors),
                time_scale_factor_min=min(time_scale_factors),
                time_scale_factor_max=max(time_scale_factors))
            metrics.update({'mr_' + key: value for key, value in observed.items()})
            return metrics
        except Exception:
            for parameter, paper in zip(parameters, paper_gradients):
                parameter.grad = paper
            raise
        finally:
            for parameter, requires_grad in vae_flags:
                parameter.requires_grad_(requires_grad)
            for module, training in modes:
                module.training = training
