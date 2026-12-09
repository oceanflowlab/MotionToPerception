"""Alternating MotionReward Adam updates after each four-RGB PPO round.

Supports configurable gradient windows, micro-batching, and learning-rate schedules.
"""
import copy
import importlib.util
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F


class AlternatingMotionRewardAuxiliary:
    update_mode = 'alternating_adam'

    def __init__(self, config_path, model, reference_denoiser, datamodule=None):
        path = Path(config_path).resolve()
        options = json.loads(path.read_text())
        defaults = {
            'update_mode': self.update_mode,
            'batch_size': 4,
            'micro_batch_size': None,
            'batches_per_round': 4,
            'learning_rate': 3e-6,
            'lr_scheduler': 'constant_warmup',
            'total_lr_updates': 0,
            'min_lr_ratio': 0.0,
            'warmup_updates': 20,
            'reference_noise_mse_weight': 0.1,
            'adam_weight_decay': 1e-4,
            'max_grad_norm': 1.0,
            'num_inference_steps': 50,
            'gradient_span': 10,
            'gradient_steps': 10,
            'unroll_mode': 'detached',
            'draft_k': 50,
            'draft_lv_draws': 4,
            'draft_worst_k': 1,
            'dpo_k': 8,
            'dpo_beta': 500.0,
            'dpo_sft_weight': 0.25,
            'dpo_t_draws': 4,
            'dpo_auth_scale': 0.01,
            'dpo_critic_scale': 0.0,
            'dpo_m2m_scale': 0.0,
            'dpo_min_margin': 0.01,
            'dpo_update_anchor_every_round': False,
            'dpo_use_cfg': False,
            'dpo_detach_uncond': True,
            'grpo_eta': 0.5,
            'grpo_clip_range': 0.2,
            'grpo_kl_beta': 0.04,
            'grpo_inner_epochs': 2,
            'grpo_bank_scale': 0.0,
            'grpo_shared_init_noise': False,
            'detach_uncond': False,
            'draft_aux_steps': [],
            'draft_aux_weight': 0.0,
            'ema_decay': 0.0,
            'diff_loss_weight': 0.0,
            'latent_mu_weight': 0.0,
            'latent_var_weight': 0.0,
            'latent_cov_weight': 0.0,
            'latent_nce_weight': 0.0,
            'latent_nce_temp': 0.1,
            'stride_rotate': False,
            'curriculum': False,
            'curriculum_sweep_batches': 0,
            'reward_t_switch': 50,
            'reward_max_t': 500,
            'use_cfg': True,
            'denoiser_train_mode': False,
            'cond_noise_std': 0.0,
            'cond_paraphrase_mix': 0.0,
            'cond_sibling_cache_path': None,
            'condition_source': 'paper_round',
            'stream_fresh_train': False,
            'mirror_pair_batch': False,
            'data_seed': 7634,
        }
        allowed = set(defaults) | {'python', 'config', 'worker_script'}
        if set(options) - allowed:
            raise ValueError('Unknown alternating MR settings: ' + ', '.join(sorted(set(options) - allowed)))
        settings = {**defaults, **options}
        if settings['update_mode'] != self.update_mode:
            raise ValueError('AlternatingMotionRewardAuxiliary requires update_mode=alternating_adam')
        for name in ('batch_size', 'batches_per_round', 'num_inference_steps', 'gradient_span', 'gradient_steps', 'reward_max_t', 'draft_k', 'draft_lv_draws', 'draft_worst_k', 'dpo_k', 'dpo_t_draws', 'grpo_inner_epochs'):
            if type(settings[name]) is not int or settings[name] < 1:
                raise ValueError(name + ' must be a positive integer')
        if settings['unroll_mode'] not in ('detached', 'draft_k', 'draft_lv', 'bon_dpo', 'grpo', 'bon_distill'):
            raise ValueError('unroll_mode must be detached, draft_k, draft_lv, bon_dpo, grpo, or bon_distill')
        if settings['draft_k'] > settings['num_inference_steps']:
            raise ValueError('draft_k cannot exceed num_inference_steps')
        if settings['micro_batch_size'] is not None:
            if type(settings['micro_batch_size']) is not int or settings['micro_batch_size'] < 1:
                raise ValueError('micro_batch_size must be None or a positive integer')
        for name in ('warmup_updates', 'total_lr_updates', 'curriculum_sweep_batches'):
            if type(settings[name]) is not int or settings[name] < 0:
                raise ValueError(name + ' must be a nonnegative integer')
        if type(settings['reward_t_switch']) is not int or not 0 <= settings['reward_t_switch'] <= settings['num_inference_steps']:
            raise ValueError('reward_t_switch must be an integer in [0, num_inference_steps]')
        for name in ('learning_rate', 'max_grad_norm', 'reference_noise_mse_weight', 'adam_weight_decay', 'min_lr_ratio',
                     'ema_decay', 'diff_loss_weight', 'draft_aux_weight', 'latent_mu_weight', 'latent_var_weight', 'latent_cov_weight', 'latent_nce_weight', 'latent_nce_temp',
                     'dpo_beta', 'dpo_sft_weight', 'dpo_auth_scale', 'dpo_critic_scale', 'dpo_m2m_scale', 'dpo_min_margin',
                     'grpo_eta', 'grpo_clip_range', 'grpo_kl_beta', 'grpo_bank_scale',
                     'cond_noise_std', 'cond_paraphrase_mix'):
            settings[name] = float(settings[name])
            if not math.isfinite(settings[name]) or settings[name] < 0 or (name in ('learning_rate', 'max_grad_norm', 'latent_nce_temp') and settings[name] == 0):
                raise ValueError(name + ' is outside its finite valid range')
        if settings['ema_decay'] >= 1.0:
            raise ValueError('ema_decay must be in [0, 1)')
        aux_steps = settings['draft_aux_steps']
        if not isinstance(aux_steps, list) or any(type(s) is not int or not 0 <= s < settings['num_inference_steps'] - 1 for s in aux_steps):
            raise ValueError('draft_aux_steps must be a list of step indices in [0, num_inference_steps - 2]')
        settings['draft_aux_steps'] = sorted(set(aux_steps))
        if settings['lr_scheduler'] not in ('constant_warmup', 'cosine'):
            raise ValueError('lr_scheduler must be constant_warmup or cosine')
        if settings['lr_scheduler'] == 'cosine' and settings['total_lr_updates'] <= settings['warmup_updates']:
            raise ValueError('cosine lr_scheduler requires total_lr_updates > warmup_updates')
        if not 1 <= settings['gradient_steps'] <= settings['gradient_span'] <= settings['num_inference_steps']:
            raise ValueError('Require gradient_steps <= gradient_span <= num_inference_steps')
        if settings['gradient_steps'] == 1 and settings['gradient_span'] != 1:
            raise ValueError('A single selected gradient step requires gradient_span=1')
        for name in ('use_cfg', 'denoiser_train_mode', 'stride_rotate', 'curriculum', 'stream_fresh_train', 'mirror_pair_batch', 'detach_uncond', 'dpo_update_anchor_every_round', 'dpo_use_cfg', 'dpo_detach_uncond', 'grpo_shared_init_noise'):
            if type(settings[name]) is not bool:
                raise ValueError(name + ' must be boolean')
        if settings['condition_source'] not in ('paper_round', 'fresh_train'):
            raise ValueError('condition_source must be paper_round or fresh_train')
        if type(settings['data_seed']) is not int or not 0 <= settings['data_seed'] < 2 ** 63:
            raise ValueError('data_seed must be a nonnegative 63-bit integer')
        if settings['condition_source'] == 'fresh_train' and datamodule is None:
            raise ValueError('fresh_train requires the actual training datamodule')
        self.datamodule = datamodule

        def resolve(value):
            candidate = Path(value)
            return str((candidate if candidate.is_absolute() else path.parent / candidate).resolve())

        for name in ('python', 'config', 'worker_script'):
            settings[name] = resolve(settings[name])
        worker_options = json.loads(Path(settings['config']).read_text())
        posterior_samples = worker_options.get('gradient_posterior_samples', 0)
        if type(posterior_samples) is not int or (posterior_samples != 0 and (posterior_samples < 2 or posterior_samples % 2)):
            raise ValueError('gradient_posterior_samples must be 0 or a positive even integer >= 2')
        if worker_options.get('gradient_retrieval_objective', 'cosine') not in ('cosine', 'infonce', 'bank_infonce', 'sym_infonce', 'batch32_infonce'):
            raise ValueError('gradient_retrieval_objective must be cosine, infonce, bank_infonce, sym_infonce, or batch32_infonce')
        temperature = worker_options.get('contrastive_temperature', .1)
        if isinstance(temperature, bool) or not isinstance(temperature, (float, int)) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('contrastive_temperature must be a positive finite number')

        self.options, self.worker_options = settings, worker_options
        self.denoiser = model.denoiser
        self.parameters = list(self.denoiser.parameters())
        if not self.parameters or not any(parameter.requires_grad for parameter in self.parameters):
            raise ValueError('Need trainable denoiser parameters')
        if reference_denoiser is None or reference_denoiser is self.denoiser or \
                {id(parameter) for parameter in reference_denoiser.parameters()} & {id(parameter) for parameter in self.parameters}:
            raise ValueError('Need a separate frozen original-pretrained reference denoiser')
        self.reference_denoiser = reference_denoiser.eval()
        for parameter in self.reference_denoiser.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            self.parameters, lr=settings['learning_rate'], weight_decay=settings['adam_weight_decay']
        )
        self.mr_updates, self.mr_fresh_motions, self.mr_rounds = 0, 0, 0
        self.mr_batches = 0
        self.optimizer_updates = 0
        self.stage_history = []
        self.ema_denoiser = None
        self.dpo_anchor_denoiser = None
        self.sibling_map = None
        if settings['cond_paraphrase_mix'] > 0.0:
            sib_path = settings.get('cond_sibling_cache_path')
            if not sib_path or not Path(sib_path).is_file():
                raise FileNotFoundError(f'cond_paraphrase_mix > 0 requires valid cond_sibling_cache_path: {sib_path}')
            self.sibling_map = json.loads(Path(sib_path).read_text())
        spec = importlib.util.spec_from_file_location('_mld_alternating_mr_bridge', settings['worker_script'])
        bridge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bridge)
        self.reward = bridge.motionreward_reward(
            python=settings['python'], config=settings['config'], worker_script=settings['worker_script']
        )
        self.closed = False

    def _compute_lr(self, step_index):
        base_lr = self.options['learning_rate']
        warmup = self.options['warmup_updates']
        if warmup > 0 and step_index < warmup:
            return base_lr * ((step_index + 1) / warmup)
        if self.options['lr_scheduler'] == 'cosine':
            total = self.options['total_lr_updates']
            min_ratio = self.options['min_lr_ratio']
            progress = min(1.0, max(0.0, (step_index - warmup) / max(1, total - warmup)))
            cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
            return base_lr * (min_ratio + (1.0 - min_ratio) * cosine)
        return base_lr

    def _select_positions(self, num_steps):
        steps, span = self.options['gradient_steps'], self.options['gradient_span']
        max_start = num_steps - span
        if self.options['curriculum']:
            sweep = self.options['curriculum_sweep_batches']
            if sweep <= 0 or self.mr_batches >= sweep:
                first = max_start
            else:
                first = int(round((self.mr_batches / sweep) * max_start))
            first = max(0, min(first, max_start))
        else:
            first = max_start
        if self.options['stride_rotate']:
            if self.options['curriculum'] or span % steps != 0:
                raise ValueError('stride_rotate requires curriculum=False and gradient_span divisible by gradient_steps')
            stride = span // steps
            offset = self.mr_batches % stride
            base = num_steps - span
            positions = [base + offset + index * stride for index in range(steps)]
        else:
            positions = ([first] if steps == 1 else [
                first + (index * (span - 1) + (steps - 1) // 2) // (steps - 1)
                for index in range(steps)
            ])
        if len(set(positions)) != steps:
            raise ValueError('Invalid selected gradient positions')
        return positions

    def _update_ema(self):
        decay = self.options['ema_decay']
        if decay <= 0.0:
            return
        if self.ema_denoiser is None:
            self.ema_denoiser = {k: v.detach().clone() for k, v in self.denoiser.state_dict().items()}
            return
        with torch.no_grad():
            for k, v in self.denoiser.state_dict().items():
                ema_v = self.ema_denoiser[k]
                if ema_v.device != v.device:
                    ema_v = ema_v.to(v.device)
                    self.ema_denoiser[k] = ema_v
                if ema_v.is_floating_point():
                    ema_v.mul_(decay).add_(v.detach(), alpha=1.0 - decay)
                else:
                    ema_v.copy_(v.detach())

    def state_dict(self):
        payload = copy.deepcopy({
            'version': 1,
            'update_mode': self.update_mode,
            'options': self.options,
            'worker_options': self.worker_options,
            'mr_optimizer': self.optimizer.state_dict(),
            'mr_updates': self.mr_updates,
            'mr_batches': self.mr_batches,
            'optimizer_updates': self.optimizer_updates,
            'mr_fresh_motions': self.mr_fresh_motions,
            'mr_rounds': self.mr_rounds,
            'stage_history': self.stage_history,
        })
        if self.ema_denoiser is not None:
            payload['ema_denoiser'] = {k: v.detach().cpu().clone() for k, v in self.ema_denoiser.items()}
        return payload

    def load_state_dict(self, state, stage_override=None):
        state = copy.deepcopy(state)
        if not isinstance(state, dict) or state.get('version') != 1 or state.get('update_mode') != self.update_mode:
            raise ValueError('Unsupported alternating MR state')
        if isinstance(state.get('options'), dict):
            state['options'].setdefault('condition_source', 'paper_round')
            state['options'].setdefault('data_seed', 7634)
            state['options'].setdefault('micro_batch_size', None)
            state['options'].setdefault('lr_scheduler', 'constant_warmup')
            state['options'].setdefault('total_lr_updates', 0)
            state['options'].setdefault('min_lr_ratio', 0.0)
            state['options'].setdefault('curriculum', False)
            state['options'].setdefault('curriculum_sweep_batches', 0)
            state['options'].setdefault('reward_t_switch', 50)
            state['options'].setdefault('reward_max_t', 500)
            state['options'].setdefault('denoiser_train_mode', False)
            state['options'].setdefault('unroll_mode', 'detached')
            state['options'].setdefault('draft_k', 50)
            state['options'].setdefault('draft_lv_draws', 4)
            state['options'].setdefault('dpo_k', 8)
            state['options'].setdefault('dpo_beta', 500.0)
            state['options'].setdefault('dpo_sft_weight', 0.25)
            state['options'].setdefault('dpo_t_draws', 4)
            state['options'].setdefault('dpo_auth_scale', 0.01)
            state['options'].setdefault('dpo_critic_scale', 0.0)
            state['options'].setdefault('dpo_m2m_scale', 0.0)
            state['options'].setdefault('dpo_min_margin', 0.01)
            state['options'].setdefault('dpo_update_anchor_every_round', False)
            state['options'].setdefault('dpo_use_cfg', False)
            state['options'].setdefault('dpo_detach_uncond', True)
            state['options'].setdefault('grpo_eta', 0.5)
            state['options'].setdefault('grpo_clip_range', 0.2)
            state['options'].setdefault('grpo_kl_beta', 0.04)
            state['options'].setdefault('grpo_inner_epochs', 2)
            state['options'].setdefault('grpo_bank_scale', 0.0)
            state['options'].setdefault('grpo_shared_init_noise', False)
            state['options'].setdefault('detach_uncond', False)
            state['options'].setdefault('draft_aux_steps', [])
            state['options'].setdefault('draft_aux_weight', 0.0)
            state['options'].setdefault('ema_decay', 0.0)
            state['options'].setdefault('diff_loss_weight', 0.0)
            state['options'].setdefault('latent_mu_weight', 0.0)
            state['options'].setdefault('latent_var_weight', 0.0)
            state['options'].setdefault('latent_cov_weight', 0.0)
            state['options'].setdefault('latent_nce_weight', 0.0)
            state['options'].setdefault('latent_nce_temp', 0.1)
            state['options'].setdefault('stride_rotate', False)
            state['options'].setdefault('stream_fresh_train', False)
            state['options'].setdefault('cond_noise_std', 0.0)
            state['options'].setdefault('cond_paraphrase_mix', 0.0)
            state['options'].setdefault('cond_sibling_cache_path', None)
            state['options'].setdefault('draft_worst_k', 1)
            state['options'].setdefault('mirror_pair_batch', False)
        if not isinstance(state.get('options'), dict) or not isinstance(state.get('worker_options'), dict):
            raise ValueError('Alternating MR state lacks complete saved settings')
        for name in ('mr_updates', 'mr_fresh_motions', 'mr_rounds'):
            if type(state.get(name)) is not int or state[name] < 0:
                raise ValueError('Invalid alternating MR counter: ' + name)
        state.setdefault('mr_batches', 0)
        state.setdefault('optimizer_updates', state['mr_updates'])
        if type(state['optimizer_updates']) is not int or not 0 <= state['optimizer_updates'] <= state['mr_updates']:
            raise ValueError('Invalid alternating MR optimizer_updates counter')
        history = state.get('stage_history', [])
        if not isinstance(history, list) or any(not isinstance(item, dict) for item in history):
            raise ValueError('Alternating MR stage_history must be a list of mappings')
        json.dumps(history, allow_nan=False)
        event = None
        restart_optimizer = False
        if stage_override is None:
            if state['options'] != self.options or state['worker_options'] != self.worker_options:
                raise ValueError('Alternating MR or worker settings changed on resume')
        else:
            keys = {'parent_checkpoint', 'auxiliary_changes', 'worker_changes', 'reason'}
            if not isinstance(stage_override, dict) or not keys <= set(stage_override) or \
                    set(stage_override) - keys - {'optimizer_changes'}:
                raise ValueError('stage_override requires parent_checkpoint/auxiliary_changes/worker_changes/reason and optional optimizer_changes')
            if 'optimizer_changes' in stage_override:
                optimizer_changes = stage_override['optimizer_changes']
                if not isinstance(optimizer_changes, dict) or \
                        set(optimizer_changes) != {'restart_mr_adam', 'restart_mr_warmup'} or \
                        any(value is not True for value in optimizer_changes.values()):
                    raise ValueError('optimizer_changes must restart MR Adam and MR warmup together with both values true')
                restart_optimizer = True
            parent, reason = stage_override['parent_checkpoint'], stage_override['reason']
            if not isinstance(parent, str) or not parent.strip() or not isinstance(reason, str) or not reason.strip():
                raise ValueError('Stage parent_checkpoint and reason must be nonempty strings')
            auxiliary_changes, worker_changes = stage_override['auxiliary_changes'], stage_override['worker_changes']
            if not isinstance(auxiliary_changes, dict) or not isinstance(worker_changes, dict):
                raise ValueError('Stage changes must be mappings of fields to their new values')
            allowed_aux = {
                'learning_rate', 'adam_weight_decay', 'reference_noise_mse_weight', 'batch_size', 'batches_per_round',
                'micro_batch_size', 'lr_scheduler', 'total_lr_updates', 'min_lr_ratio', 'warmup_updates',
                'gradient_span', 'gradient_steps', 'unroll_mode', 'draft_k', 'draft_lv_draws', 'draft_worst_k', 'detach_uncond', 'draft_aux_steps', 'draft_aux_weight', 'ema_decay', 'diff_loss_weight',
                'dpo_k', 'dpo_beta', 'dpo_sft_weight', 'dpo_t_draws', 'dpo_auth_scale', 'dpo_critic_scale', 'dpo_m2m_scale', 'dpo_min_margin', 'dpo_update_anchor_every_round', 'dpo_use_cfg', 'dpo_detach_uncond',
                'grpo_eta', 'grpo_clip_range', 'grpo_kl_beta', 'grpo_inner_epochs', 'grpo_bank_scale', 'grpo_shared_init_noise',
                'latent_mu_weight', 'latent_var_weight', 'latent_cov_weight', 'latent_nce_weight', 'latent_nce_temp',
                'stride_rotate', 'denoiser_train_mode', 'cond_noise_std', 'cond_paraphrase_mix', 'mirror_pair_batch',
                'curriculum', 'curriculum_sweep_batches', 'reward_t_switch', 'reward_max_t',
            }
            allowed_worker = {
                'retrieval_weight', 'm2m_weight', 'm2m_contrastive_weight',
                'mr_mu_weight', 'mr_cov_weight', 'm2m_l2_weight', 'm2t_l2_weight', 'm2t_cosine_weight', 'm2t_kl_weight', 'm2m_kl_weight', 'paraphrase_alpha',
                'critic_weight', 'authenticity_weight', 'authenticity_mode',
                'gradient_retrieval_objective', 'contrastive_temperature',
                'bank_fn_threshold', 'symmetric_infonce', 'legacy_t2m_exact_match', 'antonym_unmask', 'ret_softcap', 'focal_gamma', 'long_cap_boost', 'gradient_posterior_samples',
            }
            if set(auxiliary_changes) - allowed_aux or set(worker_changes) - allowed_worker:
                raise ValueError('Stage changes contain a field outside the explicit parameter whitelist')

            def difference(before, after):
                return {key for key in before.keys() | after.keys()
                        if key not in before or key not in after or
                        json.dumps(before[key], sort_keys=True, allow_nan=False) !=
                        json.dumps(after[key], sort_keys=True, allow_nan=False)}

            old_options, old_worker = state['options'], state['worker_options']
            option_differences = difference(old_options, self.options)
            worker_path_keys = {'text_cache_path', 'paraphrase_cache_path', 'official_repo', 'panel', 'mean', 'std'}
            worker_differences = difference(old_worker, self.worker_options) - worker_path_keys
            if option_differences - {'config', 'python', 'worker_script', 'cond_sibling_cache_path'} != set(auxiliary_changes) or \
                    worker_differences != set(worker_changes):
                raise ValueError('Actual auxiliary/worker differences do not exactly match the declared stage changes')
            event = {
                'stage_index': len(history) + 1,
                'stage_override': copy.deepcopy(stage_override),
                'parent_checkpoint': str(Path(parent).resolve()),
                'reason': reason,
                'old_options': copy.deepcopy(old_options),
                'new_options': copy.deepcopy(self.options),
                'old_worker_options': copy.deepcopy(old_worker),
                'new_worker_options': copy.deepcopy(self.worker_options),
                'parent_mr_updates': state['mr_updates'],
                'parent_mr_batches': state['mr_batches'],
                'parent_mr_fresh_motions': state['mr_fresh_motions'],
                'parent_mr_rounds': state['mr_rounds'],
                'mr_adam_restarted': restart_optimizer,
                'old_optimizer_updates': state['optimizer_updates'],
                'new_optimizer_updates': 0 if restart_optimizer else state['optimizer_updates'],
                'warmup_updates': self.options['warmup_updates'],
                'optimizer_lr_before': [group['lr'] for group in state['mr_optimizer']['param_groups']],
            }
            json.dumps(event, allow_nan=False)
        if restart_optimizer:
            self.optimizer.state.clear()
        else:
            self.optimizer.load_state_dict(state['mr_optimizer'])
        self.mr_updates = state['mr_updates']
        self.mr_batches = state['mr_batches']
        self.optimizer_updates = 0 if restart_optimizer else state['optimizer_updates']
        self.mr_fresh_motions = state['mr_fresh_motions']
        self.mr_rounds = state['mr_rounds']
        lr = self._compute_lr(max(0, self.optimizer_updates - 1) if self.optimizer_updates > 0 else 0)
        for group in self.optimizer.param_groups:
            group['lr'] = lr
        if event is not None:
            event['optimizer_lr_after'] = [group['lr'] for group in self.optimizer.param_groups]
            history.append(event)
        self.stage_history = history
        if self.options['ema_decay'] > 0.0:
            saved_ema = state.get('ema_denoiser')
            if isinstance(saved_ema, dict):
                self.ema_denoiser = {k: v.detach().clone() for k, v in saved_ema.items()}
            else:
                self.ema_denoiser = None
        else:
            self.ema_denoiser = None

    def close(self):
        if not self.closed:
            self.reward.close()
            self.closed = True

    def _encode_texts_chunked(self, model, texts, chunk_size=64):
        from mld.ddpo.text_pipeline import _encode_text_condition
        conds, unconds = [], []
        with torch.no_grad():
            for start in range(0, len(texts), chunk_size):
                c, u = _encode_text_condition(model, texts[start:start + chunk_size], use_cfg=self.options['use_cfg'])
                conds.append(c.detach())
                if u is not None:
                    unconds.append(u.detach())
        return torch.cat(conds, dim=0), (torch.cat(unconds, dim=0) if unconds else None)

    def _fresh_train_loader(self, round_data_seed):
        from torch.utils.data import DataLoader
        ds = self.datamodule.train_dataset
        if self.options.get('mirror_pair_batch', False) and hasattr(ds, 'name_list'):
            ptr = int(getattr(ds, 'pointer', 0))
            n_items = len(ds)
            name_to_item = {str(ds.name_list[ptr + item]): item for item in range(n_items)}
            pairs = []
            used = set()
            for item in range(n_items):
                if item in used:
                    continue
                nm = str(ds.name_list[ptr + item])
                if nm.startswith('M'):
                    twin = nm[1:]
                elif '_M' in nm:
                    twin = nm.replace('_M', '_', 1)
                elif '_' in nm:
                    p0, p1 = nm.split('_', 1)
                    twin = f'{p0}_M{p1}'
                else:
                    twin = 'M' + nm
                j = name_to_item.get(twin)
                if j is not None and j != item and j not in used:
                    pairs.append((item, j))
                    used.add(item)
                    used.add(j)
            singles = [item for item in range(n_items) if item not in used]
            gen = torch.Generator().manual_seed(round_data_seed)
            if singles:
                s_perm = torch.randperm(len(singles), generator=gen).tolist()
                singles = [singles[k] for k in s_perm]
                for k in range(0, len(singles) - 1, 2):
                    pairs.append((singles[k], singles[k + 1]))
            p_perm = torch.randperm(len(pairs), generator=gen).tolist()
            pairs = [pairs[k] for k in p_perm]
            bs = self.options['batch_size']
            pairs_per_batch = max(1, bs // 2)
            batches = []
            for start in range(0, len(pairs), pairs_per_batch):
                chunk = pairs[start:start + pairs_per_batch]
                if len(chunk) < pairs_per_batch and bs >= 32:
                    continue
                flat = []
                for a, b in chunk:
                    flat.append(a)
                    flat.append(b)
                batches.append(flat)
            options = dict(self.datamodule.dataloader_options)
            for k in ('batch_size', 'shuffle', 'drop_last', 'sampler', 'batch_sampler', 'prefetch_factor', 'multiprocessing_context'):
                options.pop(k, None)
            options.update(batch_sampler=batches, num_workers=0, persistent_workers=False)
            loader = DataLoader(ds, **options)
            if len(loader) == 0:
                raise ValueError('Mirror-pair fresh MR training DataLoader is empty')
            return loader
        options = dict(self.datamodule.dataloader_options)
        options.update(
            batch_size=self.options['batch_size'],
            num_workers=0,
            shuffle=True,
            drop_last=(self.options['batch_size'] >= 32),
            persistent_workers=False,
            generator=torch.Generator().manual_seed(round_data_seed),
        )
        options.pop('prefetch_factor', None)
        options.pop('multiprocessing_context', None)
        loader = DataLoader(ds, **options)
        if len(loader) == 0:
            raise ValueError('Fresh MR training DataLoader is empty')
        return loader

    def _fresh_train_sample(self, model, round_data_seed):
        loader = self._fresh_train_loader(round_data_seed)
        iterator = iter(loader)
        batches = []
        modes = [(module, module.training) for module in model.modules()]
        try:
            model.eval()
            for _ in range(self.options['batches_per_round']):
                try:
                    batch = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    batch = next(iterator)
                texts = list(batch['text'])
                lengths = batch['length'].detach().cpu().tolist() if torch.is_tensor(batch['length']) else list(batch['length'])
                lengths = [int(value) for value in lengths]
                reference = batch['motion'].detach()
                if not texts or len(texts) != len(lengths) or reference.ndim != 3 or reference.shape[0] != len(texts) or reference.shape[-1] != 263:
                    raise ValueError('Fresh MR batch must contain aligned actual TRAIN motion/text/length')
                if any(not 1 <= length <= reference.shape[1] for length in lengths) or not torch.isfinite(reference).all():
                    raise ValueError('Fresh MR batch has invalid actual TRAIN motion lengths or values')
                conditional, unconditional = self._encode_texts_chunked(model, texts)
                batches.append((texts, lengths, reference, conditional, unconditional))
        finally:
            for module, training in modes:
                module.training = training
        maximum = max(batch[2].shape[1] for batch in batches)
        references = [F.pad(batch[2], (0, 0, 0, maximum - batch[2].shape[1])) for batch in batches]
        texts = [text for batch in batches for text in batch[0]]
        lengths = [length for batch in batches for length in batch[1]]
        sample = {
            'reference_motion': torch.cat(references, dim=0),
            'cond_embeds': torch.cat([batch[3] for batch in batches], dim=0),
            'condition_group_ids': torch.arange(len(texts)),
            'lengths': torch.tensor(lengths),
        }
        if any(batch[4] is not None for batch in batches):
            if any(batch[4] is None for batch in batches):
                raise ValueError('Fresh MR batches changed unconditional embedding availability')
            sample['uncond_embeds'] = torch.cat([batch[4] for batch in batches], dim=0)
        return sample, texts, lengths, [len(batch[0]) for batch in batches]

    def _run_batch(self, model, scheduler, timesteps, batch_texts, batch_lengths,
                   condition, uncondition, batch_reference, device, dtype,
                   observed, losses, reference_losses, norms, learning_rates, window_starts):
        from mld.ddpo.text_pipeline import predict_noise_text
        batch_size = len(batch_texts)
        micro_bs = self.options['micro_batch_size'] or batch_size
        positions = self._select_positions(len(timesteps))
        enabled_positions = set(positions)
        window_starts.append(positions[0])
        reward_t_switch = self.options['reward_t_switch']
        reward_max_t = self.options['reward_max_t']
        ref_weight = self.options['reference_noise_mse_weight']
        infonce = self.worker_options.get('gradient_retrieval_objective', 'cosine') in ('infonce', 'bank_infonce', 'sym_infonce', 'batch32_infonce')
        if infonce and micro_bs < 32 and micro_bs < batch_size:
            raise ValueError('InfoNCE requires micro_batch_size >= 32 or >= batch_size')

        latent = torch.randn(batch_size, model.latent_dim[0], model.latent_dim[-1],
                             device=device, dtype=dtype) * scheduler.init_noise_sigma
        self.mr_fresh_motions += batch_size

        cond_mix = self.options['cond_paraphrase_mix']
        if cond_mix > 0.0 and self.sibling_map is not None:
            sib_texts = []
            has_sib = []
            for t_i in batch_texts:
                sibs = self.sibling_map.get(t_i) or self.sibling_map.get(t_i.strip())
                if sibs:
                    pick_j = int(torch.randint(0, len(sibs), (1,)).item())
                    sib_texts.append(sibs[pick_j])
                    has_sib.append(1.0)
                else:
                    sib_texts.append(t_i)
                    has_sib.append(0.0)
            sib_cond, _ = self._encode_texts_chunked(model, sib_texts)
            sib_cond = sib_cond.to(device=device, dtype=torch.float32)
            mask_sib = torch.tensor(has_sib, device=device, dtype=torch.float32).view(batch_size, 1, 1)
            lam = torch.rand(batch_size, 1, 1, device=device, dtype=torch.float32) * cond_mix * mask_sib
            c_f = condition.float()
            c_norm = c_f.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            mix_f = (1.0 - lam) * c_f + lam * sib_cond
            condition = (F.normalize(mix_f, dim=-1, eps=1e-8) * c_norm).to(condition.dtype)

        cond_noise_std = self.options['cond_noise_std']
        if cond_noise_std > 0.0:
            c_f = condition.float()
            c_norm = c_f.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            c_dir = c_f / c_norm
            noise = torch.randn_like(c_f)
            noise = noise / noise.norm(dim=-1, keepdim=True).clamp(min=1e-8)
            condition = (F.normalize(c_dir + cond_noise_std * noise, dim=-1, eps=1e-8) * c_norm).to(condition.dtype)

        if self.options['unroll_mode'] == 'bon_distill':
            from torch.utils.checkpoint import checkpoint
            dpo_k = self.options['dpo_k']
            draft_k = self.options['draft_k']
            anchor_w = self.options['dpo_sft_weight']
            dpo_auth_s = self.options['dpo_auth_scale']
            dpo_crit_s = self.options['dpo_critic_scale']
            dpo_m2m_s = self.options['dpo_m2m_scale']
            grpo_bank_s = self.options['grpo_bank_scale']
            dpo_min_margin = self.options['dpo_min_margin']
            start_grad = len(timesteps) - draft_k
            window_starts[-1] = start_grad

            kb = dpo_k * batch_size
            self.mr_fresh_motions += (kb - batch_size)
            cond_k = condition.repeat(dpo_k, 1, 1)
            uncond_k = None if uncondition is None else uncondition.repeat(dpo_k, 1, 1)
            lengths_k = batch_lengths * dpo_k
            z_init_all = torch.randn(kb, model.latent_dim[0], model.latent_dim[-1],
                                     device=device, dtype=dtype) * scheduler.init_noise_sigma
            z_all = z_init_all
            with torch.no_grad():
                for timestep in timesteps:
                    noise = predict_noise_text(
                        model, z_all, timestep.expand(kb), cond_k,
                        uncond_k, lengths_k, use_cfg=self.options['use_cfg'],
                    )
                    z_all = scheduler.step(noise, int(timestep), z_all, eta=0.).prev_sample

                rets_k, m2ms_k, crits_k, auths_k, banks_k = [], [], [], [], []
                batch_texts_k = batch_texts * dpo_k
                batch_ref_k = batch_reference.repeat(dpo_k, 1, 1)
                score_mb = max(batch_size, micro_bs)
                for s_start in range(0, kb, score_mb):
                    s_end = min(s_start + score_mb, kb)
                    z_sub = z_all[s_start:s_end]
                    len_sub = lengths_k[s_start:s_end]
                    txt_sub = batch_texts_k[s_start:s_end]
                    ref_sub = batch_ref_k[s_start:s_end, :max(len_sub)]
                    feats_sub = model.vae.decode(z_sub.permute(1, 0, 2), len_sub)
                    mb_batch = {'motion': ref_sub, 'text': txt_sub, 'length': len_sub}
                    mb_sample = {
                        'features': feats_sub,
                        'lengths': torch.tensor(len_sub, device=device),
                        'texts': txt_sub,
                    }
                    _, info_sub = self.reward(model, mb_batch, mb_sample)
                    rets_k.append(info_sub['motionreward_retrieval'].detach().float())
                    m2ms_k.append(info_sub['motionreward_m2m'].detach().float())
                    crits_k.append(info_sub.get('motionreward_critic_raw', torch.zeros_like(rets_k[-1])).detach().float())
                    auths_k.append(info_sub.get('motionreward_authenticity_score', torch.zeros_like(rets_k[-1])).detach().float())
                    banks_k.append(info_sub.get('motionreward_bank_m2t', torch.zeros_like(rets_k[-1])).detach().float())
                    del feats_sub
                del batch_ref_k
                ret_m = torch.cat(rets_k, dim=0).view(dpo_k, batch_size)
                m2m_m = torch.cat(m2ms_k, dim=0).view(dpo_k, batch_size)
                crit_m = torch.cat(crits_k, dim=0).view(dpo_k, batch_size)
                auth_m = torch.cat(auths_k, dim=0).view(dpo_k, batch_size)
                bank_m = torch.cat(banks_k, dim=0).view(dpo_k, batch_size)
                score_m = ret_m + grpo_bank_s * bank_m + dpo_auth_s * auth_m + dpo_crit_s * crit_m + dpo_m2m_s * m2m_m
                win_idx = score_m.argmax(dim=0)
                lose_top2 = torch.topk(score_m, k=min(2, dpo_k - 1), dim=0, largest=False).indices  # [2, B]
                lose_idx = lose_top2[0]
                lose_idx2 = lose_top2[-1]
                b_arange = torch.arange(batch_size, device=device)
                z_grid = z_all.view(dpo_k, batch_size, model.latent_dim[0], model.latent_dim[-1])
                z_init_grid = z_init_all.view(dpo_k, batch_size, model.latent_dim[0], model.latent_dim[-1])
                z_win_target = z_grid[win_idx, b_arange].detach()
                z_init_lose1 = z_init_grid[lose_idx, b_arange].detach()
                z_init_lose2 = z_init_grid[lose_idx2, b_arange].detach()
                margin = (score_m[win_idx, b_arange] - score_m[lose_idx, b_arange]).detach()
                valid_mask = margin >= dpo_min_margin
                if not bool(valid_mask.any()):
                    valid_mask = margin > 0.0
                if not bool(valid_mask.any()):
                    valid_mask = torch.ones_like(valid_mask)
                v_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                z_tgt = z_win_target.index_select(0, v_idx)
                z_i_lose1 = z_init_lose1.index_select(0, v_idx)
                z_i_lose2 = z_init_lose2.index_select(0, v_idx)
                cond_v = condition.index_select(0, v_idx)
                uncond_v = None if uncondition is None else uncondition.index_select(0, v_idx)
                lengths_v = [batch_lengths[int(i)] for i in v_idx.tolist()]
                bv = len(lengths_v)

            z_run = torch.cat([z_i_lose1, z_i_lose2], dim=0)
            z_tgt_both = torch.cat([z_tgt, z_tgt], dim=0)
            cond_run = torch.cat([cond_v, cond_v], dim=0)
            uncond_run = None if uncond_v is None else torch.cat([uncond_v, uncond_v], dim=0)
            lengths_run = lengths_v + lengths_v
            b2 = 2 * bv
            for index, timestep in enumerate(timesteps):
                t_int = int(timestep)
                t_exp = timestep.expand(b2)
                if index < start_grad:
                    with torch.no_grad():
                        n = predict_noise_text(
                            model, z_run, t_exp, cond_run, uncond_run, lengths_run, use_cfg=self.options['use_cfg'],
                        )
                        z_run = scheduler.step(n, t_int, z_run, eta=0.).prev_sample
                else:
                    if index == start_grad:
                        z_run = z_run.detach().requires_grad_(True)
                    def step_fn_distill(z_in, t_exp=t_exp, t_int=t_int):
                        n = predict_noise_text(
                            model, z_in, t_exp, cond_run, uncond_run, lengths_run, use_cfg=self.options['use_cfg'],
                        )
                        return scheduler.step(n, t_int, z_in, eta=0.).prev_sample
                    z_run = checkpoint(step_fn_distill, z_run, use_reentrant=False)

            loss_lose = F.mse_loss(z_run.float(), z_tgt_both.float())
            loss_win = torch.tensor(0.0, device=device)
            loss = loss_lose
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite BoN-Distill alternating MR loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.options['max_grad_norm'])
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite BoN-Distill alternating MR gradient')
            learning_rate = self._compute_lr(self.optimizer_updates)
            for group in self.optimizer.param_groups:
                group['lr'] = learning_rate
            self.optimizer.step()
            self._update_ema()
            self.mr_updates += 1
            self.optimizer_updates += 1
            losses.append(float(loss.detach()))
            reference_losses.append(float(loss_win.detach()))
            norms.append(float(norm.detach()))
            learning_rates.append(learning_rate)
            step_obs = {
                'reward': float(score_m.mean()),
                'retrieval': float(ret_m.mean()),
                'win_retrieval': float(ret_m[win_idx, b_arange].mean()),
                'lose_retrieval': float(ret_m[lose_idx, b_arange].mean()),
                'm2m': float(m2m_m.mean()),
                'critic_raw': float(crit_m.mean()),
                'authenticity_score': float(auth_m.mean()),
                'grpo_bank_m2t': float(bank_m.mean()),
                'dpo_margin': float(margin.mean()),
                'distill_lose_mse': float(loss_lose.detach()),
                'distill_win_mse': float(loss_win.detach()),
            }
            for key, val in step_obs.items():
                observed[key] = observed.get(key, 0.) + val
            self.optimizer.zero_grad(set_to_none=True)
            del z_init_all, z_all, z_grid, z_init_grid, z_run, loss, loss_lose, loss_win
            self.mr_batches += 1
            return

        if self.options['unroll_mode'] == 'grpo':
            from mld.ddpo.ddim_with_logprob import ddim_step_with_logprob, ddim_stochastic_mask, gaussian_transition_kl
            grpo_g = self.options['dpo_k']
            grpo_eta = self.options['grpo_eta']
            grpo_clip = self.options['grpo_clip_range']
            grpo_kl_beta = self.options['grpo_kl_beta']
            grpo_inner = self.options['grpo_inner_epochs']
            grpo_bank_s = self.options['grpo_bank_scale']
            dpo_auth_s = self.options['dpo_auth_scale']
            dpo_crit_s = self.options['dpo_critic_scale']
            dpo_m2m_s = self.options['dpo_m2m_scale']
            if self.dpo_anchor_denoiser is None:
                self.dpo_anchor_denoiser = copy.deepcopy(self.denoiser).eval()
                for p_anc in self.dpo_anchor_denoiser.parameters():
                    p_anc.requires_grad_(False)
            self.dpo_anchor_denoiser.to(device=device)
            window_starts[-1] = 0

            gb = grpo_g * batch_size
            self.mr_fresh_motions += (gb - batch_size)
            cond_g = condition.repeat(grpo_g, 1, 1)
            uncond_g = None if uncondition is None else uncondition.repeat(grpo_g, 1, 1)
            lengths_g = batch_lengths * grpo_g
            if self.options['grpo_shared_init_noise']:
                z_init = torch.randn(batch_size, model.latent_dim[0], model.latent_dim[-1],
                                     device=device, dtype=dtype) * scheduler.init_noise_sigma
                z_cur = z_init.repeat(grpo_g, 1, 1)
            else:
                z_cur = torch.randn(gb, model.latent_dim[0], model.latent_dim[-1],
                                    device=device, dtype=dtype) * scheduler.init_noise_sigma
            latents_traj = [z_cur.detach()]
            old_logps = []
            stoch_indices = []
            with torch.no_grad():
                for s_idx, timestep in enumerate(timesteps):
                    t_int = int(timestep)
                    noise = predict_noise_text(
                        model, z_cur, timestep.expand(gb), cond_g,
                        uncond_g, lengths_g, use_cfg=self.options['use_cfg'],
                    )
                    z_next, logp = ddim_step_with_logprob(
                        scheduler, noise, t_int, z_cur, eta=grpo_eta, logprob_reduction='sum',
                    )
                    if bool(ddim_stochastic_mask(scheduler, t_int, eta=grpo_eta)):
                        stoch_indices.append(s_idx)
                    latents_traj.append(z_next.detach())
                    old_logps.append(logp.detach())
                    z_cur = z_next
                if not stoch_indices:
                    raise RuntimeError('GRPO requires at least one stochastic DDIM transition (grpo_eta > 0)')

                rets_k, m2ms_k, crits_k, auths_k, banks_k = [], [], [], [], []
                batch_texts_g = batch_texts * grpo_g
                batch_ref_g = batch_reference.repeat(grpo_g, 1, 1)
                score_mb = max(batch_size, micro_bs)
                for s_start in range(0, gb, score_mb):
                    s_end = min(s_start + score_mb, gb)
                    z_sub = z_cur[s_start:s_end]
                    len_sub = lengths_g[s_start:s_end]
                    txt_sub = batch_texts_g[s_start:s_end]
                    ref_sub = batch_ref_g[s_start:s_end, :max(len_sub)]
                    feats_sub = model.vae.decode(z_sub.permute(1, 0, 2), len_sub)
                    mb_batch = {'motion': ref_sub, 'text': txt_sub, 'length': len_sub}
                    mb_sample = {
                        'features': feats_sub,
                        'lengths': torch.tensor(len_sub, device=device),
                        'texts': txt_sub,
                    }
                    _, info_sub = self.reward(model, mb_batch, mb_sample)
                    rets_k.append(info_sub['motionreward_retrieval'].detach().float())
                    m2ms_k.append(info_sub['motionreward_m2m'].detach().float())
                    crits_k.append(info_sub.get('motionreward_critic_raw', torch.zeros_like(rets_k[-1])).detach().float())
                    auths_k.append(info_sub.get('motionreward_authenticity_score', torch.zeros_like(rets_k[-1])).detach().float())
                    banks_k.append(info_sub.get('motionreward_bank_m2t', torch.zeros_like(rets_k[-1])).detach().float())
                    del feats_sub
                del batch_ref_g
                ret_m = torch.cat(rets_k, dim=0).view(grpo_g, batch_size)
                m2m_m = torch.cat(m2ms_k, dim=0).view(grpo_g, batch_size)
                crit_m = torch.cat(crits_k, dim=0).view(grpo_g, batch_size)
                auth_m = torch.cat(auths_k, dim=0).view(grpo_g, batch_size)
                bank_m = torch.cat(banks_k, dim=0).view(grpo_g, batch_size)
                score_m = ret_m + grpo_bank_s * bank_m + dpo_auth_s * auth_m + dpo_crit_s * crit_m + dpo_m2m_s * m2m_m
                grp_mean = score_m.mean(dim=0, keepdim=True)
                grp_std = score_m.std(dim=0, unbiased=False, keepdim=True)
                adv_m = ((score_m - grp_mean) / (grp_std + 1e-5)).clamp(-5.0, 5.0)
                adv_flat = adv_m.reshape(gb).detach()
                win_ret = float(ret_m.max(dim=0).values.mean())
                lose_ret = float(ret_m.min(dim=0).values.mean())

                # Precompute anchor means across stochastic steps once (no_grad)
                anc_means = {}
                if grpo_kl_beta > 0.0:
                    for s_idx in stoch_indices:
                        t_step = timesteps[s_idx]
                        t_int = int(t_step)
                        z_in = latents_traj[s_idx]
                        z_out = latents_traj[s_idx + 1]
                        anc_noise = predict_noise_text(
                            model, z_in, t_step.expand(gb), cond_g,
                            uncond_g, lengths_g, use_cfg=self.options['use_cfg'],
                            denoiser=self.dpo_anchor_denoiser,
                        )
                        _, _, anc_stats = ddim_step_with_logprob(
                            scheduler, anc_noise, t_int, z_in, eta=grpo_eta,
                            prev_sample=z_out, logprob_reduction='sum', return_stats=True,
                        )
                        anc_means[s_idx] = anc_stats['mean'].detach()

            num_stoch = len(stoch_indices)
            for _ in range(grpo_inner):
                self.optimizer.zero_grad(set_to_none=True)
                ep_loss = 0.0
                ep_pol_loss = 0.0
                ep_kl = 0.0
                ep_clipfrac = 0.0
                ep_approx_kl = 0.0
                for s_idx in stoch_indices:
                    t_step = timesteps[s_idx]
                    t_int = int(t_step)
                    z_in = latents_traj[s_idx]
                    z_out = latents_traj[s_idx + 1]
                    old_lp = old_logps[s_idx]
                    pol_noise = predict_noise_text(
                        model, z_in, t_step.expand(gb), cond_g,
                        uncond_g, lengths_g, use_cfg=self.options['use_cfg'],
                    )
                    _, new_lp, pol_stats = ddim_step_with_logprob(
                        scheduler, pol_noise, t_int, z_in, eta=grpo_eta,
                        prev_sample=z_out, logprob_reduction='sum', return_stats=True,
                    )
                    log_ratio = (new_lp - old_lp).clamp(-20.0, 20.0)
                    ratio = torch.exp(log_ratio)
                    unclipped = -adv_flat * ratio
                    clipped = -adv_flat * torch.clamp(ratio, 1.0 - grpo_clip, 1.0 + grpo_clip)
                    pol_loss_t = torch.maximum(unclipped, clipped).mean()
                    if grpo_kl_beta > 0.0:
                        kl_t = gaussian_transition_kl(
                            pol_stats['mean'], anc_means[s_idx], pol_stats['std'], reduction='sum'
                        ).mean()
                    else:
                        kl_t = torch.tensor(0.0, device=device)
                    loss_t = (pol_loss_t + grpo_kl_beta * kl_t) / num_stoch
                    if not torch.isfinite(loss_t):
                        raise FloatingPointError('Nonfinite GRPO alternating MR loss')
                    loss_t.backward()
                    ep_loss += float(loss_t.detach())
                    ep_pol_loss += float(pol_loss_t.detach()) / num_stoch
                    ep_kl += float(kl_t.detach()) / num_stoch
                    ep_clipfrac += float(((ratio.detach() - 1.0).abs() > grpo_clip).float().mean()) / num_stoch
                    ep_approx_kl += float((0.5 * log_ratio.detach().square()).mean()) / num_stoch
                    del pol_noise, new_lp, pol_stats, loss_t
                norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.options['max_grad_norm'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite GRPO alternating MR gradient')
                learning_rate = self._compute_lr(self.optimizer_updates)
                for group in self.optimizer.param_groups:
                    group['lr'] = learning_rate
                self.optimizer.step()
                self._update_ema()
                self.mr_updates += 1
                self.optimizer_updates += 1
                losses.append(ep_loss)
                reference_losses.append(ep_kl)
                norms.append(float(norm.detach()))
                learning_rates.append(learning_rate)
                step_obs = {
                    'reward': float(score_m.mean()),
                    'retrieval': float(ret_m.mean()),
                    'win_retrieval': win_ret,
                    'lose_retrieval': lose_ret,
                    'm2m': float(m2m_m.mean()),
                    'critic_raw': float(crit_m.mean()),
                    'authenticity_score': float(auth_m.mean()),
                    'grpo_pol_loss': ep_pol_loss,
                    'grpo_kl_step': ep_kl,
                    'grpo_clipfrac': ep_clipfrac,
                    'grpo_approx_kl': ep_approx_kl,
                    'grpo_grp_std': float(grp_std.mean()),
                    'grpo_bank_m2t': float(bank_m.mean()),
                }
                for key, val in step_obs.items():
                    observed[key] = observed.get(key, 0.) + val
                self.optimizer.zero_grad(set_to_none=True)
            del latents_traj, old_logps, anc_means, z_cur
            self.mr_batches += 1
            return

        if self.options['unroll_mode'] == 'bon_dpo':
            dpo_k = self.options['dpo_k']
            dpo_beta = self.options['dpo_beta']
            dpo_sft_w = self.options['dpo_sft_weight']
            dpo_t_draws = self.options['dpo_t_draws']
            dpo_auth_s = self.options['dpo_auth_scale']
            dpo_crit_s = self.options['dpo_critic_scale']
            dpo_m2m_s = self.options['dpo_m2m_scale']
            dpo_min_margin = self.options['dpo_min_margin']
            if self.dpo_anchor_denoiser is None:
                self.dpo_anchor_denoiser = copy.deepcopy(self.denoiser).eval()
                for p_anc in self.dpo_anchor_denoiser.parameters():
                    p_anc.requires_grad_(False)
            self.dpo_anchor_denoiser.to(device=device)
            window_starts[-1] = 0
            # Generate K independent on-manifold rollouts per prompt (no_grad)
            kb = dpo_k * batch_size
            self.mr_fresh_motions += (kb - batch_size)
            cond_k = condition.repeat(dpo_k, 1, 1)
            uncond_k = None if uncondition is None else uncondition.repeat(dpo_k, 1, 1)
            lengths_k = batch_lengths * dpo_k
            z_all = torch.randn(kb, model.latent_dim[0], model.latent_dim[-1],
                                device=device, dtype=dtype) * scheduler.init_noise_sigma
            with torch.no_grad():
                for timestep in timesteps:
                    noise = predict_noise_text(
                        model, z_all, timestep.expand(kb), cond_k,
                        uncond_k, lengths_k, use_cfg=self.options['use_cfg'],
                    )
                    z_all = scheduler.step(noise, int(timestep), z_all, eta=0.).prev_sample
                rets_k, m2ms_k, crits_k, auths_k = [], [], [], []
                batch_texts_k = batch_texts * dpo_k
                batch_ref_k = batch_reference.repeat(dpo_k, 1, 1)
                score_mb = max(batch_size, micro_bs)
                for s_start in range(0, kb, score_mb):
                    s_end = min(s_start + score_mb, kb)
                    z_sub = z_all[s_start:s_end]
                    len_sub = lengths_k[s_start:s_end]
                    txt_sub = batch_texts_k[s_start:s_end]
                    ref_sub = batch_ref_k[s_start:s_end, :max(len_sub)]
                    feats_sub = model.vae.decode(z_sub.permute(1, 0, 2), len_sub)
                    mb_batch = {'motion': ref_sub, 'text': txt_sub, 'length': len_sub}
                    mb_sample = {
                        'features': feats_sub,
                        'lengths': torch.tensor(len_sub, device=device),
                        'texts': txt_sub,
                    }
                    _, info_sub = self.reward(model, mb_batch, mb_sample)
                    rets_k.append(info_sub['motionreward_retrieval'].detach().float())
                    m2ms_k.append(info_sub['motionreward_m2m'].detach().float())
                    crits_k.append(info_sub.get('motionreward_critic_raw', torch.zeros_like(rets_k[-1])).detach().float())
                    auths_k.append(info_sub.get('motionreward_authenticity_score', torch.zeros_like(rets_k[-1])).detach().float())
                    del feats_sub
                del batch_ref_k
                ret_m = torch.cat(rets_k, dim=0).view(dpo_k, batch_size)
                m2m_m = torch.cat(m2ms_k, dim=0).view(dpo_k, batch_size)
                crit_m = torch.cat(crits_k, dim=0).view(dpo_k, batch_size)
                auth_m = torch.cat(auths_k, dim=0).view(dpo_k, batch_size)
                score_m = ret_m + dpo_auth_s * auth_m + dpo_crit_s * crit_m + dpo_m2m_s * m2m_m
                win_idx = score_m.argmax(dim=0)
                lose_idx = score_m.argmin(dim=0)
                b_arange = torch.arange(batch_size, device=device)
                z_grid = z_all.view(dpo_k, batch_size, model.latent_dim[0], model.latent_dim[-1])
                z_win = z_grid[win_idx, b_arange].detach()
                z_lose = z_grid[lose_idx, b_arange].detach()
                margin = (score_m[win_idx, b_arange] - score_m[lose_idx, b_arange]).detach()
                valid_mask = margin >= dpo_min_margin
                if not bool(valid_mask.any()):
                    valid_mask = margin > 0.0
                if not bool(valid_mask.any()):
                    valid_mask = torch.ones_like(valid_mask)
                v_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
                z_win_v = z_win.index_select(0, v_idx)
                z_lose_v = z_lose.index_select(0, v_idx)
                cond_v = condition.index_select(0, v_idx)
                uncond_v = None if uncondition is None else uncondition.index_select(0, v_idx)
                lengths_v = [batch_lengths[int(i)] for i in v_idx.tolist()]
                bv = len(lengths_v)

            dpo_use_cfg = self.options['dpo_use_cfg'] and uncond_v is not None and model.guidance_scale > 1.0
            dpo_detach_uncond = self.options['dpo_detach_uncond']
            num_train_t = model.noise_scheduler.config.num_train_timesteps
            self.optimizer.zero_grad(set_to_none=True)
            total_loss_val = 0.0
            dpo_loss_sum = 0.0
            sft_mse_sum = 0.0
            dpo_acc_sum = 0.0
            for d_idx in range(dpo_t_draws):
                t_lo = (d_idx * num_train_t) // dpo_t_draws
                t_hi = max(t_lo + 1, ((d_idx + 1) * num_train_t) // dpo_t_draws)
                t_d = torch.randint(t_lo, t_hi, (bv,), device=device, dtype=torch.long)
                eps = torch.randn_like(z_win_v)
                z_w_t = model.noise_scheduler.add_noise(z_win_v, eps, t_d)
                z_l_t = model.noise_scheduler.add_noise(z_lose_v, eps, t_d)
                z_cat = torch.cat([z_w_t, z_l_t], dim=0)
                t_cat = torch.cat([t_d, t_d], dim=0)
                cond_cat = torch.cat([cond_v, cond_v], dim=0)
                lengths_cat = lengths_v + lengths_v
                if dpo_use_cfg:
                    uncond_cat = torch.cat([uncond_v, uncond_v], dim=0)
                    if dpo_detach_uncond:
                        with torch.no_grad():
                            u_pol = model.denoiser(
                                sample=z_cat, timestep=t_cat, encoder_hidden_states=uncond_cat,
                                lengths=lengths_cat, return_dict=False,
                            )[0]
                    else:
                        u_pol = model.denoiser(
                            sample=z_cat, timestep=t_cat, encoder_hidden_states=uncond_cat,
                            lengths=lengths_cat, return_dict=False,
                        )[0]
                    c_pol = model.denoiser(
                        sample=z_cat, timestep=t_cat, encoder_hidden_states=cond_cat,
                        lengths=lengths_cat, return_dict=False,
                    )[0]
                    pred_pol = u_pol + model.guidance_scale * (c_pol - u_pol)
                    with torch.no_grad():
                        u_anc = self.dpo_anchor_denoiser(
                            sample=z_cat, timestep=t_cat, encoder_hidden_states=uncond_cat,
                            lengths=lengths_cat, return_dict=False,
                        )[0]
                        c_anc = self.dpo_anchor_denoiser(
                            sample=z_cat, timestep=t_cat, encoder_hidden_states=cond_cat,
                            lengths=lengths_cat, return_dict=False,
                        )[0]
                        pred_anc = u_anc + model.guidance_scale * (c_anc - u_anc)
                else:
                    pred_pol = model.denoiser(
                        sample=z_cat, timestep=t_cat, encoder_hidden_states=cond_cat,
                        lengths=lengths_cat, return_dict=False,
                    )[0]
                    with torch.no_grad():
                        pred_anc = self.dpo_anchor_denoiser(
                            sample=z_cat, timestep=t_cat, encoder_hidden_states=cond_cat,
                            lengths=lengths_cat, return_dict=False,
                        )[0]
                pol_w, pol_l = pred_pol[:bv], pred_pol[bv:]
                anc_w, anc_l = pred_anc[:bv], pred_anc[bv:]
                mse_pol_w = (pol_w - eps).float().pow(2).mean(dim=(1, 2))
                mse_pol_l = (pol_l - eps).float().pow(2).mean(dim=(1, 2))
                mse_anc_w = (anc_w - eps).float().pow(2).mean(dim=(1, 2))
                mse_anc_l = (anc_l - eps).float().pow(2).mean(dim=(1, 2))
                delta = (mse_pol_w - mse_anc_w) - (mse_pol_l - mse_anc_l)
                if dpo_beta > 0.0:
                    loss_dpo = -F.logsigmoid(-0.5 * dpo_beta * delta).mean()
                else:
                    loss_dpo = torch.tensor(0.0, device=device)
                loss_sft = mse_pol_w.mean()
                loss_draw = (loss_dpo + dpo_sft_w * loss_sft) / dpo_t_draws
                if not torch.isfinite(loss_draw):
                    raise FloatingPointError('Nonfinite BoN-DPO alternating MR loss')
                loss_draw.backward()
                total_loss_val += float(loss_draw.detach())
                dpo_loss_sum += float(loss_dpo.detach()) / dpo_t_draws
                sft_mse_sum += float(loss_sft.detach()) / dpo_t_draws
                dpo_acc_sum += float((delta.detach() < 0.0).float().mean()) / dpo_t_draws
                del z_w_t, z_l_t, z_cat, pred_pol, pred_anc, loss_draw
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.options['max_grad_norm'])
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite BoN-DPO alternating MR gradient')
            learning_rate = self._compute_lr(self.optimizer_updates)
            for group in self.optimizer.param_groups:
                group['lr'] = learning_rate
            self.optimizer.step()
            self._update_ema()
            self.mr_updates += 1
            self.optimizer_updates += 1
            losses.append(total_loss_val)
            reference_losses.append(0.0)
            norms.append(float(norm.detach()))
            learning_rates.append(learning_rate)
            step_obs = {
                'reward': float(score_m.mean()),
                'retrieval': float(ret_m.mean()),
                'win_retrieval': float(ret_m[win_idx, b_arange].mean()),
                'lose_retrieval': float(ret_m[lose_idx, b_arange].mean()),
                'm2m': float(m2m_m.mean()),
                'critic_raw': float(crit_m.mean()),
                'authenticity_score': float(auth_m.mean()),
                'dpo_margin': float(margin.mean()),
                'dpo_loss': dpo_loss_sum,
                'dpo_sft_mse': sft_mse_sum,
                'dpo_acc': dpo_acc_sum,
                'dpo_valid_frac': float(bv) / float(batch_size),
            }
            for key, val in step_obs.items():
                observed[key] = observed.get(key, 0.) + val
            self.optimizer.zero_grad(set_to_none=True)
            del z_all, z_grid, z_win, z_lose, z_win_v, z_lose_v
            self.mr_batches += 1
            return

        if self.options['unroll_mode'] in ('draft_k', 'draft_lv'):
            from torch.utils.checkpoint import checkpoint
            is_draft_lv = self.options['unroll_mode'] == 'draft_lv'
            draft_k = self.options['draft_k']
            detach_uncond = self.options['detach_uncond'] and self.options['use_cfg'] and model.guidance_scale > 1.0 and uncondition is not None
            start_grad = len(timesteps) if is_draft_lv else (len(timesteps) - draft_k)
            window_starts[-1] = len(timesteps) - draft_k
            aux_steps = set(self.options['draft_aux_steps']) if (not is_draft_lv and self.options['draft_aux_weight'] > 0.0) else set()
            aux_pred_x0s = []
            draft_worst_k = self.options['draft_worst_k']
            worst_k_obs = None
            if draft_worst_k > 1:
                z_inits = [latent] + [
                    torch.randn(batch_size, model.latent_dim[0], model.latent_dim[-1],
                                device=device, dtype=dtype) * scheduler.init_noise_sigma
                    for _ in range(draft_worst_k - 1)
                ]
                self.mr_fresh_motions += (draft_worst_k - 1) * batch_size
                rets_wk = []
                with torch.no_grad():
                    for z_init_k in z_inits:
                        z_k = z_init_k
                        for timestep in timesteps:
                            n_k = predict_noise_text(
                                model, z_k, timestep.expand(batch_size), condition,
                                uncondition, batch_lengths, use_cfg=self.options['use_cfg'],
                            )
                            z_k = scheduler.step(n_k, int(timestep), z_k, eta=0.).prev_sample
                        r_chunks = []
                        for s_start in range(0, batch_size, micro_bs):
                            s_end = min(s_start + micro_bs, batch_size)
                            len_sub = batch_lengths[s_start:s_end]
                            txt_sub = batch_texts[s_start:s_end]
                            ref_sub = batch_reference[s_start:s_end, :max(len_sub)]
                            feats_sub = model.vae.decode(z_k[s_start:s_end].permute(1, 0, 2), len_sub)
                            mb_batch = {'motion': ref_sub, 'text': txt_sub, 'length': len_sub}
                            mb_sample = {
                                'features': feats_sub,
                                'lengths': torch.tensor(len_sub, device=device),
                                'texts': txt_sub,
                            }
                            _, info_sub = self.reward(model, mb_batch, mb_sample)
                            r_chunks.append(info_sub['motionreward_retrieval'].detach().float())
                            del feats_sub
                        rets_wk.append(torch.cat(r_chunks, dim=0))
                    ret_wk_m = torch.stack(rets_wk, dim=0)  # [K, B]
                    worst_idx = ret_wk_m.argmin(dim=0)  # [B]
                    z_inits_t = torch.stack(z_inits, dim=0)  # [K, B, 1, D]
                    b_arange = torch.arange(batch_size, device=device)
                    latent = z_inits_t[worst_idx, b_arange].detach()
                    worst_k_obs = (
                        float(ret_wk_m.min(dim=0).values.mean()),
                        float(ret_wk_m.mean()),
                        float(ret_wk_m.max(dim=0).values.mean()),
                    )
                    del z_inits, z_inits_t, rets_wk, ret_wk_m

            def _predict_draft_noise(z_in, t_exp):
                if detach_uncond:
                    with torch.no_grad():
                        n_uncond = model.denoiser(
                            sample=z_in.detach(),
                            timestep=t_exp,
                            encoder_hidden_states=uncondition,
                            lengths=batch_lengths,
                            return_dict=False,
                        )[0]
                    n_cond = model.denoiser(
                        sample=z_in,
                        timestep=t_exp,
                        encoder_hidden_states=condition,
                        lengths=batch_lengths,
                        return_dict=False,
                    )[0]
                    return n_uncond + model.guidance_scale * (n_cond - n_uncond)
                return predict_noise_text(
                    model, z_in, t_exp, condition,
                    uncondition, batch_lengths, use_cfg=self.options['use_cfg'],
                )

            for index, timestep in enumerate(timesteps):
                if index < start_grad:
                    with torch.no_grad():
                        noise = predict_noise_text(
                            model, latent, timestep.expand(batch_size), condition,
                            uncondition, batch_lengths, use_cfg=self.options['use_cfg'],
                        )
                        latent = scheduler.step(noise, int(timestep), latent, eta=0.).prev_sample
                else:
                    if index == start_grad:
                        latent = latent.detach().requires_grad_(True)
                    t_int = int(timestep)
                    t_exp = timestep.expand(batch_size)
                    if index in aux_steps:
                        def step_fn_aux(z_in, t_exp=t_exp, t_int=t_int):
                            n = _predict_draft_noise(z_in, t_exp)
                            tr = scheduler.step(n, t_int, z_in, eta=0.)
                            return tr.prev_sample, tr.pred_original_sample
                        latent, aux_x0 = checkpoint(step_fn_aux, latent, use_reentrant=False)
                        aux_pred_x0s.append(aux_x0)
                    else:
                        def step_fn(z_in, t_exp=t_exp, t_int=t_int):
                            n = _predict_draft_noise(z_in, t_exp)
                            return scheduler.step(n, t_int, z_in, eta=0.).prev_sample
                        latent = checkpoint(step_fn, latent, use_reentrant=False)

            def score_latent_grad(target_z, record_metrics=False):
                l_grads = []
                m_sum = {}
                cnt = 0
                for start in range(0, batch_size, micro_bs):
                    end = min(start + micro_bs, batch_size)
                    mb = end - start
                    mb_lengths = batch_lengths[start:end]
                    mb_texts = batch_texts[start:end]
                    mb_ref = batch_reference[start:end, :max(mb_lengths)]
                    z_chunk = target_z[start:end].detach().requires_grad_(True)
                    features = model.vae.decode(z_chunk.permute(1, 0, 2), mb_lengths)
                    mb_batch = {'motion': mb_ref, 'text': mb_texts, 'length': mb_lengths}
                    mb_sample = {
                        'features': features,
                        'lengths': torch.tensor(mb_lengths, device=device),
                        'texts': mb_texts,
                    }
                    measured = self.reward.score_with_gradient(mb_batch, mb_sample)
                    grad_features = measured['gradient'].detach().to(features)
                    if grad_features.shape != features.shape or not features.requires_grad or not torch.isfinite(grad_features).all():
                        raise RuntimeError('Invalid MotionReward gradient or disconnected VAE decode')
                    grad_z = torch.autograd.grad((features * grad_features).sum(), z_chunk)[0]
                    if not torch.isfinite(grad_z).all():
                        raise FloatingPointError('Nonfinite VAE-decoded terminal latent gradient')
                    l_grads.append(grad_z.detach())
                    if record_metrics:
                        if infonce and 'contrastive_score' not in measured:
                            raise RuntimeError('InfoNCE worker must return its actual contrastive_score')
                        monitor = dict(measured)
                        if infonce:
                            monitor['gradient_reward'] = measured['reward']
                            monitor['reward'] = measured['reward'] + self.worker_options.get('retrieval_weight', 1.) * (
                                measured['retrieval'] - measured['contrastive_score'])
                        for key in ('reward', 'retrieval', 'm2m', 'critic_raw', 'authenticity_score',
                                    'gradient_reward', 'contrastive_score'):
                            if key in monitor:
                                val = float(monitor[key].detach().float().sum())
                                if not math.isfinite(val):
                                    raise FloatingPointError('Nonfinite actual MotionReward score: ' + key)
                                m_sum[key] = m_sum.get(key, 0.) + val
                    cnt += mb
                    del z_chunk, features, measured, grad_features, grad_z
                return torch.cat(l_grads, dim=0), m_sum, cnt

            # Exact chain-rule micro-batching at terminal z_0 (+ optional deep-supervision aux pred_x0s)
            full_grad_z, step_metrics_sum, step_count = score_latent_grad(latent, record_metrics=True)
            if worst_k_obs is not None:
                step_metrics_sum['worst_k_ret'] = worst_k_obs[0] * step_count
                step_metrics_sum['mean_k_ret'] = worst_k_obs[1] * step_count
                step_metrics_sum['best_k_ret'] = worst_k_obs[2] * step_count
            aux_loss = torch.tensor(0.0, device=device)
            if aux_pred_x0s:
                aux_w = self.options['draft_aux_weight'] / len(aux_pred_x0s)
                for aux_x0 in aux_pred_x0s:
                    aux_gz, _, _ = score_latent_grad(aux_x0, record_metrics=False)
                    aux_loss = aux_loss - aux_w * (aux_x0 * aux_gz).sum() / batch_size
                    del aux_gz
            reference_loss = torch.tensor(0.0, device=device)
            z_reg_loss = torch.tensor(0.0, device=device)
            l_mu_w = self.options['latent_mu_weight']
            l_var_w = self.options['latent_var_weight']
            l_cov_w = self.options['latent_cov_weight']
            l_nce_w = self.options['latent_nce_weight']
            if is_draft_lv:
                if l_mu_w > 0.0 or l_var_w > 0.0 or l_cov_w > 0.0 or l_nce_w > 0.0:
                    z0_req = latent.detach().requires_grad_(True)
                    with torch.no_grad():
                        z_gt_s, dist_gt = model.vae.encode(batch_reference, batch_lengths)
                        z_gt_s = z_gt_s.permute(1, 0, 2).squeeze(1).float()
                        z_gt_mu = dist_gt.loc.permute(1, 0, 2).squeeze(1).float()
                    z0_f = z0_req.squeeze(1).float()
                    lv_zreg = torch.tensor(0.0, device=device)
                    if l_mu_w > 0.0:
                        l_mu = F.mse_loss(z0_f.mean(0), z_gt_s.mean(0))
                        lv_zreg = lv_zreg + l_mu_w * l_mu
                        step_metrics_sum['latent_mu_mse'] = float(l_mu.detach()) * step_count
                    if l_var_w > 0.0:
                        l_var = F.mse_loss(z0_f.var(0, unbiased=True), z_gt_s.var(0, unbiased=True))
                        lv_zreg = lv_zreg + l_var_w * l_var
                        step_metrics_sum['latent_var_mse'] = float(l_var.detach()) * step_count
                    if l_cov_w > 0.0:
                        z0c = z0_f - z0_f.mean(0)
                        zgc = z_gt_s - z_gt_s.mean(0)
                        denom = max(1, batch_size - 1)
                        l_cov = F.mse_loss((z0c.T @ z0c) / denom, (zgc.T @ zgc) / denom)
                        lv_zreg = lv_zreg + l_cov_w * l_cov
                        step_metrics_sum['latent_cov_mse'] = float(l_cov.detach()) * step_count
                    if l_nce_w > 0.0:
                        l_t = self.options['latent_nce_temp']
                        z0_n = F.normalize(z0_f, dim=-1, eps=1e-8)
                        zg_n = F.normalize(z_gt_mu, dim=-1, eps=1e-8)
                        l_logits = (z0_n @ zg_n.T) / l_t
                        l_nce = -l_t * (l_logits.diagonal() - torch.logsumexp(l_logits, dim=-1)).mean()
                        lv_zreg = lv_zreg + l_nce_w * l_nce
                        step_metrics_sum['latent_cos'] = float((z0_n * zg_n).sum(-1).mean().detach()) * step_count
                        step_metrics_sum['latent_nce'] = float(l_nce.detach()) * step_count
                    grad_zreg = torch.autograd.grad(lv_zreg, z0_req)[0]
                    full_grad_z = full_grad_z - grad_zreg.detach() * batch_size
                    del z0_req, lv_zreg, grad_zreg

                alphas_cumprod = model.noise_scheduler.alphas_cumprod.to(device=device, dtype=torch.float32)
                cand_ts = timesteps[len(timesteps) - draft_k:]
                n_draws = self.options['draft_lv_draws']
                z0_det = latent.detach()
                g_det = full_grad_z.detach()
                self.optimizer.zero_grad(set_to_none=True)
                lv_loss_val = 0.0
                for _ in range(n_draws):
                    pick = torch.randint(0, len(cand_ts), (batch_size,), device=device)
                    t_lv = cand_ts[pick]
                    alpha_bar = alphas_cumprod[t_lv.long()].view(batch_size, 1, 1)
                    sqrt_ab = torch.sqrt(alpha_bar).to(dtype)
                    sqrt_omab = torch.sqrt((1.0 - alpha_bar).clamp(min=1e-8)).to(dtype)
                    eps_lv = torch.randn_like(z0_det)
                    z_noisy_lv = sqrt_ab * z0_det + sqrt_omab * eps_lv
                    eps_pred_lv = _predict_draft_noise(z_noisy_lv, t_lv)
                    loss_draw = ((sqrt_omab * eps_pred_lv) * g_det).sum() / (batch_size * n_draws)
                    if not torch.isfinite(loss_draw):
                        raise FloatingPointError('Nonfinite DRaFT-LV alternating MR loss')
                    loss_draw.backward()
                    lv_loss_val += float(loss_draw.detach())
                    del z_noisy_lv, eps_pred_lv, loss_draw
                diff_w = self.options['diff_loss_weight']
                if diff_w > 0.0:
                    with torch.no_grad():
                        z_gt_d, _ = model.vae.encode(batch_reference, batch_lengths)
                        z_gt_d = z_gt_d.permute(1, 0, 2).to(dtype)
                        eps_d = torch.randn_like(z_gt_d)
                        t_d = torch.randint(0, model.noise_scheduler.config.num_train_timesteps, (batch_size,), device=device, dtype=torch.long)
                        z_noisy = model.noise_scheduler.add_noise(z_gt_d, eps_d, t_d)
                        if uncondition is not None:
                            drop_mask = (torch.rand(batch_size, device=device) < 0.1).view(batch_size, 1, 1)
                            cond_d = torch.where(drop_mask, uncondition, condition)
                        else:
                            cond_d = condition
                    eps_pred = model.denoiser(
                        sample=z_noisy, timestep=t_d, encoder_hidden_states=cond_d,
                        lengths=batch_lengths, return_dict=False,
                    )[0]
                    l_diff = F.mse_loss(eps_pred, eps_d)
                    (diff_w * l_diff).backward()
                    lv_loss_val += float((diff_w * l_diff).detach())
                    step_metrics_sum['diff_mse'] = float(l_diff.detach()) * step_count
                norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.options['max_grad_norm'])
                if not torch.isfinite(norm):
                    raise FloatingPointError('Nonfinite DRaFT-LV alternating MR gradient')
                learning_rate = self._compute_lr(self.optimizer_updates)
                for group in self.optimizer.param_groups:
                    group['lr'] = learning_rate
                self.optimizer.step()
                self._update_ema()
                self.mr_updates += 1
                self.optimizer_updates += 1
                losses.append(lv_loss_val)
                reference_losses.append(0.0)
                norms.append(float(norm.detach()))
                learning_rates.append(learning_rate)
                for key, total_val in step_metrics_sum.items():
                    observed[key] = observed.get(key, 0.) + (total_val / step_count)
                self.optimizer.zero_grad(set_to_none=True)
                del full_grad_z, aux_pred_x0s, aux_loss, reference_loss, latent
                self.mr_batches += 1
                return

            if l_mu_w > 0.0 or l_var_w > 0.0 or l_cov_w > 0.0 or l_nce_w > 0.0:
                with torch.no_grad():
                    z_gt_s, dist_gt = model.vae.encode(batch_reference, batch_lengths)
                    z_gt_s = z_gt_s.permute(1, 0, 2).squeeze(1).float()
                    z_gt_mu = dist_gt.loc.permute(1, 0, 2).squeeze(1).float()
                z0_f = latent.squeeze(1).float()
                if l_mu_w > 0.0:
                    l_mu = F.mse_loss(z0_f.mean(0), z_gt_s.mean(0))
                    z_reg_loss = z_reg_loss + l_mu_w * l_mu
                    step_metrics_sum['latent_mu_mse'] = float(l_mu.detach()) * step_count
                if l_var_w > 0.0:
                    l_var = F.mse_loss(z0_f.var(0, unbiased=True), z_gt_s.var(0, unbiased=True))
                    z_reg_loss = z_reg_loss + l_var_w * l_var
                    step_metrics_sum['latent_var_mse'] = float(l_var.detach()) * step_count
                if l_cov_w > 0.0:
                    z0c = z0_f - z0_f.mean(0)
                    zgc = z_gt_s - z_gt_s.mean(0)
                    denom = max(1, batch_size - 1)
                    l_cov = F.mse_loss((z0c.T @ z0c) / denom, (zgc.T @ zgc) / denom)
                    z_reg_loss = z_reg_loss + l_cov_w * l_cov
                    step_metrics_sum['latent_cov_mse'] = float(l_cov.detach()) * step_count
                if l_nce_w > 0.0:
                    l_t = self.options['latent_nce_temp']
                    z0_n = F.normalize(z0_f, dim=-1, eps=1e-8)
                    zg_n = F.normalize(z_gt_mu, dim=-1, eps=1e-8)
                    l_logits = (z0_n @ zg_n.T) / l_t
                    l_nce = -l_t * (l_logits.diagonal() - torch.logsumexp(l_logits, dim=-1)).mean()
                    z_reg_loss = z_reg_loss + l_nce_w * l_nce
                    step_metrics_sum['latent_cos'] = float((z0_n * zg_n).sum(-1).mean().detach()) * step_count
                    step_metrics_sum['latent_nce'] = float(l_nce.detach()) * step_count
            diff_w = self.options['diff_loss_weight']
            if diff_w > 0.0:
                with torch.no_grad():
                    z_gt_d, _ = model.vae.encode(batch_reference, batch_lengths)
                    z_gt_d = z_gt_d.permute(1, 0, 2).to(dtype)
                    eps_d = torch.randn_like(z_gt_d)
                    t_d = torch.randint(0, model.noise_scheduler.config.num_train_timesteps, (batch_size,), device=device, dtype=torch.long)
                    z_noisy = model.noise_scheduler.add_noise(z_gt_d, eps_d, t_d)
                    if uncondition is not None:
                        drop_mask = (torch.rand(batch_size, device=device) < 0.1).view(batch_size, 1, 1)
                        cond_d = torch.where(drop_mask, uncondition, condition)
                    else:
                        cond_d = condition
                eps_pred = model.denoiser(
                    sample=z_noisy, timestep=t_d, encoder_hidden_states=cond_d,
                    lengths=batch_lengths, return_dict=False,
                )[0]
                l_diff = F.mse_loss(eps_pred, eps_d)
                z_reg_loss = z_reg_loss + diff_w * l_diff
                step_metrics_sum['diff_mse'] = float(l_diff.detach()) * step_count
            loss = -(latent * full_grad_z).sum() / batch_size + aux_loss + z_reg_loss
            if not torch.isfinite(loss):
                raise FloatingPointError('Nonfinite DRaFT-K alternating MR loss')
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.options['max_grad_norm'])
            if not torch.isfinite(norm):
                raise FloatingPointError('Nonfinite DRaFT-K alternating MR gradient')
            learning_rate = self._compute_lr(self.optimizer_updates)
            for group in self.optimizer.param_groups:
                group['lr'] = learning_rate
            self.optimizer.step()
            self._update_ema()
            self.mr_updates += 1
            self.optimizer_updates += 1
            losses.append(float(loss.detach()))
            reference_losses.append(float(reference_loss.detach()))
            norms.append(float(norm.detach()))
            learning_rates.append(learning_rate)
            for key, total_val in step_metrics_sum.items():
                observed[key] = observed.get(key, 0.) + (total_val / step_count)
            self.optimizer.zero_grad(set_to_none=True)
            del full_grad_z, aux_pred_x0s, aux_loss, loss, reference_loss, latent
            self.mr_batches += 1
            return

        for index, timestep in enumerate(timesteps):
            enabled = index in enabled_positions
            with torch.set_grad_enabled(enabled):
                noise = predict_noise_text(
                    model, latent, timestep.expand(batch_size), condition,
                    uncondition, batch_lengths, use_cfg=self.options['use_cfg'],
                )
                transition = scheduler.step(noise, int(timestep), latent, eta=0.)
                following = transition.prev_sample.detach()
                if enabled:
                    if index < reward_t_switch:
                        decode_latent = transition.pred_original_sample
                        step_reward_t = None
                    else:
                        decode_latent = transition.prev_sample
                        step_reward_t = min(int(timestep), reward_max_t - 1)

                    # Exact chain-rule micro-batching over VAE decode + MotionReward
                    latent_grads = []
                    step_metrics_sum = {}
                    step_count = 0
                    for start in range(0, batch_size, micro_bs):
                        end = min(start + micro_bs, batch_size)
                        mb = end - start
                        mb_lengths = batch_lengths[start:end]
                        mb_texts = batch_texts[start:end]
                        mb_ref = batch_reference[start:end, :max(mb_lengths)]
                        z_chunk = decode_latent[start:end].detach().requires_grad_(True)
                        features = model.vae.decode(z_chunk.permute(1, 0, 2), mb_lengths)
                        mb_batch = {'motion': mb_ref, 'text': mb_texts, 'length': mb_lengths}
                        mb_sample = {
                            'features': features,
                            'lengths': torch.tensor(mb_lengths, device=device),
                            'texts': mb_texts,
                        }
                        if step_reward_t is not None:
                            mb_sample['reward_timestep'] = torch.full((mb,), step_reward_t, dtype=torch.long, device=device)
                        measured = self.reward.score_with_gradient(mb_batch, mb_sample)
                        grad_features = measured['gradient'].detach().to(features)
                        if grad_features.shape != features.shape or not features.requires_grad or not torch.isfinite(grad_features).all():
                            raise RuntimeError('Invalid MotionReward gradient or disconnected VAE decode')
                        grad_z = torch.autograd.grad((features * grad_features).sum(), z_chunk)[0]
                        if not torch.isfinite(grad_z).all():
                            raise FloatingPointError('Nonfinite VAE-decoded latent gradient')
                        latent_grads.append(grad_z.detach())

                        if infonce and 'contrastive_score' not in measured:
                            raise RuntimeError('InfoNCE worker must return its actual contrastive_score')
                        monitor = dict(measured)
                        if infonce:
                            monitor['gradient_reward'] = measured['reward']
                            monitor['reward'] = measured['reward'] + self.worker_options.get('retrieval_weight', 1.) * (
                                measured['retrieval'] - measured['contrastive_score'])
                        for key in ('reward', 'retrieval', 'm2m', 'critic_raw', 'authenticity_score',
                                    'gradient_reward', 'contrastive_score'):
                            if key in monitor:
                                val = float(monitor[key].detach().float().sum())
                                if not math.isfinite(val):
                                    raise FloatingPointError('Nonfinite actual MotionReward score: ' + key)
                                step_metrics_sum[key] = step_metrics_sum.get(key, 0.) + val
                        step_count += mb
                        del z_chunk, features, measured, monitor, grad_features, grad_z

                    full_grad_z = torch.cat(latent_grads, dim=0)
                    with torch.no_grad():
                        base_noise = predict_noise_text(
                            model, latent, timestep.expand(batch_size), condition,
                            uncondition, batch_lengths, use_cfg=self.options['use_cfg'],
                            denoiser=self.reference_denoiser,
                        )
                    reference_loss = F.mse_loss(noise, base_noise)
                    loss = -(decode_latent * full_grad_z).sum() / batch_size
                    if ref_weight > 0.0:
                        loss = loss + ref_weight * reference_loss
                    if not torch.isfinite(loss):
                        raise FloatingPointError('Nonfinite alternating MR loss')
                    self.optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(self.parameters, self.options['max_grad_norm'])
                    if not torch.isfinite(norm):
                        raise FloatingPointError('Nonfinite alternating MR gradient')
                    learning_rate = self._compute_lr(self.optimizer_updates)
                    for group in self.optimizer.param_groups:
                        group['lr'] = learning_rate
                    self.optimizer.step()
                    self._update_ema()
                    self.mr_updates += 1
                    self.optimizer_updates += 1
                    losses.append(float(loss.detach()))
                    reference_losses.append(float(reference_loss.detach()))
                    norms.append(float(norm.detach()))
                    learning_rates.append(learning_rate)
                    for key, total_val in step_metrics_sum.items():
                        observed[key] = observed.get(key, 0.) + (total_val / step_count)
                    self.optimizer.zero_grad(set_to_none=True)
                    del full_grad_z, latent_grads, loss, reference_loss, base_noise
            latent = following
            del noise, transition
        self.mr_batches += 1

    def run_round(self, model, sample, texts, lengths):
        if self.closed or model.denoiser is not self.denoiser:
            raise RuntimeError('Alternating MR is closed or bound to another policy')
        if torch.is_inference_mode_enabled():
            raise RuntimeError('Alternating MR needs autograd outside inference_mode')
        fresh_train = self.options['condition_source'] == 'fresh_train'
        stream_fresh = fresh_train and self.options['stream_fresh_train']
        round_data_seed = self.options['data_seed'] + self.mr_rounds
        device, dtype = self.parameters[0].device, self.parameters[0].dtype
        if next(self.reference_denoiser.parameters()).device != device:
            raise ValueError('Original reference and policy must be on the same device')

        scheduler = copy.deepcopy(model.scheduler)
        scheduler.set_timesteps(self.options['num_inference_steps'])
        timesteps = scheduler.timesteps.to(device)
        if len(timesteps) != self.options['num_inference_steps']:
            raise ValueError('Native scheduler did not provide num_inference_steps timesteps')

        modes = [(module, module.training) for module in model.modules()]
        vae_flags = [(parameter, parameter.requires_grad) for parameter in model.vae.parameters()]
        observed = {}
        losses, reference_losses, norms, learning_rates, window_starts = [], [], [], [], []
        before_updates, before_fresh = self.mr_updates, self.mr_fresh_motions

        try:
            self.optimizer.zero_grad(set_to_none=True)
            model.eval()
            if self.options['denoiser_train_mode']:
                model.denoiser.train()
            for parameter, _ in vae_flags:
                parameter.requires_grad_(False)

            if stream_fresh:
                loader = self._fresh_train_loader(round_data_seed)
                iterator = iter(loader)
                for _ in range(self.options['batches_per_round']):
                    try:
                        raw_batch = next(iterator)
                    except StopIteration:
                        iterator = iter(loader)
                        raw_batch = next(iterator)
                    batch_texts = list(raw_batch['text'])
                    batch_lengths = (
                        raw_batch['length'].detach().cpu().tolist()
                        if torch.is_tensor(raw_batch['length']) else list(raw_batch['length'])
                    )
                    batch_lengths = [int(v) for v in batch_lengths]
                    batch_ref = raw_batch['motion'].detach()
                    if not batch_texts or len(batch_texts) != len(batch_lengths) or batch_ref.ndim != 3 or batch_ref.shape[-1] != 263:
                        raise ValueError('Fresh MR batch must contain aligned actual TRAIN motion/text/length')
                    condition, uncondition = self._encode_texts_chunked(model, batch_texts)
                    condition = condition.to(device)
                    uncondition = None if uncondition is None else uncondition.to(device)
                    batch_ref = batch_ref[:, :max(batch_lengths)].to(device)
                    self._run_batch(
                        model, scheduler, timesteps, batch_texts, batch_lengths,
                        condition, uncondition, batch_ref, device, dtype,
                        observed, losses, reference_losses, norms, learning_rates, window_starts,
                    )
                    del condition, uncondition, batch_ref
            else:
                fresh_batch_sizes = None
                if fresh_train:
                    sample, texts, lengths, fresh_batch_sizes = self._fresh_train_sample(model, round_data_seed)
                texts, lengths = list(texts), [int(value) for value in lengths]
                count = len(texts)
                groups = sample.get('condition_group_ids')
                if torch.is_tensor(groups):
                    groups = groups.detach().cpu().tolist()
                if groups is None or len(groups) != count or len(lengths) != count:
                    raise ValueError('Need aligned condition IDs, texts and lengths')
                required = sum(fresh_batch_sizes) if fresh_train else self.options['batch_size'] * self.options['batches_per_round']
                selected, seen = [], {}
                for index, group in enumerate(groups):
                    condition_key = (texts[index], lengths[index])
                    if group in seen and seen[group] != condition_key:
                        raise ValueError('A condition group changed text or length')
                    if group not in seen and len(selected) < required:
                        selected.append(index)
                    seen[group] = condition_key
                if len(selected) != required or any(lengths[index] < 1 for index in selected):
                    raise ValueError('Need at least batch_size*batches_per_round distinct valid TRAIN conditions')
                reference = sample.get('reference_motion')
                if not torch.is_tensor(reference) or reference.ndim != 3 or reference.shape[0] != count or reference.shape[-1] != 263:
                    raise ValueError('MR M2M requires the actual normalized TRAIN reference_motion [B,T,263]')
                if max(lengths[index] for index in selected) > reference.shape[1] or not torch.isfinite(reference).all():
                    raise ValueError('Invalid actual TRAIN reference motion')
                conditional, unconditional = sample.get('cond_embeds'), sample.get('uncond_embeds')
                if conditional is None or conditional.shape[0] != count or \
                        (unconditional is not None and unconditional.shape[0] != count) or \
                        (self.options['use_cfg'] and model.guidance_scale > 1. and unconditional is None):
                    raise ValueError('Require aligned cached text embeddings (no CLIP re-encoding)')
                self.reward.warm_texts([texts[index] for index in selected])
                batch_size = self.options['batch_size']
                if fresh_train:
                    batch_slots = []
                    offset = 0
                    for size in fresh_batch_sizes:
                        batch_slots.append(selected[offset:offset + size])
                        offset += size
                else:
                    batch_slots = [selected[start:start + batch_size] for start in range(0, required, batch_size)]
                for slots in batch_slots:
                    indices = torch.tensor(slots, dtype=torch.long, device=device)
                    batch_lengths = [lengths[index] for index in slots]
                    batch_texts = [texts[index] for index in slots]
                    condition = conditional.index_select(0, indices.to(conditional.device)).detach().to(device)
                    uncondition = (
                        unconditional.index_select(0, indices.to(unconditional.device)).detach().to(device)
                        if unconditional is not None else None
                    )
                    batch_ref = reference.index_select(0, indices.to(reference.device))[:, :max(batch_lengths)].detach().to(device)
                    self._run_batch(
                        model, scheduler, timesteps, batch_texts, batch_lengths,
                        condition, uncondition, batch_ref, device, dtype,
                        observed, losses, reference_losses, norms, learning_rates, window_starts,
                    )
                    del condition, uncondition, batch_ref

            self.mr_rounds += 1
            if self.options['unroll_mode'] in ('bon_dpo', 'grpo') and self.options['dpo_update_anchor_every_round'] and self.dpo_anchor_denoiser is not None:
                self.dpo_anchor_denoiser.load_state_dict(self.denoiser.state_dict(), strict=True)
            updates_this_round = self.mr_updates - before_updates
            metrics = {
                'updates_this_round': float(updates_this_round),
                'optimizer_step': float(self.mr_updates),
                'optimizer_updates': float(self.optimizer_updates),
                'mr_batches_total': float(self.mr_batches),
                'fresh_motions_this_round': float(self.mr_fresh_motions - before_fresh),
                'fresh_motions_total': float(self.mr_fresh_motions),
                'rounds': float(self.mr_rounds),
                'batch_size': float(self.options['batch_size']),
                'micro_batch_size': float(self.options['micro_batch_size'] or self.options['batch_size']),
                'batches_per_round': float(self.options['batches_per_round']),
                'condition_source_fresh_train': float(fresh_train),
                'infonce_enabled': float(self.worker_options.get('gradient_retrieval_objective', 'cosine') in ('infonce', 'bank_infonce', 'sym_infonce', 'batch32_infonce')),
                'contrastive_temperature': float(self.worker_options.get('contrastive_temperature', .1)),
                'data_seed_round': float(round_data_seed) if fresh_train else -1.,
                'gradient_steps': float(self.options['gradient_steps']),
                'gradient_span': float(self.options['gradient_span']),
                'draft_k_enabled': float(self.options['unroll_mode'] in ('draft_k', 'draft_lv')),
                'draft_k': float(self.options['draft_k']),
                'curriculum_enabled': float(self.options['curriculum']),
                'reward_t_switch': float(self.options['reward_t_switch']),
                'first_gradient_index': float(window_starts[0]),
                'last_gradient_index': float(
                    len(timesteps) - 1 if self.options['unroll_mode'] in ('draft_k', 'draft_lv', 'bon_dpo', 'grpo', 'bon_distill')
                    else window_starts[-1] + self.options['gradient_span'] - 1
                ),
                'learning_rate_first': learning_rates[0],
                'learning_rate_last': learning_rates[-1],
                'gradient_norm': sum(norms) / updates_this_round,
                'loss': sum(losses) / updates_this_round,
                'reference_noise_mse': sum(reference_losses) / updates_this_round,
                'reference_noise_mse_weight': self.options['reference_noise_mse_weight'],
                'alternating_adam': 1.,
            }
            metrics.update({'mr_' + key: value / updates_this_round for key, value in observed.items()})
            if any(not math.isfinite(value) for value in metrics.values()):
                raise FloatingPointError('Alternating MR returned a nonfinite metric')
            return metrics
        finally:
            self.optimizer.zero_grad(set_to_none=True)
            for parameter, requires_grad in vae_flags:
                parameter.requires_grad_(requires_grad)
            for module, training in modes:
                module.training = training
            if device.type == 'cuda':
                torch.cuda.empty_cache()
