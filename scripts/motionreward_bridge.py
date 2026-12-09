"""MotionReward RPC (CPU or CUDA): Stage 1 retrieval+M2M, Stage 2 critic, Stage 3 AI detection.

Supports optional GPU acceleration for the lightweight motion encoder while keeping
Sentence-T5-Large on CPU (and optionally loading a verified frozen T5 text cache).
"""
import atexit
import contextlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace


def worker(config_path):
    cfg = json.loads(Path(config_path).read_text())
    device_name = str(cfg.get('device', 'cpu'))
    text_device_name = str(cfg.get('text_device', 'cpu'))
    if device_name not in ('cpu', 'cuda'):
        raise ValueError('device must be cpu or cuda')
    if text_device_name not in ('cpu', 'cuda'):
        raise ValueError('text_device must be cpu or cuda')
    env_updates = {'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'TOKENIZERS_PARALLELISM': 'false'}
    if device_name == 'cpu' and text_device_name == 'cpu':
        env_updates['CUDA_VISIBLE_DEVICES'] = ''
    os.environ.update(env_updates)

    import numpy as np
    import torch
    import torch.nn.functional as F

    if device_name == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('MotionReward worker configured for device=cuda but CUDA is unavailable')
    device = torch.device(device_name)

    retrieval_weight = float(cfg.get('retrieval_weight', 1.))
    m2m_weight = float(cfg.get('m2m_weight', 1.))
    m2m_contrastive_weight = float(cfg.get('m2m_contrastive_weight', 0.))
    mr_mu_weight = float(cfg.get('mr_mu_weight', 0.))
    mr_cov_weight = float(cfg.get('mr_cov_weight', 0.))
    m2m_l2_weight = float(cfg.get('m2m_l2_weight', 0.))
    m2t_l2_weight = float(cfg.get('m2t_l2_weight', 0.))
    m2t_cosine_weight = float(cfg.get('m2t_cosine_weight', 0.))
    m2t_kl_weight = float(cfg.get('m2t_kl_weight', 0.))
    m2m_kl_weight = float(cfg.get('m2m_kl_weight', 0.))
    paraphrase_alpha = float(cfg.get('paraphrase_alpha', 0.))
    paraphrase_cache_path = cfg.get('paraphrase_cache_path')
    retrieval_objective = cfg.get('gradient_retrieval_objective', 'cosine')
    temperature = float(cfg.get('contrastive_temperature', .1))
    bank_fn_threshold = float(cfg.get('bank_fn_threshold', .85))
    symmetric_infonce = bool(cfg.get('symmetric_infonce', True))
    legacy_t2m_exact_match = bool(cfg.get('legacy_t2m_exact_match', False))
    antonym_unmask = bool(cfg.get('antonym_unmask', False))
    ret_softcap = float(cfg.get('ret_softcap', 0.0))
    focal_gamma = float(cfg.get('focal_gamma', 0.0))
    long_cap_boost = float(cfg.get('long_cap_boost', 1.0))
    posterior_samples = cfg.get('gradient_posterior_samples', 0)
    posterior_mc_seed = cfg.get('posterior_mc_seed', 1729)
    if type(posterior_samples) is not int or (posterior_samples != 0 and (posterior_samples < 2 or posterior_samples % 2)):
        raise ValueError('gradient_posterior_samples must be 0 or a positive even integer >= 2')
    if type(posterior_mc_seed) is not int or not 0 <= posterior_mc_seed < 2 ** 63:
        raise ValueError('posterior_mc_seed must be a nonnegative 63-bit integer')
    if retrieval_objective not in ('cosine', 'infonce', 'bank_infonce', 'sym_infonce', 'batch32_infonce'):
        raise ValueError('gradient_retrieval_objective must be cosine, infonce, bank_infonce, sym_infonce, or batch32_infonce')
    if posterior_samples and retrieval_objective != 'cosine':
        raise ValueError('Posterior MC currently requires gradient_retrieval_objective=cosine')
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError('contrastive_temperature must be finite and > 0')
    if not math.isfinite(bank_fn_threshold) or not 0.0 < bank_fn_threshold <= 1.0:
        raise ValueError('bank_fn_threshold must be in (0, 1]')
    if not math.isfinite(retrieval_weight) or not math.isfinite(m2m_weight) or not math.isfinite(m2m_contrastive_weight):
        raise ValueError('retrieval_weight, m2m_weight, and m2m_contrastive_weight must be finite')

    if bool(cfg.get('critic_lora')) != bool(cfg.get('critic_head')):
        raise ValueError('critic_lora and critic_head must be supplied together')
    critic_lora = Path(cfg['critic_lora']) if cfg.get('critic_lora') else None
    critic_head = Path(cfg['critic_head']) if cfg.get('critic_head') else None
    if critic_lora and (not critic_lora.is_file() or not critic_head.is_file()):
        raise FileNotFoundError('Both configured critic checkpoint files must exist')
    critic_weight = float(cfg.get('critic_weight', .0002))
    if not math.isfinite(critic_weight):
        raise ValueError('critic_weight must be finite')

    if bool(cfg.get('ai_lora')) != bool(cfg.get('ai_head')):
        raise ValueError('ai_lora and ai_head must be supplied together')
    ai_lora = Path(cfg['ai_lora']) if cfg.get('ai_lora') else None
    ai_head = Path(cfg['ai_head']) if cfg.get('ai_head') else None
    if ai_lora and (not ai_lora.is_file() or not ai_head.is_file()):
        raise FileNotFoundError('Both configured ai_detection checkpoint files must exist')
    authenticity_weight = float(cfg.get('authenticity_weight', .0002))
    if not math.isfinite(authenticity_weight):
        raise ValueError('authenticity_weight must be finite')
    authenticity_mode = str(cfg.get('authenticity_mode', 'logprob'))
    if authenticity_mode not in ('logprob', 'prob'):
        raise ValueError('authenticity_mode must be logprob or prob')

    posterior_generator = torch.Generator(device='cpu').manual_seed(posterior_mc_seed)

    def antithetic(mean, scale):
        epsilon = torch.randn((posterior_samples // 2,) + tuple(mean.shape),
                              generator=posterior_generator, device='cpu', dtype=mean.dtype).to(mean.device)
        offset = scale.unsqueeze(0) * epsilon
        return torch.cat((mean.unsqueeze(0) + offset, mean.unsqueeze(0) - offset), dim=0)

    helper = Path(__file__).with_name('calibrate_motionreward.py')
    spec = importlib.util.spec_from_file_location('bridge_official_loader', helper)
    calibration = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(calibration)
    options = SimpleNamespace(
        official_repo=Path(cfg['official_repo']),
        stage1=Path(cfg['stage1']),
        t5_path=Path(cfg['t5_path']),
        critic_lora=critic_lora,
        critic_head=critic_head,
        model_size=str(cfg.get('model_size', 'tiny')),
        device=device_name,
        text_device=text_device_name,
        record_provenance=False,
    )
    with contextlib.redirect_stdout(sys.stderr):
        model, process_text, lora, _ = calibration.load_official(options, torch)
        if ai_lora:
            model.inject_ai_detection_lora(backbone_ckpt=str(options.stage1))
            state = calibration.checkpoint_state(torch, ai_lora, 'lora_state_dict')
            if 'state_dict' in state:
                state = state['state_dict']
            calibration.strict_lora(
                SimpleNamespace(critic_lora_modules=model.ai_detection_lora_modules),
                state, torch, lora.load_lora_state_dict,
            )
            head = calibration.checkpoint_state(torch, ai_head, 'head_state_dict')
            if 'state_dict' in head:
                head = head['state_dict']
            model.ai_detection_head.load_state_dict(head, strict=True)
            lora.enable_lora(model.ai_detection_lora_modules)
            clip = model._modules.pop('clip')
            try:
                model.to(device)
            finally:
                model.add_module('clip', clip)
            clip.to(text_device_name)
            model.eval()
            for parameter in model.parameters():
                parameter.requires_grad_(False)

    payload = torch.load(cfg['panel'], map_location='cpu', weights_only=False)
    source_mean = payload['statistics']['mean'].float().to(device)
    source_std = payload['statistics']['std'].float().to(device)
    target_mean = torch.from_numpy(np.load(cfg['mean'], allow_pickle=False)).float().to(device)
    target_std = torch.from_numpy(np.load(cfg['std'], allow_pickle=False)).float().to(device)

    _ANT_PATTERNS = (
        (re.compile(r'\bleft\b'), re.compile(r'\bright\b')),
        (re.compile(r'\bclockwise\b'), re.compile(r'\bcounter[- ]?clockwise\b')),
        (re.compile(r'\bforwards?\b'), re.compile(r'\bbackwards?\b')),
        (re.compile(r'\b(?:up|upstairs|upwards?)\b'), re.compile(r'\b(?:down|downstairs|downwards?)\b')),
        (re.compile(r'\b(?:sit|sits|sitting|seated)\b'), re.compile(r'\b(?:stand|stands|standing)\b')),
        (re.compile(r'\b(?:once|one time)\b'), re.compile(r'\b(?:twice|three times|several times|multiple times|repeatedly|back and forth)\b')),
    )
    _SWAP_IDX = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10]

    def _antonym_flags(caps):
        arr = np.zeros((len(caps), 12), dtype=np.float32)
        for i, c in enumerate(caps):
            lc = c.lower()
            for p_idx, (pa, pb) in enumerate(_ANT_PATTERNS):
                ha = bool(pa.search(lc))
                hb = bool(pb.search(lc))
                if ha and not hb:
                    arr[i, 2 * p_idx] = 1.0
                elif hb and not ha:
                    arr[i, 2 * p_idx + 1] = 1.0
        return torch.from_numpy(arr).to(device)

    text_cache = {}
    bank_text_norm = None
    bank_ant_flags = None
    cache_path = cfg.get('text_cache_path')
    if cache_path:
        cache_file = Path(cache_path)
        if not cache_file.is_file():
            raise FileNotFoundError(f'Configured text_cache_path not found: {cache_file}')
        cached = torch.load(cache_file, map_location='cpu', weights_only=False)
        cached_captions = cached['captions']
        cached_means = cached['means'].float()
        cached_scales = cached['scales'].float()
        for idx, cap in enumerate(cached_captions):
            text_cache[cap] = (cached_means[idx], cached_scales[idx])
        if retrieval_objective == 'bank_infonce':
            bank_text_norm = F.normalize(cached_means, dim=-1, eps=1e-8).to(device)
            if antonym_unmask:
                bank_ant_flags = _antonym_flags(cached_captions)
    if retrieval_objective == 'bank_infonce' and bank_text_norm is None:
        raise ValueError('bank_infonce requires a preloaded text_cache_path')

    if paraphrase_alpha > 0.0:
        if not paraphrase_cache_path or not Path(paraphrase_cache_path).is_file():
            raise FileNotFoundError(f'paraphrase_alpha > 0 requires valid paraphrase_cache_path: {paraphrase_cache_path}')
        pcached = torch.load(paraphrase_cache_path, map_location='cpu', weights_only=False)
        p_caps = pcached['captions']
        p_means = pcached['means'].float()
        p_scales = pcached['scales'].float()
        a = paraphrase_alpha
        for idx, cap in enumerate(p_caps):
            if cap in text_cache:
                om, os_ = text_cache[cap]
                text_cache[cap] = ((1.0 - a) * om + a * p_means[idx], (1.0 - a) * os_ + a * p_scales[idx])

    def text_entry(text):
        key = text
        if key not in text_cache:
            stripped = text.strip()
            if stripped in text_cache:
                text_cache[key] = text_cache[stripped]
                return text_cache[key]
            if critic_lora:
                lora.disable_lora(model.critic_lora_modules)
            with torch.no_grad():
                lengths, tokens, _ = process_text([text], model.clip, device=text_device_name)
                _, distribution = model.encode_text(tokens.to(device), lengths, timestep=None)
                text_cache[key] = (
                    distribution.mean.squeeze(0).squeeze(0).detach().cpu().float(),
                    distribution.scale.squeeze(0).squeeze(0).detach().cpu().float(),
                )
        return text_cache[key]

    def convert(x):
        return (x * source_std + source_mean - target_mean) / target_std

    print(json.dumps({
        'status': 'ready',
        'reward': 'MotionReward retrieval + M2M (+ optional critic/AI)',
        'device': device_name,
        'text_device': text_device_name,
        'preloaded_text_cache': len(text_cache),
    }), flush=True)

    for line in sys.stdin:
        request = json.loads(line)
        if request['command'] == 'close':
            break
        try:
            if request['command'] == 'warm':
                for text in dict.fromkeys(request['texts']):
                    text_entry(text)
                print(json.dumps({'status': 'ok', 'cache_entries': len(text_cache)}), flush=True)
                continue
            if request.get('raw_dir'):
                in_dir = Path(request['raw_dir'])
                x = torch.from_numpy(np.load(in_dir / 'features.npy', allow_pickle=False)).float().to(device)
                reference = torch.from_numpy(np.load(in_dir / 'reference.npy', allow_pickle=False)).float().to(device)
                lengths = np.load(in_dir / 'lengths.npy', allow_pickle=False).tolist()
            else:
                arrays = np.load(request['input'], allow_pickle=False)
                x = torch.from_numpy(arrays['features']).float().to(device)
                reference = torch.from_numpy(arrays['reference']).float().to(device)
                lengths = arrays['lengths'].tolist()
            reward_timestep = None
            if request.get('reward_timestep') is not None:
                values = request['reward_timestep']
                if not isinstance(values, list) or len(values) != x.shape[0] or any(type(value) is not int or value < 0 for value in values):
                    raise ValueError('reward_timestep must contain one nonnegative integer per generated motion')
                reward_timestep = torch.tensor(values, dtype=torch.long, device=device)

            if critic_lora:
                lora.disable_lora(model.critic_lora_modules)
            with torch.no_grad():
                _, gt_distribution = model.encode_motion(convert(reference), lengths, repr_type='263', timestep=None)
                target = gt_distribution.mean.squeeze(0).detach()
                entries = [text_entry(t) for t in request['texts']]
                text = torch.stack([e[0] for e in entries]).to(device)

            gradient = bool(request.get('gradient', False))
            x.requires_grad_(gradient)
            with torch.set_grad_enabled(gradient):
                converted_x = convert(x)
                _, distribution = model.encode_motion(converted_x, lengths, repr_type='263', timestep=reward_timestep)
                generated = distribution.mean.squeeze(0)
                retrieval = F.cosine_similarity(generated, text, dim=-1)
                m2m = F.cosine_similarity(generated, target, dim=-1)
                contrastive = None
                bank_m2t_score = None
                selected_text = retrieval
                selected_m2m = m2m
                mc_retrieval = None
                mc_m2m = None
                active_mc_samples = posterior_samples if gradient else 0
                if active_mc_samples:
                    generated_draws = antithetic(generated, distribution.scale.squeeze(0))
                    text_scale = torch.stack([e[1] for e in entries]).to(device)
                    text_draws = antithetic(text.detach(), text_scale.detach())
                    target_draws = antithetic(target.detach(), gt_distribution.scale.squeeze(0).detach())
                    mc_retrieval = F.cosine_similarity(generated_draws, text_draws, dim=-1).mean(dim=0)
                    mc_m2m = F.cosine_similarity(generated_draws, target_draws, dim=-1).mean(dim=0)
                    selected_text = mc_retrieval
                    selected_m2m = mc_m2m
                q_flags = None
                q_opp = None
                if antonym_unmask:
                    q_flags = _antonym_flags(request['texts'])
                    q_opp = q_flags[:, _SWAP_IDX]

                if gradient and retrieval_objective == 'infonce':
                    g_norm = F.normalize(generated, dim=-1, eps=1e-8)
                    t_norm = F.normalize(text, dim=-1, eps=1e-8)
                    cosine = g_norm @ t_norm.T
                    logits = cosine / temperature
                    captions = [caption.strip().lower() for caption in request['texts']]
                    positives = torch.tensor([[left == right for right in captions] for left in captions],
                                             dtype=torch.bool, device=logits.device)
                    contrastive = temperature * (
                        torch.logsumexp(logits.masked_fill(~positives, -torch.inf), dim=-1)
                        - torch.logsumexp(logits, dim=-1)
                    )
                    selected_text = contrastive
                elif gradient and retrieval_objective == 'batch32_infonce':
                    g_norm = F.normalize(generated, dim=-1, eps=1e-8)
                    t_norm = F.normalize(text, dim=-1, eps=1e-8)
                    B_mb = g_norm.shape[0]
                    chunks = []
                    for c_start in range(0, B_mb, 32):
                        c_end = min(c_start + 32, B_mb)
                        gc = g_norm[c_start:c_end]
                        tc = t_norm[c_start:c_end]
                        sim_c = (gc @ tc.T) / temperature
                        with torch.no_grad():
                            fn_c = (tc @ tc.T) >= bank_fn_threshold
                            fn_c.fill_diagonal_(False)
                        pos_c = sim_c.diagonal()
                        m2t_c = temperature * (pos_c - torch.logsumexp(sim_c.masked_fill(fn_c, -torch.inf), dim=-1))
                        if symmetric_infonce:
                            t2m_c = temperature * (pos_c - torch.logsumexp(sim_c.T.masked_fill(fn_c, -torch.inf), dim=-1))
                            chunks.append(0.5 * m2t_c + 0.5 * t2m_c)
                        else:
                            chunks.append(m2t_c)
                    contrastive = torch.cat(chunks, dim=0)
                    selected_text = contrastive
                elif gradient and retrieval_objective == 'sym_infonce':
                    g_norm = F.normalize(generated, dim=-1, eps=1e-8)
                    t_norm = F.normalize(text, dim=-1, eps=1e-8)
                    sim_m2t = (g_norm @ t_norm.T) / temperature
                    with torch.no_grad():
                        fn_mask = (t_norm @ t_norm.T) >= bank_fn_threshold
                        fn_mask.fill_diagonal_(False)
                    pos_diag = sim_m2t.diagonal()
                    m2t_batch = temperature * (
                        pos_diag - torch.logsumexp(sim_m2t.masked_fill(fn_mask, -torch.inf), dim=-1)
                    )
                    if symmetric_infonce:
                        sim_t2m = sim_m2t.T
                        t2m_batch = temperature * (
                            pos_diag - torch.logsumexp(sim_t2m.masked_fill(fn_mask, -torch.inf), dim=-1)
                        )
                        contrastive = 0.5 * m2t_batch + 0.5 * t2m_batch
                    else:
                        contrastive = m2t_batch
                    selected_text = contrastive
                elif retrieval_objective == 'bank_infonce':
                    g_norm = F.normalize(generated, dim=-1, eps=1e-8)
                    t_norm = F.normalize(text, dim=-1, eps=1e-8)
                    pos_logit = (g_norm * t_norm).sum(dim=-1, keepdim=True) / temperature
                    with torch.no_grad():
                        fn_mask = (t_norm @ bank_text_norm.T) >= bank_fn_threshold
                        if antonym_unmask and bank_ant_flags is not None and q_opp is not None:
                            fn_mask = fn_mask & ((q_opp @ bank_ant_flags.T) <= 0.5)
                    bank_logits = (g_norm @ bank_text_norm.T) / temperature
                    bank_logits = bank_logits.masked_fill(fn_mask, -torch.inf)
                    all_logits = torch.cat([pos_logit, bank_logits], dim=-1)
                    m2t_bank = temperature * (pos_logit.squeeze(-1) - torch.logsumexp(all_logits, dim=-1))
                    bank_m2t_score = m2t_bank
                    if gradient:
                        if symmetric_infonce:
                            if legacy_t2m_exact_match:
                                batch_logits_t2m = ((g_norm @ t_norm.T) / temperature).T
                                captions = [caption.strip().lower() for caption in request['texts']]
                                positives = torch.tensor([[left == right for right in captions] for left in captions],
                                                         dtype=torch.bool, device=batch_logits_t2m.device)
                                t2m_batch = temperature * (
                                    torch.logsumexp(batch_logits_t2m.masked_fill(~positives, -torch.inf), dim=-1)
                                    - torch.logsumexp(batch_logits_t2m, dim=-1)
                                )
                            else:
                                sim_m2t_b = (g_norm @ t_norm.T) / temperature
                                with torch.no_grad():
                                    fn_b = (t_norm @ t_norm.T) >= bank_fn_threshold
                                    if antonym_unmask and q_opp is not None and q_flags is not None:
                                        fn_b = fn_b & ((q_opp @ q_flags.T) <= 0.5)
                                    fn_b.fill_diagonal_(False)
                                pos_b = sim_m2t_b.diagonal()
                                t2m_batch = temperature * (
                                    pos_b - torch.logsumexp(sim_m2t_b.T.masked_fill(fn_b, -torch.inf), dim=-1)
                                )
                            contrastive = 0.5 * m2t_bank + 0.5 * t2m_batch
                        else:
                            contrastive = m2t_bank
                        selected_text = contrastive

                sample_w = None
                if gradient and (focal_gamma > 0.0 or long_cap_boost > 1.0):
                    sample_w = torch.ones_like(retrieval)
                    if focal_gamma > 0.0:
                        sample_w = sample_w * ((1.0 - retrieval.detach().clamp(-0.5, 0.94)) / 0.20).pow(focal_gamma).clamp(0.20, 3.5)
                    if long_cap_boost > 1.0:
                        long_mask = torch.tensor(
                            [len(t.split()) >= 18 for t in request['texts']],
                            device=device, dtype=retrieval.dtype,
                        )
                        sample_w = sample_w * (1.0 + (long_cap_boost - 1.0) * long_mask)
                    sample_w = sample_w / sample_w.mean().clamp(min=1e-6)

                if gradient and ret_softcap > 0.0:
                    ret_w_vec = torch.where(
                        retrieval.detach() >= ret_softcap,
                        torch.full_like(retrieval, 0.25),
                        torch.ones_like(retrieval),
                    )
                    if sample_w is not None:
                        ret_w_vec = ret_w_vec * sample_w
                        rewards = retrieval_weight * (ret_w_vec * selected_text) + m2m_weight * (sample_w * selected_m2m)
                    else:
                        rewards = retrieval_weight * (ret_w_vec * selected_text) + m2m_weight * selected_m2m
                elif sample_w is not None:
                    rewards = retrieval_weight * (sample_w * selected_text) + m2m_weight * (sample_w * selected_m2m)
                else:
                    rewards = retrieval_weight * selected_text + m2m_weight * selected_m2m
                if gradient and m2t_cosine_weight != 0.0:
                    rewards = rewards + m2t_cosine_weight * retrieval
                if gradient and m2m_contrastive_weight != 0.0:
                    g_norm_m = F.normalize(generated, dim=-1, eps=1e-8)
                    tgt_norm = F.normalize(target, dim=-1, eps=1e-8)
                    with torch.no_grad():
                        m2m_fn = (tgt_norm @ tgt_norm.T) >= bank_fn_threshold
                        if antonym_unmask and q_opp is not None and q_flags is not None:
                            m2m_fn = m2m_fn & ((q_opp @ q_flags.T) <= 0.5)
                        m2m_fn.fill_diagonal_(False)
                    m2m_logits = (g_norm_m @ tgt_norm.T) / temperature
                    m2m_pos = m2m_logits.diagonal()
                    m2m_nce = temperature * (
                        m2m_pos - torch.logsumexp(m2m_logits.masked_fill(m2m_fn, -torch.inf), dim=-1)
                    )
                    if sample_w is not None:
                        rewards = rewards + m2m_contrastive_weight * (sample_w * m2m_nce)
                    else:
                        rewards = rewards + m2m_contrastive_weight * m2m_nce
                if gradient and m2m_l2_weight != 0.0:
                    m2m_l2 = (generated.float() - target.float()).pow(2).mean(dim=-1)
                    rewards = rewards - m2m_l2_weight * m2m_l2
                if gradient and m2t_l2_weight != 0.0:
                    m2t_l2 = (generated.float() - text.float().detach()).pow(2).mean(dim=-1)
                    rewards = rewards - m2t_l2_weight * m2t_l2
                if gradient and (m2t_kl_weight != 0.0 or m2m_kl_weight != 0.0):
                    g_mu = generated.float()
                    g_sd = distribution.scale.squeeze(0).float().clamp(min=1e-4)
                    def _sym_gauss_kl(mu1, sd1, mu2, sd2):
                        kl12 = (torch.log(sd2 / sd1) + (sd1.pow(2) + (mu1 - mu2).pow(2)) / (2.0 * sd2.pow(2)) - 0.5).mean(dim=-1)
                        kl21 = (torch.log(sd1 / sd2) + (sd2.pow(2) + (mu2 - mu1).pow(2)) / (2.0 * sd1.pow(2)) - 0.5).mean(dim=-1)
                        return 0.5 * (kl12 + kl21)
                    if m2t_kl_weight != 0.0:
                        t_sd = torch.stack([e[1] for e in entries]).to(device).float().clamp(min=1e-4)
                        rewards = rewards - m2t_kl_weight * _sym_gauss_kl(g_mu, g_sd, text.float().detach(), t_sd.detach())
                    if m2m_kl_weight != 0.0:
                        gt_sd = gt_distribution.scale.squeeze(0).to(device).float().clamp(min=1e-4)
                        rewards = rewards - m2m_kl_weight * _sym_gauss_kl(g_mu, g_sd, target.float().detach(), gt_sd.detach())
                mr_mu_mse = None
                mr_cov_mse = None
                if gradient and (mr_mu_weight != 0.0 or mr_cov_weight != 0.0):
                    g_f = generated.float()
                    t_f = target.float()
                    mu_g, mu_t = g_f.mean(0), t_f.mean(0)
                    if mr_mu_weight != 0.0:
                        mr_mu_mse = F.mse_loss(mu_g, mu_t)
                        rewards = rewards - mr_mu_weight * mr_mu_mse
                    if mr_cov_weight != 0.0:
                        gc, tc = g_f - mu_g, t_f - mu_t
                        denom = max(1, g_f.shape[0] - 1)
                        mr_cov_mse = F.mse_loss((gc.T @ gc) / denom, (tc.T @ tc) / denom)
                        rewards = rewards - mr_cov_weight * mr_cov_mse
                critic_raw = None
                critic_weighted = None
                if critic_lora and critic_weight != 0.0:
                    lora.enable_lora(model.critic_lora_modules)
                    try:
                        _, critic_distribution = model.encode_motion(
                            converted_x, lengths, repr_type='263', timestep=reward_timestep
                        )
                        critic_raw = model.critic_head(critic_distribution.mean.squeeze(0)).squeeze(-1)
                        critic_weighted = critic_weight * critic_raw
                        rewards = rewards + critic_weighted
                    finally:
                        lora.disable_lora(model.critic_lora_modules)
                authentic = None
                if ai_lora and authenticity_weight != 0.0:
                    _, ai_distribution = model.encode_motion_ai_detection(
                        converted_x, lengths, repr_type='263', timestep=reward_timestep
                    )
                    logits = model.ai_detection_head(ai_distribution.mean.squeeze(0))
                    # Class 0 = real human motion, Class 1 = AI generated motion
                    if authenticity_mode == 'prob':
                        authentic = F.softmax(logits, dim=-1)[:, 0]
                    else:
                        authentic = F.log_softmax(logits, dim=-1)[:, 0]
                    rewards = rewards + authenticity_weight * authentic
                if gradient:
                    rewards.sum().backward()

            output = {
                'reward': rewards.detach().cpu().numpy(),
                'retrieval': retrieval.detach().cpu().numpy(),
                'm2m': m2m.detach().cpu().numpy(),
                'mc_samples': np.full(retrieval.shape, active_mc_samples, dtype=np.int64),
            }
            if request.get('return_embeddings', False):
                output['gen_emb'] = generated.detach().cpu().numpy()
                output['gt_emb'] = target.detach().cpu().numpy()
            if mc_retrieval is not None:
                output['mc_retrieval'] = mc_retrieval.detach().cpu().numpy()
                output['mc_m2m'] = mc_m2m.detach().cpu().numpy()
            if gradient:
                output['gradient'] = x.grad.detach().cpu().numpy()
                output['gradient_retrieval_objective_code'] = np.full(retrieval.shape, int(contrastive is not None), dtype=np.int64)
            if contrastive is not None:
                output['contrastive_score'] = contrastive.detach().cpu().numpy()
            if bank_m2t_score is not None:
                output['bank_m2t'] = bank_m2t_score.detach().cpu().numpy()
            if critic_raw is not None:
                output['critic_raw'] = critic_raw.detach().cpu().numpy()
                output['critic_weighted'] = critic_weighted.detach().cpu().numpy()
            if authentic is not None:
                output['authenticity_score'] = authentic.detach().cpu().numpy()
                output['authenticity_logprob'] = authentic.detach().cpu().numpy()
            if authentic is not None and not gradient:
                with torch.no_grad():
                    _, gt_ai = model.encode_motion_ai_detection(convert(reference), lengths, repr_type='263', timestep=None)
                    gt_logits = model.ai_detection_head(gt_ai.mean.squeeze(0))
                    gt_auth = F.softmax(gt_logits, dim=-1)[:, 0] if authenticity_mode == 'prob' else F.log_softmax(gt_logits, dim=-1)[:, 0]
                    output['gt_authenticity_logprob'] = gt_auth.detach().cpu().numpy()

            del x, reference, converted_x, distribution, generated, rewards
            if device_name == 'cuda':
                torch.cuda.empty_cache()

            if request.get('raw_dir'):
                out_dir = Path(request['raw_dir'])
                keys = list(output.keys())
                for k, arr in output.items():
                    np.save(out_dir / f'out_{k}.npy', arr, allow_pickle=False)
                print(json.dumps({'status': 'ok', 'keys': keys}), flush=True)
            else:
                np.savez(request['output'], **output)
                print(json.dumps({'status': 'ok'}), flush=True)
        except Exception as error:
            if device_name == 'cuda':
                torch.cuda.empty_cache()
            print(json.dumps({'status': 'error', 'error': type(error).__name__ + ': ' + str(error)}), flush=True)


class MotionRewardClient:
    def __init__(self, python, config, worker_script=None):
        self.python = python
        self.config = config
        self.worker_script = worker_script or __file__
        self.process = None
        self.temp = None
        atexit.register(self.close)

    def start(self):
        if self.process is not None:
            return
        worker_cfg = json.loads(Path(self.config).read_text())
        use_cuda = (worker_cfg.get('device', 'cpu') == 'cuda' or worker_cfg.get('text_device', 'cpu') == 'cuda')
        env = os.environ.copy()
        env.pop('PYTHONPATH', None)
        env.update(
            PYTHONNOUSERSITE='1', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
        )
        if not use_cuda:
            env['CUDA_VISIBLE_DEVICES'] = ''
        shm_root = '/dev/shm' if Path('/dev/shm').is_dir() else None
        self.temp = tempfile.TemporaryDirectory(prefix='mld_mr_', dir=shm_root)
        self.process = subprocess.Popen(
            [self.python, '-u', self.worker_script, '--worker', self.config],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, env=env,
        )
        response = self.read()
        if response.get('status') != 'ready':
            raise RuntimeError(str(response))

    def read(self):
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('MotionReward worker exited')
        return json.loads(line)

    def request(self, request):
        self.start()
        self.process.stdin.write(json.dumps(request) + '\n')
        self.process.stdin.flush()
        response = self.read()
        if response.get('status') != 'ok':
            raise RuntimeError(str(response))
        return response

    def warm(self, texts):
        return self.request({'command': 'warm', 'texts': list(dict.fromkeys(texts))})

    def score(self, batch, sample, gradient=False, return_embeddings=False):
        import numpy as np
        import torch
        self.start()
        raw_dir = Path(self.temp.name)
        prediction = sample['features']
        reference = batch['motion'][:, :prediction.shape[1]]
        lengths = sample['lengths'].detach().cpu().numpy()
        np.save(raw_dir / 'features.npy', prediction.detach().cpu().numpy(), allow_pickle=False)
        np.save(raw_dir / 'reference.npy', reference.detach().cpu().numpy(), allow_pickle=False)
        np.save(raw_dir / 'lengths.npy', lengths, allow_pickle=False)
        request = {
            'command': 'score',
            'raw_dir': str(raw_dir),
            'texts': list(sample.get('texts', batch['text'])),
            'gradient': gradient,
            'return_embeddings': bool(return_embeddings),
        }
        if gradient and sample.get('reward_timestep') is not None:
            timesteps = sample['reward_timestep']
            if not torch.is_tensor(timesteps):
                timesteps = torch.as_tensor(timesteps)
            if timesteps.ndim != 1 or timesteps.shape[0] != prediction.shape[0] or timesteps.dtype != torch.long or bool((timesteps < 0).any()):
                raise ValueError('reward_timestep must be a nonnegative long tensor with shape [batch]')
            request['reward_timestep'] = timesteps.detach().cpu().tolist()
        response = self.request(request)
        return {
            key: torch.from_numpy(np.load(raw_dir / f'out_{key}.npy', allow_pickle=False).copy()).to(prediction.device)
            for key in response['keys']
        }

    def close(self):
        process, self.process = self.process, None
        if process is not None and process.poll() is None:
            try:
                process.stdin.write('{"command":"close"}\n')
                process.stdin.flush()
                process.wait(timeout=10)
            except Exception:
                process.terminate()
        if self.temp is not None:
            self.temp.cleanup()
            self.temp = None


def motionreward_reward(python, config, worker_script=None):
    client = MotionRewardClient(python, config, worker_script)

    def reward(model, batch, sample):
        values = client.score(batch, sample)
        return values['reward'], {
            'motionreward_' + key: value for key, value in values.items() if key not in ('reward', 'gradient')
        }

    reward.warm_texts = client.warm
    reward.close = client.close
    reward.score_with_gradient = lambda batch, sample: client.score(batch, sample, gradient=True)
    return reward


if __name__ == '__main__':
    if len(sys.argv) != 3 or sys.argv[1] != '--worker':
        raise SystemExit('Use --worker CONFIG or import reward factory')
    worker(sys.argv[2])
