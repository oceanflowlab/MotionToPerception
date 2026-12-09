#!/usr/bin/env python3
"""Evaluate an MLD/DDPO checkpoint with auditable sample counts and provenance."""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytorch_lightning as pl
import torch
from omegaconf import OmegaConf
from torch.utils.data import DataLoader, Subset

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from mld.config import parse_args
from mld.data.get_data import get_datasets
from mld.models.get_model import get_model
from mld.utils.logger import create_logger
from mld.utils.cuda import ensure_uuid_cuda_device_count
try:
    from .evaluation_utils import (expected_samples, file_fingerprint, metric_summary,
                                   parse_batch_limit, runtime_provenance, write_json)
except ImportError:
    from evaluation_utils import (expected_samples, file_fingerprint, metric_summary,
                                 parse_batch_limit, runtime_provenance, write_json)


def parse_eval_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cfg', default='./configs/config_mld_humanml3d.yaml')
    p.add_argument('--cfg_assets', default='./configs/assets.yaml')
    p.add_argument('--base_checkpoint', required=True)
    p.add_argument('--ddpo_checkpoint')
    p.add_argument('--split', choices=('val', 'test'), default='test',
                   help='val for hyperparameter/checkpoint selection; test for final evaluation')
    for name in ('batch_size', 'replication_times', 'num_samples', 'mm_num_samples',
                 'mm_num_repeats', 'mm_num_times', 'diversity_times'):
        p.add_argument('--' + name, type=int)
    p.add_argument('--device', type=int, nargs='+')
    p.add_argument('--seed', type=int, help='base evaluation seed; replication i uses seed+i')
    p.add_argument('--num_workers', type=int)
    p.add_argument('--output_dir')
    p.add_argument('--dry_run', action='store_true')
    p.add_argument('--limit_test_batches', type=parse_batch_limit,
                   help='integer batch count (1) or decimal fraction (1.0 = all batches)')
    p.add_argument('--no_tm2t_metrics', action='store_true')
    p.add_argument('--tm2t_r_size', type=int, help='nonstandard candidate-pool size; marked as smoke')
    p.add_argument('--show_timing', action='store_true')
    p.add_argument('--skip_multimodality', action='store_true')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--ddim_eta', type=float, help='val-only sampler-transfer diagnostic; primary test sampler is unchanged')
    p.add_argument('--diagnostic_tag', help='mark this val run diagnostic-only and ineligible for primary checkpoint selection')
    args = p.parse_args()
    for name in ('batch_size', 'replication_times', 'num_samples', 'mm_num_samples',
                 'mm_num_repeats', 'mm_num_times', 'diversity_times', 'tm2t_r_size'):
        value = getattr(args, name)
        if value is not None and value < 1:
            p.error(f'--{name} must be positive')
    if args.num_workers is not None and args.num_workers < 0:
        p.error('--num_workers must be nonnegative')
    if args.device is not None and len(args.device) != 1:
        p.error('audited evaluation currently requires a single device')
    if args.ddim_eta is not None and not 0 <= args.ddim_eta <= 1:
        p.error('--ddim_eta must be finite and in [0,1]')
    if (args.ddim_eta is not None or args.diagnostic_tag is not None) and args.split != 'val':
        p.error('sampler diagnostics require --split val; do not tune on test')
    return args


def configure_sampler_diagnostic(cfg, eta=None, tag=None):
    """Leave the primary sampler untouched unless a val diagnostic is explicit."""
    if eta is None and tag is None:
        return {}
    if cfg.TEST.SPLIT != 'val' or (eta is not None and not 0 <= eta <= 1):
        raise ValueError('Sampler-transfer diagnostics require val and eta in [0,1]')
    if eta is not None:
        cfg.model.scheduler.eta = float(eta)
    return {'purpose': str(tag or 'sampler_transfer'), 'ddim_eta': float(cfg.model.scheduler.eta),
            'primary_selection_eligible': False, 'split': 'val'}


def configure_evaluation_split(cfg, split):
    """Keep selected-split loading and the constructor's tiny sample set aligned.

    The model still runs through Trainer.test and TEST options; phase='val'
    would select different normalization statistics in get_datasets.
    """
    if split not in ('val', 'test'):
        raise ValueError('evaluation split must be val or test')
    cfg.TEST.SPLIT = split
    cfg.EVAL.SPLIT = split


def classify_evaluation_scope(split, reasons):
    if split == 'val':
        return 'limited_validation_smoke' if reasons else 'full_validation_split'
    if split == 'test':
        return 'limited_smoke' if reasons else 'full_test_split'
    raise ValueError('evaluation split must be val or test')


def selected_split_provenance(cfg, datamodule, split):
    root = Path(getattr(cfg.DATASET, datamodule.name.upper()).SPLIT_ROOT)
    split_file = root / (split + '.txt')
    source_ids = [line.strip() for line in split_file.read_text(encoding='utf-8').splitlines()]
    loaded_ids = getattr(datamodule.test_dataset, 'id_list', None)
    if loaded_ids is not None and list(loaded_ids) != source_ids:
        raise ValueError('Loaded evaluation dataset IDs do not match selected split file')
    return {'evaluation_split': split,
            'dataset_role': 'validation' if split == 'val' else 'test',
            'selection_usage': 'hyperparameter_or_checkpoint_selection' if split == 'val' else 'final_evaluation',
            'split_file': file_fingerprint(split_file), 'source_split_rows': len(source_ids),
            'loaded_source_ids_match_split': True if loaded_ids is not None else None,
            'execution_backend': 'Lightning Trainer.test on explicitly selected split'}


def load_cfg(args):
    argv = ['evaluate_ddpo_text.py', '--cfg', args.cfg, '--cfg_assets', args.cfg_assets]
    if args.device is not None:
        argv += ['--device', *map(str, args.device)]
    previous = sys.argv
    try:
        sys.argv = argv
        cfg = parse_args(phase='test')
    finally:
        sys.argv = previous
    if args.device is not None:
        cfg.DEVICE = args.device
    configure_evaluation_split(cfg, args.split)
    for arg, field in [('batch_size', 'BATCH_SIZE'), ('replication_times', 'REPLICATION_TIMES'),
                       ('mm_num_samples', 'MM_NUM_SAMPLES'), ('mm_num_repeats', 'MM_NUM_REPEATS'),
                       ('mm_num_times', 'MM_NUM_TIMES'), ('diversity_times', 'DIVERSITY_TIMES'),
                       ('num_workers', 'NUM_WORKERS')]:
        if getattr(args, arg) is not None:
            cfg.TEST[field] = getattr(args, arg)
    if args.seed is not None:
        cfg.SEED_VALUE = args.seed
    if args.output_dir is not None:
        cfg.TEST.FOLDER = args.output_dir
    if args.no_tm2t_metrics:
        cfg.METRIC.TYPE = [x for x in cfg.METRIC.TYPE if x != 'TM2TMetrics']
    cfg.TEST.COUNT_TIME = bool(args.show_timing)
    cfg.TEST.CHECKPOINTS = args.base_checkpoint
    cfg.TEST.SAVE_PREDICTIONS = False
    if getattr(args, 'ddim_eta', None) is not None or getattr(args, 'diagnostic_tag', None) is not None:
        configure_sampler_diagnostic(cfg, args.ddim_eta, args.diagnostic_tag)
    return cfg


def load_base_and_ddpo(model, base_checkpoint, ddpo_checkpoint, logger):
    logger.info(f'Loading base checkpoint: {base_checkpoint}')
    checkpoint = torch.load(base_checkpoint, map_location='cpu')
    model.load_state_dict(checkpoint.get('state_dict', checkpoint), strict=True)
    if ddpo_checkpoint:
        logger.info(f'Loading DDPO denoiser: {ddpo_checkpoint}')
        checkpoint = torch.load(ddpo_checkpoint, map_location='cpu')
        model.denoiser.load_state_dict(checkpoint.get('denoiser', checkpoint), strict=True)


class SampleAudit(pl.Callback):
    def on_test_start(self, trainer, model):
        self.count, self.frames, self.batches = 0, 0, 0
        self.digest = hashlib.sha256()

    def on_test_batch_end(self, trainer, model, outputs, batch, batch_idx, dataloader_idx=0):
        lengths = [int(v) for v in batch['length']]
        self.count += len(lengths)
        self.frames += sum(lengths)
        self.batches += 1
        self.digest.update(json.dumps({'text': list(batch['text']), 'length': lengths}, sort_keys=True).encode())

    def snapshot(self):
        return {'input_sequences': self.count, 'input_frames': self.frames,
                'batches': self.batches, 'text_length_sha256': self.digest.hexdigest()}


def install_audited_loader(datamodule, cfg, selected_indices, seed_state):
    def loader():
        target = datamodule.test_dataset
        if not datamodule.is_mm:
            target = Subset(target, selected_indices)
        options = datamodule.dataloader_options.copy()
        options.update(batch_size=1 if datamodule.is_mm else int(cfg.TEST.BATCH_SIZE),
                       num_workers=int(cfg.TEST.NUM_WORKERS), shuffle=False, drop_last=False,
                       persistent_workers=False,
                       generator=torch.Generator().manual_seed(seed_state['seed']))
        return DataLoader(target, **options)
    datamodule.test_dataloader = loader


def main():
    cuda_compat = ensure_uuid_cuda_device_count()
    if cuda_compat["applied"]:
        print({"cuda_count_compatibility": cuda_compat}, flush=True)
    args = parse_eval_args()
    cfg = load_cfg(args)
    if cfg.model.condition not in ('text', 'text_uncond'):
        raise ValueError('evaluation requires text/text_uncond conditioning')
    if len(cfg.DEVICE) != 1:
        raise ValueError('audited evaluation requires a single device')
    cfg.FOLDER = cfg.TEST.FOLDER
    logger = create_logger(cfg, phase='test')
    output_dir = Path(cfg.FOLDER) / str(cfg.model.model_type) / str(cfg.NAME) / (('validation_samples_' if args.split == 'val' else 'samples_') + cfg.TIME)
    output_dir.mkdir(parents=True, exist_ok=True)
    pl.seed_everything(int(cfg.SEED_VALUE), workers=True)
    datasets = get_datasets(cfg, logger=logger, phase='test')[0]
    available = len(datasets.test_dataset)
    split_provenance = selected_split_provenance(cfg, datasets, args.split)
    requested = available if args.num_samples is None else args.num_samples
    if requested > available:
        raise ValueError(f'--num_samples={requested} exceeds loaded {args.split} set ({available})')
    if requested < 1:
        raise ValueError(f'{args.split} dataset is empty')
    # Subset uniformly, rather than selecting the shortest motions from the length-sorted dataset.
    indices = list(range(available)) if requested == available else sorted(np.random.default_rng(int(cfg.SEED_VALUE)).choice(available, requested, replace=False).tolist())
    expected = expected_samples(requested, int(cfg.TEST.BATCH_SIZE), args.limit_test_batches)
    if expected == 0:
        raise ValueError('batch limit selects no batches')
    seed_state = {'seed': int(cfg.SEED_VALUE)}
    install_audited_loader(datasets, cfg, indices, seed_state)
    model = get_model(cfg, datasets)
    load_base_and_ddpo(model, args.base_checkpoint, args.ddpo_checkpoint, logger)
    if not args.show_timing:
        original = model.test_step
        def quiet_step(batch, batch_idx):
            previous = model.times
            model.times = []
            try:
                return original(batch, batch_idx)
            finally:
                model.times = previous
        model.test_step = quiet_step
    r_size = None
    if 'TM2TMetrics' in cfg.METRIC.TYPE:
        metric = model.TM2TMetrics
        if expected <= metric.top_k:
            raise ValueError(f'TM2T requires >{metric.top_k} samples; use --no_tm2t_metrics for tiny smoke')
        r_size = args.tm2t_r_size if args.tm2t_r_size is not None else int(metric.R_size)
        if r_size < metric.top_k:
            raise ValueError('TM2T candidate pool must be at least top_k')
        if expected <= r_size:
            r_size = max(int(metric.top_k), expected - 1)
        metric.R_size = r_size
        metric.diversity_times = min(int(cfg.TEST.DIVERSITY_TIMES), expected - 1)
    reasons = []
    if expected < available:
        reasons.append(args.split + '_subset_or_batch_limit')
    if r_size is not None and r_size != 32:
        reasons.append('nonstandard_retrieval_candidate_pool')
    if args.no_tm2t_metrics:
        reasons.append('motion_metrics_disabled')
    if bool(cfg.DEBUG):
        reasons.append('debug_dataset')
    scope = classify_evaluation_scope(args.split, reasons)
    metadata = {**runtime_provenance(PROJECT_ROOT), **split_provenance, 'status': 'prepared', 'scope': scope,
                'scope_reasons': reasons, 'paper_reproduction_claim': False,
                'checkpoints': {'base': file_fingerprint(args.base_checkpoint), 'ddpo': file_fingerprint(args.ddpo_checkpoint)},
                'config': OmegaConf.to_container(cfg, resolve=False),
                'evaluator': 'repository pretrained HumanML3D TM2T embeddings',
                'loaded_sequences': available, 'selected_sequences': requested,
                'expected_sequences_per_replication': expected, 'subset_indices': indices,
                'dataset_ids': [datasets.test_dataset.name_list[getattr(datasets.test_dataset, 'pointer', 0)+i] for i in indices],
                'retrieval_candidate_pool': r_size,
                'retrieval_sequences_used': None if r_size is None else (expected // r_size) * r_size,
                'retrieval_remainder_dropped': None if r_size is None else expected % r_size,
                'replication_seed_rule': 'SEED_VALUE + replication_index; multimodality seed = replication_seed + 1000000',
                'deterministic_requested': args.deterministic, 'replications': []}
    sampler_diagnostic = configure_sampler_diagnostic(cfg, args.ddim_eta, args.diagnostic_tag)
    if sampler_diagnostic:
        metadata['sampler_diagnostic'] = sampler_diagnostic
        metadata['selection_usage'] = 'diagnostic_only'
    write_json(output_dir / 'evaluation_manifest.json', metadata)
    if args.dry_run:
        logger.info(f'Dry run finished. Scope: {scope}. Manifest: {output_dir}')
        return
    audit = SampleAudit()
    accelerator = cfg.ACCELERATOR if torch.cuda.is_available() else 'cpu'
    devices = list(cfg.DEVICE) if accelerator == 'gpu' else 1
    trainer = pl.Trainer(accelerator=accelerator, devices=devices, logger=False,
                         enable_progress_bar=False, callbacks=[audit], benchmark=False,
                         deterministic=args.deterministic,
                         limit_test_batches=args.limit_test_batches if args.limit_test_batches is not None else 1.0)
    all_metrics = {}
    metadata['status'] = 'running'
    write_json(output_dir / 'evaluation_manifest.json', metadata)
    try:
        for i in range(int(cfg.TEST.REPLICATION_TIMES)):
            seed = int(cfg.SEED_VALUE) + i
            seed_state['seed'] = seed
            pl.seed_everything(seed, workers=True)
            cfg.TEST.REP_I = i
            metrics = trainer.test(model, datamodule=datasets)[0]
            record = {'index': i, 'seed': seed, 'motion': audit.snapshot()}
            if audit.count != expected:
                raise RuntimeError(f'Actual evaluated sequences {audit.count} != expected {expected}')
            if 'TM2TMetrics' in cfg.METRIC.TYPE and not args.skip_multimodality:
                if int(cfg.TEST.MM_NUM_SAMPLES) > available:
                    raise ValueError('MM_NUM_SAMPLES exceeds available dataset')
                seed_state['seed'] = seed + 1000000
                pl.seed_everything(seed_state['seed'], workers=True)
                datasets.mm_mode(True)
                try:
                    metrics.update(trainer.test(model, datamodule=datasets)[0])
                    record['multimodality'] = {**audit.snapshot(), 'seed': seed_state['seed'],
                                               'generated_per_input': int(cfg.TEST.MM_NUM_REPEATS)}
                finally:
                    datasets.mm_mode(False)
            for key, value in metrics.items():
                all_metrics.setdefault(key, []).append(float(value))
            metadata['replications'].append(record)
            write_json(output_dir / 'evaluation_manifest.json', metadata)
        metadata['status'] = 'complete'
        summaries = {key: metric_summary(values) for key, values in all_metrics.items()}
        prefix = 'ddpo_metrics' if args.ddpo_checkpoint else 'base_metrics'
        if args.split == 'val':
            prefix += '_val'
        metric_path = output_dir.parent / f'{prefix}_{cfg.TIME}.json'
        # Keep legacy flat values for existing analysis scripts, with explicit metadata alongside.
        final = {'schema_version': 2, 'scope': scope, 'split': args.split, 'metadata': metadata, 'metrics': summaries}
        for key, summary in summaries.items():
            final[key] = summary['values']
            final[key+'/mean'] = summary['mean']
            final[key+'/conf_interval'] = summary['conf_interval']
        write_json(metric_path, final)
        logger.info(f'{scope} evaluation complete: {metric_path}')
        print(json.dumps({k: v['mean'] for k, v in summaries.items()}, indent=2))
    except Exception as exc:
        metadata['status'] = 'failed'
        metadata['error'] = str(exc)
        raise
    finally:
        write_json(output_dir / 'evaluation_manifest.json', metadata)


if __name__ == '__main__':
    main()
