"""Independent, inference-only MotionReward calibration on fixed train clips.

Use the author's checkout (https://github.com/Xiaofeng-Tan/MotionRFT), its
stage1_retrieval_backbone_r128.pth, and a complete local Sentence-T5-Large.
This imports motionreward.models, never RFT_MLD, MLD, or a FID evaluator.
Exactly four contexts/four replicas are required by default. Mean/Std arguments
are explicit: no assumption that the generator's normalization equals
MotionReward's training normalization.

Example (all paths local; no download, training, or network operation):
 python calibrate_motionreward.py --official-repo /path/MotionRFT \
   --stage1 /weights/stage1_retrieval_backbone_r128.pth --t5-path /weights/sentence-t5-large \
   --source-mean /HumanML3D/Mean.npy --source-std /HumanML3D/Std.npy \
   --motionreward-mean /official-training-stats/Mean.npy \
   --motionreward-std /official-training-stats/Std.npy \
   --generated-manifest /calibration/anchor_generated_manifest.json \
   --critic-lora /weights/stage2_critic_lora_r128.pth \
   --critic-head /weights/stage2_critic_head_r128.pth --output /new/report.json

Omit BOTH critic arguments for stage1-only retrieval/M2M. No random head is
ever scored. MC variance below is posterior-sampling variance, not uncertainty
over training runs or an estimate of FID.
"""
import argparse
from contextlib import contextmanager
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import random
import sys


def fingerprint(path):
    path = Path(path).resolve()
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b''):
            digest.update(block)
    return {'path': str(path), 'bytes': path.stat().st_size, 'sha256': digest.hexdigest()}


def save_json(path, value):
    temporary = path.with_name(path.name + '.part')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def seed_for(base, domain, identity, trial):
    payload = json.dumps(['motionreward_calibration_v1', int(base), domain, identity, int(trial)],
                         ensure_ascii=False, separators=(',', ':')).encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], 'big') & ((1 << 63) - 1)


@contextmanager
def isolated_rng(torch, np, seed, device):
    """Restore Python/NumPy/Torch CPU and the one used CUDA RNG on exit."""
    python_state, numpy_state = random.getstate(), np.random.get_state()
    cuda_devices = [device.index or 0] if device.type == 'cuda' else []
    try:
        with torch.random.fork_rng(devices=cuda_devices):
            random.seed(seed)
            np.random.seed(seed % (2 ** 32))
            # manual_seed() also seeds ALL CUDA devices, defeating fork_rng's
            # single-device restoration. Seed CPU and the used device directly.
            torch.random.default_generator.manual_seed(seed)
            if cuda_devices:
                with torch.cuda.device(cuda_devices[0]):
                    torch.cuda.manual_seed(seed)
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)


def read_stats(np, mean_path, std_path):
    mean, std = (np.load(path, allow_pickle=False) for path in (mean_path, std_path))
    if mean.shape != (263,) or std.shape != (263,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
        raise ValueError('Mean/Std must be finite [263], with positive Std')
    return mean.astype(np.float64), std.astype(np.float64)


def convert_features(np, array, source_stats, reward_stats):
    array = np.asarray(array)
    if array.ndim != 2 or array.shape[1] != 263 or not np.isfinite(array).all():
        raise ValueError('Need finite full motion features [T,263], not joints')
    source_mean, source_std = source_stats
    reward_mean, reward_std = reward_stats
    raw = array.astype(np.float64) * source_std + source_mean
    converted = ((raw - reward_mean) / reward_std).astype(np.float32)
    if not np.isfinite(converted).all():
        raise ValueError('Normalization conversion produced nonfinite values')
    return converted


def same_fingerprint(actual, expected, label):
    if any(actual.get(key) != expected.get(key) for key in ('sha256', 'bytes')):
        raise ValueError(label + ' differs from the actual-generation record')


def prepare_inputs(options, np):
    manifest_path = options.generated_manifest.resolve()
    directory = manifest_path.parent
    report_path = (options.generation_report or directory / 'generation_report.json').resolve()
    manifest = json.loads(manifest_path.read_text())
    report = json.loads(report_path.read_text())
    if report.get('status') != 'complete_actual_generation_not_calibration':
        raise ValueError('Need a completed actual native generation report')
    same_fingerprint(fingerprint(manifest_path), report['anchor_manifest'], 'Generated manifest')
    if manifest['generation_provenance'] != report['generation_provenance']:
        raise ValueError('Manifest/report generation provenance differs')
    source_fps = {key: fingerprint(path) for key, path in
                  (('mean', options.source_mean), ('std', options.source_std))}
    normalization = manifest['generation_provenance']['normalization']
    if any(normalization.get(key + '_sha256') != source_fps[key]['sha256'] for key in ('mean', 'std')):
        raise ValueError('Source Mean/Std SHA does not match the actual generator')
    source_stats = read_stats(np, options.source_mean, options.source_std)
    reward_stats = read_stats(np, options.motionreward_mean, options.motionreward_std)
    train_record = manifest['generation_provenance']['train_split']
    train_path = (options.humanml_root / 'train.txt') if options.humanml_root else Path(train_record['path'])
    if train_path.name != 'train.txt':
        raise ValueError('Calibration requires the original train split')
    same_fingerprint(fingerprint(train_path), train_record, 'Training split')
    train_ids = train_path.read_text().split()
    if len(set(train_ids)) != len(train_ids):
        raise ValueError('Duplicate training split identifiers')
    contexts, rows = report['contexts'], manifest['samples']
    if len(contexts) != options.contexts or len(rows) != options.contexts * options.replicas:
        raise ValueError('Unexpected number of actual contexts or generated replicas')
    if len({c['context_id'] for c in contexts}) != len(contexts) or len({c['text'] for c in contexts}) != len(contexts):
        raise ValueError('Calibration requires distinct condition IDs and captions')
    grouped = {context['context_id']: [] for context in contexts}
    for row in rows:
        if row.get('context_id') not in grouped:
            raise ValueError('Generated sample has an unknown context ID')
        grouped[row['context_id']].append(row)
    prepared, evidence = [], []
    for index, context in enumerate(contexts):
        identity, text, length = (context[key] for key in ('context_id', 'text', 'length'))
        if context['source_id'] not in train_ids:
            raise ValueError('GT context is not in the original train split')
        if isinstance(length, bool) or not isinstance(length, int) or not 2 <= length <= 196:
            raise ValueError('Invalid actual condition length')
        entries = sorted(grouped[identity], key=lambda entry: entry['replica_index'])
        if [entry['replica_index'] for entry in entries] != list(range(options.replicas)):
            raise ValueError('Missing/duplicate actual replica index')
        if len(context['observed_replicas']) != options.replicas:
            raise ValueError('Generation report lacks per-replica evidence')
        raw_path = Path(context['features_source']['path'])
        if options.humanml_root:
            raw_path = options.humanml_root / 'new_joint_vecs' / (context['source_id'] + '.npy')
        same_fingerprint(fingerprint(raw_path), context['features_source'], 'GT source')
        raw = np.load(raw_path, allow_pickle=False)
        begin, end = context['start_frame'], context['end_frame']
        if raw.ndim != 2 or raw.shape[1] != 263 or not 0 <= begin < end <= len(raw) or end - begin != length:
            raise ValueError('GT full-feature span differs from condition')
        caption_path = Path(context['captions_source']['path'])
        if options.humanml_root:
            caption_path = options.humanml_root / 'texts' / (context['source_id'] + '.txt')
        same_fingerprint(fingerprint(caption_path), context['captions_source'], 'GT captions')
        spans = []
        for line in caption_path.read_text().splitlines():
            fields = line.split('#')
            if len(fields) < 4 or fields[0].strip() != text:
                continue
            try:
                start, finish = float(fields[2]), float(fields[3])
                if not math.isfinite(start) or not math.isfinite(finish):
                    continue
                spans.append((0, len(raw)) if start == finish == 0 else (int(start * 20), int(finish * 20)))
            except ValueError:
                continue
        if (begin, end) not in spans:
            raise ValueError('GT caption and its 20 FPS span differ from the recorded condition')
        gt = ((raw[begin:end].astype(np.float64) - reward_stats[0]) / reward_stats[1]).astype(np.float32)
        if not np.isfinite(gt).all():
            raise ValueError('Nonfinite GT features')
        sample_rows = [{'observation_id': identity + '/gt', 'kind': 'gt', 'features': gt}]
        files = []
        for row in entries:
            if (row.get('text'), row.get('length'), row.get('normalization')) != (text, length, 'mld_normalized'):
                raise ValueError('Generated sample changed its exact condition/normalization')
            if any(row.get(key + '_sha256') != source_fps[key]['sha256'] for key in ('mean', 'std')):
                raise ValueError('Generated sample Mean/Std SHA differs')
            path = (directory / row['features_path']).resolve()
            fp = fingerprint(path)
            observed = context['observed_replicas'][row['replica_index']]
            if observed['features_path'] != row['features_path']:
                raise ValueError('Manifest/report replica paths differ')
            same_fingerprint(fp, observed['features'], 'Generated full features')
            array = np.load(path, allow_pickle=False)
            if array.shape != (length, 263):
                raise ValueError('Generated full features differ from actual length')
            sample_rows.append({'observation_id': identity + '/generated_' + str(row['replica_index']),
                                'kind': 'generated', 'replica_index': row['replica_index'],
                                'features': convert_features(np, array, source_stats, reward_stats)})
            files.append(fp)
        if len({item['sha256'] for item in files}) != options.replicas:
            raise ValueError('Generated replicas are exact duplicates')
        prepared.append({'context_id': identity, 'text': text, 'length': length, 'samples': sample_rows})
        evidence.append({'context_id': identity, 'text': text, 'length': length,
                         'gt_source': fingerprint(raw_path), 'captions': fingerprint(caption_path),
                         'gt_span': [begin, end], 'generated': files})
    return prepared, {'manifest': fingerprint(manifest_path), 'generation_report': fingerprint(report_path),
                      'source_statistics': source_fps,
                      'motionreward_statistics': {'mean': fingerprint(options.motionreward_mean), 'std': fingerprint(options.motionreward_std)},
                      'normalization_training_provenance': 'unverified_explicit_statistics: caller must verify these are the official MotionReward training statistics, including any dataset-specific transform; matching the generator statistics alone is insufficient',
                      'train_split': fingerprint(train_path),
                      'normalization_conversion': '(generator_normalized * source_std + source_mean - reward_mean) / reward_std',
                      'contexts': evidence, 'generation_provenance': manifest['generation_provenance']}


def checkpoint_state(torch, path, wrapper):
    # These are the explicitly trusted, checksum-verified official author
    # checkpoints. Their wrappers include NumPy scalar/config metadata that
    # PyTorch's restricted weights-only unpickler cannot deserialize.
    try:
        value = torch.load(path, map_location='cpu', weights_only=False)
    except TypeError:
        value = torch.load(path, map_location='cpu')
    if not isinstance(value, dict):
        raise ValueError('Checkpoint must contain a state mapping')
    return value[wrapper] if wrapper in value else value


def strict_backbone(model, state, torch):
    """Cover EVERY parameter/buffer on the clean 263/text scoring paths."""
    prefixes = ('proj_263.', 'encoder.', 'query_pos_encoder.', 'dist_layer.',
                'text_embedding.', 'text_encoder.', 'query_text_pos_encoder.', 'dist_text_layer.')
    tokens = {'global_motion_token', 'global_text_token'}
    expected = model.state_dict()
    required = {key for key in expected if key.startswith(prefixes) or key in tokens}
    if not required or not tokens.issubset(required) or any(not any(key.startswith(prefix) for key in required) for prefix in prefixes):
        raise ValueError('Unsupported official backbone state layout')
    missing = sorted(required - state.keys())
    mismatch = sorted(key for key in required & state.keys()
                      if not torch.is_tensor(state[key]) or state[key].shape != expected[key].shape)
    if missing or mismatch:
        raise ValueError('Incomplete/incompatible scoring backbone: ' + repr({'missing': missing, 'shape_mismatch': mismatch}))
    loaded = {key: value for key, value in state.items() if key in expected}
    incompatible = model.load_state_dict(loaded, strict=False)
    if required.intersection(incompatible.missing_keys):
        raise ValueError('Scoring backbone was not completely loaded')
    return {'strict_scoring_path_coverage': True, 'required_keys': sorted(required),
            'loaded_keys': len(loaded), 'unused_checkpoint_keys': sorted(state.keys() - expected.keys()),
            'unused_model_keys_not_loaded': sorted(set(expected) - loaded.keys()),
            'T5_source': 'separate complete local pretrained SentenceTransformer directory'}


def flatten_tensors(torch, value, prefix=''):
    result = {}
    for key, item in value.items():
        if not isinstance(key, str):
            raise ValueError('State keys must be strings')
        name = prefix + key
        if torch.is_tensor(item):
            result[name] = item
        elif isinstance(item, dict):
            result.update(flatten_tensors(torch, item, name + '.'))
        else:
            raise ValueError('Unsupported non-tensor LoRA state: ' + name)
    return result


def strict_lora(model, state, torch, official_loader):
    """Validate all official LoRA tensors, load natively, then compare values."""
    modules = model.critic_lora_modules
    if not isinstance(modules, dict) or not modules:
        raise ValueError('Official critic injection did not return LoRA modules')
    expected = {}
    for name, module in modules.items():
        # Exactly the author's get_lora_state_dict schema. Attention modules
        # contain lora_q/k/v/o, whereas linear/projection modules use lora.*.
        selected = {name + '.' + key: tensor for key, tensor in module.named_parameters() if 'lora' in key}
        if not selected:
            raise ValueError('Official LoRA module contains no LoRA parameters')
        expected.update(selected)
    flat = flatten_tensors(torch, state)
    if set(flat) != set(expected) or any(flat[key].shape != expected[key].shape for key in expected):
        raise ValueError('LoRA checkpoint must cover the exact official module/tensor set: ' +
                         repr({'missing': sorted(expected.keys() - flat.keys()), 'extra': sorted(flat.keys() - expected.keys())}))
    official_loader(modules, flat)
    for name, module in modules.items():
        for key, tensor in module.named_parameters():
            if 'lora' in key and not torch.equal(tensor.cpu(), flat[name + '.' + key].cpu()):
                raise ValueError('Official loader did not load LoRA tensor ' + name + '.' + key)
    return {'strict': True, 'module_count': len(modules), 'tensor_keys': sorted(expected)}


def load_official(options, torch):
    repo = options.official_repo.resolve()
    if not (repo / 'motionreward/models/lora_retrieval.py').is_file():
        raise ValueError('Need the official repository checkout')
    sys.path.insert(0, str(repo))
    models = importlib.import_module('motionreward.models')
    config = importlib.import_module('motionreward.utils.config_utils')
    lora = importlib.import_module('motionreward.models.lora_modules')
    encoders = importlib.import_module('motionreward.models.lora_retrieval')
    for module in (models, config, lora, encoders):
        if not Path(module.__file__).resolve().is_relative_to(repo):
            raise ValueError('An already-imported motionreward package shadows the supplied official checkout')
    cfg = config.get_model_config(options.model_size)
    fields = ('latent_dim', 'unified_dim', 'encoder_num_layers', 'encoder_num_heads', 'encoder_ff_size',
              'text_num_layers', 'text_num_heads', 'text_ff_size', 'proj_hidden_dim', 'proj_num_layers')
    model = models.MultiReprRetrievalWithLoRA(t5_path=str(options.t5_path.resolve()), temp=.1, thr=.8,
        **{key: cfg[key] for key in fields}, use_unified_dim=True, lora_rank=128, lora_alpha=256, lora_dropout=.1)
    stage1 = checkpoint_state(torch, options.stage1, 'state_dict')
    coverage = {'stage1': strict_backbone(model, stage1, torch)}
    del stage1
    if options.critic_lora:
        model.inject_critic_lora()
        coverage['critic_lora'] = strict_lora(model, checkpoint_state(torch, options.critic_lora, 'lora_state_dict'), torch, lora.load_lora_state_dict)
        head = checkpoint_state(torch, options.critic_head, 'head_state_dict')
        if 'state_dict' in head:
            head = head['state_dict']
        model.critic_head.load_state_dict(head, strict=True)
        coverage['critic_head'] = {'strict': True, 'keys': sorted(head)}
        lora.disable_lora(model.critic_lora_modules)
    # Avoid transiently moving the multi-GB T5 to CUDA when text_device=cpu.
    clip = model._modules.pop('clip')
    try:
        model.to(options.device)
    finally:
        model.add_module('clip', clip)
    clip.to(options.text_device)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if not getattr(options, 'record_provenance', True):
        t5_root = options.t5_path.resolve()
        has_weights = any(path.is_file() and '.cache' not in path.relative_to(t5_root).parts
                          for suffix in ('.bin', '.safetensors')
                          for path in t5_root.rglob('*' + suffix))
        if not (t5_root / 'modules.json').is_file() or not has_weights:
            raise ValueError('Need complete local pretrained SentenceTransformer modules and weights')
        return model, encoders.process_T5_outputs, lora, {
            'record_provenance': False, 'coverage': coverage, 'model_size': options.model_size,
            'lora_rank': 128, 'lora_alpha': 256, 't5_path': str(t5_root),
            'device': options.device, 'text_device': options.text_device}
    sources = {str(path.relative_to(repo)): fingerprint(path) for path in sorted((repo / 'motionreward').rglob('*.py'))}
    t5_root = options.t5_path.resolve()
    t5_files = {str(path.relative_to(t5_root)): fingerprint(path) for path in sorted(t5_root.rglob('*'))
                if path.is_file() and path.suffix in ('.json', '.bin', '.safetensors', '.model', '.txt')
                and '.cache' not in path.relative_to(t5_root).parts}
    if 'modules.json' not in t5_files or not any(name.endswith(('.bin', '.safetensors')) for name in t5_files):
        raise ValueError('Need complete local pretrained SentenceTransformer modules and weights')
    return model, encoders.process_T5_outputs, lora, {'coverage': coverage, 'official_source': sources,
        'model_size': options.model_size, 'lora_rank': 128, 'lora_alpha': 256,
        'stage1': fingerprint(options.stage1),
        'critic_lora': fingerprint(options.critic_lora) if options.critic_lora else None,
        'critic_head': fingerprint(options.critic_head) if options.critic_head else None,
        't5_path': str(t5_root), 't5_files': t5_files, 'device': options.device, 'text_device': options.text_device}


def measure(options, prepared, model, process_text, lora, torch, np):
    device = torch.device(options.device)
    rows = []
    def isolated(domain, identity, trial, function):
        with isolated_rng(torch, np, seed_for(options.seed, domain, identity, trial), device), torch.no_grad():
            return function()
    def motion(array):
        tensor = torch.from_numpy(array[None]).to(device)
        latent, _ = model.encode_motion(tensor, [len(array)], repr_type='263', timestep=None)
        return latent.squeeze(0)
    def text(caption):
        lengths, tokens, _ = process_text([caption], model.clip)
        latent, _ = model.encode_text(tokens.to(device), lengths, timestep=None)
        return latent.squeeze(0)
    def cosine(left, right):
        return float(torch.nn.functional.cosine_similarity(left, right, dim=-1).item())
    for trial in range(options.mc_samples):
        if options.critic_lora:
            lora.disable_lora(model.critic_lora_modules)
        texts = [isolated('text', c['context_id'], trial, lambda c=c: text(c['text'])) for c in prepared]
        references = [isolated('gt_reference', c['context_id'], trial,
                              lambda c=c: motion(c['samples'][0]['features'])) for c in prepared]
        for index, context in enumerate(prepared):
            wrong = (index + 1) % len(prepared)
            for sample in context['samples']:
                latent = isolated('backbone_motion', sample['observation_id'], trial, lambda: motion(sample['features']))
                row = {key: value for key, value in sample.items() if key != 'features'}
                row.update(context_id=context['context_id'], text=context['text'], length=context['length'], trial=trial,
                    retrieval=cosine(latent, texts[index]), retrieval_wrong_text=cosine(latent, texts[wrong]),
                    m2m=cosine(latent, references[index]), m2m_wrong_gt=cosine(latent, references[wrong]),
                    wrong_context_id=prepared[wrong]['context_id'])
                if options.critic_lora:
                    lora.enable_lora(model.critic_lora_modules)
                    try:
                        row['critic'] = isolated('critic', sample['observation_id'], trial,
                            lambda: float(model.critic_head(motion(sample['features'])).squeeze().item()))
                    finally:
                        lora.disable_lora(model.critic_lora_modules)
                if not all(math.isfinite(value) for value in row.values() if isinstance(value, float)):
                    raise ValueError('Nonfinite MotionReward measurement')
                rows.append(row)
        print(json.dumps({'completed_mc_trial': trial + 1, 'observations': len(rows)}), flush=True)
    summaries = []
    metric_keys = ('retrieval', 'retrieval_wrong_text', 'm2m', 'm2m_wrong_gt') + (('critic',) if options.critic_lora else ())
    for context in prepared:
        for sample in context['samples']:
            selected = [row for row in rows if row['observation_id'] == sample['observation_id']]
            result = {key: value for key, value in selected[0].items() if key not in metric_keys and key != 'trial'}
            result['metrics'] = {}
            for key in metric_keys:
                values = np.asarray([row[key] for row in selected], dtype=np.float64)
                result['metrics'][key] = {'samples': values.tolist(), 'mean': float(values.mean()),
                    'population_variance': float(values.var()),
                    'sample_variance': float(values.var(ddof=1)) if len(values)>1 else None}
            summaries.append(result)
    return rows, summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ('official-repo', 'stage1', 't5-path', 'source-mean', 'source-std', 'motionreward-mean',
                 'motionreward-std', 'generated-manifest', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    for name in ('critic-lora', 'critic-head', 'generation-report', 'humanml-root'):
        parser.add_argument('--' + name, type=Path)
    parser.add_argument('--model-size', default='tiny')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--text-device', default='cpu', choices=('cpu', 'cuda:0'))
    parser.add_argument('--cuda-visible-devices')
    parser.add_argument('--mc-samples', type=int, default=3)
    parser.add_argument('--seed', type=int, default=1234)
    parser.add_argument('--contexts', type=int, default=4)
    parser.add_argument('--replicas', type=int, default=4)
    parser.add_argument('--validate-only', action='store_true')
    options = parser.parse_args(argv)
    if bool(options.critic_lora) != bool(options.critic_head):
        parser.error('Supply BOTH critic LoRA/head or neither; random/partial critic scoring is forbidden')
    if options.mc_samples < 1 or options.contexts < 2 or options.replicas < 2 or not 0 <= options.seed < 2 ** 63:
        parser.error('Need >=1 MC sample, >=2 contexts/replicas and a 63-bit nonnegative seed')
    if options.device != 'cpu' and options.device != 'cuda:0':
        parser.error('Use cpu or logical cuda:0 with explicit visibility')
    if options.text_device.startswith('cuda') and options.device != options.text_device:
        parser.error('CUDA T5 requires the same explicit scoring device')
    return options


def main(argv=None):
    options = parse_args(argv)
    if options.output.exists():
        raise FileExistsError('Use a new output file to preserve earlier calibration evidence')
    options.output.parent.mkdir(parents=True, exist_ok=True)
    if options.device == 'cpu':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    elif options.cuda_visible_devices is not None:
        os.environ['CUDA_VISIBLE_DEVICES'] = options.cuda_visible_devices
    elif not os.environ.get('CUDA_VISIBLE_DEVICES'):
        raise ValueError('Set explicit CUDA visibility before importing Torch')
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['TOKENIZERS_PARALLELISM'] = 'false'
    import numpy as np
    report = {'status': 'validating', 'uses_FID_encoder': False, 'training': False,
        'purpose': 'fixed train-context independent MotionReward calibration only; no training reward change',
        'script': fingerprint(__file__), 'arguments': {key: str(value) if isinstance(value, Path) else value for key, value in vars(options).items()}}
    save_json(options.output, report)
    try:
        prepared, report['inputs'] = prepare_inputs(options, np)
        if options.validate_only:
            report['status'] = 'inputs_validated_model_not_loaded'
        else:
            import torch
            model, process_text, lora, report['model'] = load_official(options, torch)
            report['status'] = 'scoring'
            save_json(options.output, report)
            report['observations'], report['summaries'] = measure(options, prepared, model, process_text, lora, torch, np)
            report.update(status='complete_calibration_measurement', mc_samples=options.mc_samples,
                posterior_variance_estimated=options.mc_samples>1,
                interpretation='Per-observation MC variance is posterior-sampling variance. Retrieval/M2M share one clean backbone motion draw per trial; critic uses an independent LoRA draw and has no text input. Wrong controls rotate the fixed contexts. No inference that any scalar equals FID or guarantees FID improvement.',
                embedding_definition='Official encode_motion/encode_text posterior rsample with timestep=None; no posterior-mean substitution.',
                rng='SHA256 domain-separated per-observation seeds; Python/NumPy/Torch states restored per call.')
        save_json(options.output, report)
    except Exception as error:
        report.update(status='failed', error=type(error).__name__ + ': ' + str(error))
        save_json(options.output, report)
        raise


if __name__ == '__main__':
    main()
