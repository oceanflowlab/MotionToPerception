"""Train-only calibration of the extra paired-MLD-VAE anchor.

Input checks/statistics use NumPy. Model loading is lazy, strict, and uses the
same native configuration classes as training; no evaluator is constructed.
"""
import hashlib
import math
from pathlib import Path
import sys
import numpy as np


def fingerprint(path):
    path=Path(path).resolve();digest=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
    return {'path':str(path),'bytes':path.stat().st_size,'sha256':digest.hexdigest()}


def normalize_humanml(features,mean,std):
    features=np.asarray(features);mean=np.asarray(mean);std=np.asarray(std)
    if features.ndim!=2 or features.shape[1]!=263 or mean.shape!=(263,) or std.shape!=(263,):
        raise ValueError('Need full HumanML features [T,263] and training Mean/Std [263]')
    if not np.isfinite(features).all() or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any():
        raise ValueError('Invalid full features or normalization statistics')
    return ((features-mean)/std).astype(np.float32)


def full_feature_controls(normalized,seed,jitter_std=.1):
    normalized=np.asarray(normalized)
    if normalized.ndim!=2 or normalized.shape[1]!=263 or len(normalized)<2 or not np.isfinite(normalized).all():
        raise ValueError('Need normalized full HumanML features [T>=2,263]; joints cannot recover missing rotations')
    if not math.isfinite(jitter_std) or jitter_std<=0:raise ValueError('Need positive finite normalized jitter')
    if not np.issubdtype(normalized.dtype,np.floating):raise ValueError('Need floating normalized features')
    rng=np.random.default_rng(seed)
    hidden=normalized.copy();hidden[:,67:259]+=rng.normal(0,jitter_std,(len(hidden),192)).astype(normalized.dtype)
    full=(normalized+rng.normal(0,jitter_std,normalized.shape)).astype(normalized.dtype)
    order=rng.permutation(len(normalized))
    if np.array_equal(order,np.arange(len(normalized))):order=np.roll(order,1)
    return {'gt_self':normalized.copy(),'renderer_hidden_jitter':hidden,'all_feature_jitter':full,
        'temporal_shuffle_features':normalized[order].copy()}, {'seed':int(seed),'normalized_jitter_std':float(jitter_std),
        'shuffle_order':order.tolist(),'interpretation':'Synthetic feature stress tests, not guaranteed physically valid or universally worse motion.',
        'gt_self_interpretation':'Identical-input cosine=1 is a sanity check, not proof of critic validity.'}


def load_generated_features(entry,context,manifest_directory,mean,std,normalization_fingerprints=None):
    if 'joints_path' in entry:raise ValueError('Joints cannot recover full rotation/velocity features; supply actual features_path')
    if entry.get('context_id')!=context['context_id'] or entry.get('text')!=context['text'] or entry.get('length')!=context['length']:
        raise ValueError('Generated full features must match exact train context, text and length')
    if entry.get('normalization') not in ('mld_normalized','raw_humanml'):raise ValueError('Declare normalization explicitly')
    if entry['normalization']=='mld_normalized':
        expected=normalization_fingerprints or {}
        if any(not expected.get(key) or entry.get(key)!=expected[key] for key in ('mean_sha256','std_sha256')):
            raise ValueError('Normalized generated features require matching training Mean/Std SHA256')
    path=(Path(manifest_directory)/entry['features_path']).resolve();features=np.load(path,allow_pickle=False)
    if features.shape!=(context['length'],263) or not np.isfinite(features).all():raise ValueError('Need actual generated full features [valid_T,263]')
    if entry['normalization']=='raw_humanml':features=normalize_humanml(features,mean,std)
    return features.astype(np.float32),fingerprint(path)


def summarize_anchor_records(records):
    from .reward_diagnostics import metric_summary
    contexts={};all_margins={}
    for row in records:contexts.setdefault(row['context_id'],[]).append(row)
    report={'contexts':{},'aggregate_context_mean_margins':{},
        'interpretation':'Train-pair VAE representation measurements, not FID; self-pair advantage is tautological.'}
    for identity,rows in contexts.items():
        gt=[row for row in rows if row['condition']=='gt_self']
        if len(gt)!=1:raise ValueError('Exactly one actual GT self observation per context required')
        groups={}
        for row in rows:groups.setdefault(row['condition'],[]).append(row)
        summaries={};margins={}
        for name,group in groups.items():
            summaries[name]={key:metric_summary([row[key] for row in group])
                for key in ('reward','cosine','log_norm_penalty')}
            if name!='gt_self':
                margins[name]=metric_summary([gt[0]['reward']-row['reward'] for row in group])
                all_margins.setdefault(name,[]).append(margins[name]['mean'])
        generated=[row for row in rows if row['condition']=='generated']
        values=[row['reward'] for row in generated]
        report['contexts'][identity]={'conditions':summaries,'gt_self_minus_condition':margins,
            'descending_reward_order':[r['observation_id'] for r in sorted(rows,key=lambda row:-row['reward'])],
            'generated_within_group':{'count':len(generated),'reward_range':float(np.ptp(values)) if values else None,
                'reward_population_std':float(np.std(values)) if values else None,
                'distinguishable_pair_fraction_exact':float(np.mean([values[i]!=values[j] for i in range(len(values)) for j in range(i)])) if len(values)>1 else None}}
    report['aggregate_context_mean_margins']={key:metric_summary(values) for key,values in all_margins.items()}
    return report


def strict_checkpoint_component(module,state_dict,prefix):
    """Never permit randomly initialized parameters through strict=False."""
    selected={key[len(prefix)+1:]:value for key,value in state_dict.items() if key.startswith(prefix+'.')}
    if not selected:raise ValueError('Checkpoint has no '+prefix+'.* weights')
    module.load_state_dict(selected,strict=True)
    return {'prefix':prefix,'loaded_key_count':len(selected),'strict':True}


def load_native_anchor_components(cfg_path,assets_path,checkpoint,device='cpu'):
    """Instantiate only the native VAE, never a second policy or FID evaluator.

    The original checkpoint must contain complete vae.* weights. This refuses
    denoiser-only DDPO checkpoints and partial/randomly initialized VAE state.
    """
    import torch
    from types import SimpleNamespace
    from mld.config import parse_args,instantiate_from_config
    old_argv=sys.argv
    try:
        sys.argv=['calibrate_motion_anchor.py','--cfg',str(cfg_path),'--cfg_assets',str(assets_path),'--nodebug']
        cfg=parse_args()
    finally:sys.argv=old_argv
    if cfg.TRAIN.SPLIT!='train':raise ValueError('Anchor calibration requires TRAIN.SPLIT=train')
    root=Path(cfg.DATASET.HUMANML3D.ROOT).resolve()
    mean=np.load(root/'Mean.npy',allow_pickle=False);std=np.load(root/'Std.npy',allow_pickle=False)
    normalize_humanml(np.zeros((1,263),np.float32),mean,std)
    cfg.DATASET.NFEATS=263;cfg.DATASET.NJOINTS=22
    if cfg.model.motion_vae.target!='mld.models.architectures.mld_vae.MldVae':raise ValueError('This calibration requires native MldVae')
    def load(path):
        try:return torch.load(path,map_location='cpu',weights_only=False)
        except TypeError:return torch.load(path,map_location='cpu')
    state=load(checkpoint)
    if not isinstance(state,dict) or 'state_dict' not in state:raise ValueError('Need original full MLD checkpoint with state_dict')
    state=state['state_dict'];vae=instantiate_from_config(cfg.model.motion_vae)
    loaded={'vae':strict_checkpoint_component(vae,state,'vae')}
    model=SimpleNamespace(vae=vae,device=torch.device(device),cfg=cfg)
    del state
    vae.eval()
    for parameter in vae.parameters():parameter.requires_grad_(False)
    vae.to(model.device)
    from omegaconf import OmegaConf
    provenance={'base_checkpoint':fingerprint(checkpoint),'components':loaded,
        'config':fingerprint(cfg_path),'assets':fingerprint(assets_path),
        'resolved_native_vae_config':OmegaConf.to_container(cfg.model.motion_vae,resolve=True),
        'mean':fingerprint(root/'Mean.npy'),'std':fingerprint(root/'Std.npy'),
        'normalization':'same training Mean.npy/Std.npy as HumanML3DDataModule, not T2M evaluator statistics',
        'uses_FID_encoder':False,'dataset_root':str(root),'TRAIN_SPLIT':str(cfg.TRAIN.SPLIT)}
    return model,mean,std,provenance
