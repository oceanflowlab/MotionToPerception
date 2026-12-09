"""Real official ViCLIP-L independent video/text cosine distance.

Public official release, linked by OpenGVLab's InternVid README:
https://huggingface.co/OpenGVLab/ViCLIP-L-14-hf
This ViT-L model is a named substitute, not InternVideo-1B.
"""
import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np

MODEL_ID = 'OpenGVLab/ViCLIP-L-14-hf'
METRIC_NAME = 'Vid-Txt-ViCLIP-L-cosine-distance'
_CACHE = {}


def canonical_rgb_batch(array, layout=None):
    """Return float32 [B,3,T,H,W]; uint8 is scaled, floats must already be [0,1]."""
    array = np.asarray(array)
    if array.ndim not in (4,5):
        raise ValueError(f'RGB array must be CTHW or BCTHW, got {array.shape}')
    if layout is None:
        candidates = []
        if array.ndim == 4:
            if array.shape[0] == 3:
                candidates.append('CTHW')
            if array.shape[-1] == 3:
                candidates.append('THWC')
        else:
            if array.shape[1] == 3:
                candidates.append('BCTHW')
            if array.shape[-1] == 3:
                candidates.append('BTHWC')
        if len(candidates) != 1:
            raise ValueError(f'ambiguous/invalid RGB shape {array.shape}; set layout explicitly')
        layout = candidates[0]
    permutations = {'CTHW':(0,1,2,3), 'THWC':(3,0,1,2),
                    'BCTHW':(0,1,2,3,4), 'BTHWC':(0,4,1,2,3)}
    if layout not in permutations or len(permutations[layout]) != array.ndim:
        raise ValueError(f'layout {layout!r} incompatible with {array.shape}')
    array = array.transpose(permutations[layout])
    if array.ndim == 4:
        array = array[None]
    if array.shape[1] != 3 or any(size < 1 for size in array.shape):
        raise ValueError(f'expected positive B,3,T,H,W dimensions, got {array.shape}')
    if array.dtype == np.uint8:
        array = array.astype(np.float32)/255
    elif np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float32, copy=False)
    else:
        raise ValueError('RGB arrays must be uint8 or floating point')
    if not np.isfinite(array).all() or array.min() < 0 or array.max() > 1:
        raise ValueError('floating RGB values must be finite in [0,1]')
    return np.ascontiguousarray(array)


def sample_frame_indices(total, count=8):
    if total < 1:
        raise ValueError('video contains no frames')
    return np.arange(count)*(total//count) if total >= count else np.linspace(0,total-1,count).round().astype(int)


def _official_class(source_root):
    root = Path(source_root).resolve()
    required = ['viclip.py','configuration_viclip.py','viclip_vision.py','viclip_text.py','simple_tokenizer.py','bpe_simple_vocab_16e6.txt.gz']
    for name in required:
        if not (root/name).is_file():
            raise FileNotFoundError(f'Incomplete official ViCLIP-L-14-hf snapshot: {root/name}')
    name = '_motionrl_official_viclip'
    if name in sys.modules:
        if list(sys.modules[name].__path__) != [str(root)]:
            raise RuntimeError('Cannot mix different ViCLIP source snapshots in one worker')
    else:
        package = types.ModuleType(name)
        package.__path__ = [str(root)]
        sys.modules[name] = package
    config_class = importlib.import_module(name+'.configuration_viclip').Config
    model_class = importlib.import_module(name+'.viclip').ViCLIP
    return root, config_class, model_class


class ViCLIPDistance:
    def __init__(self, source_root, checkpoint=None, device='cuda:0', dtype='float32'):
        import torch
        from safetensors.torch import load_file
        self.torch, self.device = torch, torch.device(device)
        from mld.utils.cuda import ensure_uuid_cuda_device_count
        self.cuda_count_compatibility = (ensure_uuid_cuda_device_count(torch)
            if self.device.type == 'cuda' else {'applied':False,'reason':'cpu_evaluator'})
        if dtype not in ('float32','float16','bfloat16'):
            raise ValueError('dtype must be float32, float16, or bfloat16')
        self.dtype = getattr(torch, dtype)
        root, Config, OfficialViCLIP = _official_class(source_root)
        self.checkpoint = str(Path(checkpoint or root/'model.safetensors').resolve())
        if not self.checkpoint.endswith('.safetensors'):
            raise ValueError('this adapter uses the official public model.safetensors release')
        config = Config(size='l', tokenizer_path=str(root/'bpe_simple_vocab_16e6.txt.gz'))
        model = OfficialViCLIP(config)
        state = load_file(self.checkpoint, device='cpu')
        # No random or missing retrieval weights may be used to report a score.
        model.load_state_dict(state, strict=True)
        del state
        model.eval().requires_grad_(False)
        # Official LayerNorm casts activations to FP32. Keep parameters FP32;
        # optional autocast changes arithmetic without breaking those LayerNorms.
        self.model = model.to(self.device)
        self.source_root = str(root)

    def __call__(self, videos, texts, layout=None):
        torch = self.torch
        if torch.is_tensor(videos):
            detached = videos.detach().cpu()
            videos = detached.numpy() if detached.dtype == torch.uint8 else detached.float().numpy()
        videos = canonical_rgb_batch(videos, layout=layout)
        if isinstance(texts, str):
            texts = [texts]
        if len(texts) != len(videos) or any(not isinstance(text,str) or not text.strip() for text in texts):
            raise ValueError('provide one nonempty matched text per video')
        mean = torch.tensor([.485,.456,.406],device=self.device).view(1,1,3,1,1)
        std = torch.tensor([.229,.224,.225],device=self.device).view(1,1,3,1,1)
        values = []
        with torch.inference_mode():
            for video, text in zip(videos,texts):
                indices = sample_frame_indices(video.shape[1])
                # CTHW -> TCHW, eight uniformly stride-sampled frames as official demo.
                frames = torch.from_numpy(video[:,indices].copy()).permute(1,0,2,3).to(self.device)
                frames = torch.nn.functional.interpolate(frames,size=(224,224),mode='bilinear',align_corners=False)
                frames = (frames.unsqueeze(0)-mean)/std
                autocast_enabled = self.dtype != torch.float32 and self.device.type == 'cuda'
                with torch.autocast(device_type=self.device.type,dtype=self.dtype if autocast_enabled else torch.bfloat16,enabled=autocast_enabled):
                    v = self.model.get_vid_features(frames).float()
                    # encode_text bypasses the official mutable default feature cache.
                    t = self.model.encode_text(text).float()
                v = torch.nn.functional.normalize(v,dim=-1)
                t = torch.nn.functional.normalize(t,dim=-1)
                values.append((1-(v*t).sum(-1)).squeeze(0))
        result = torch.stack(values)
        if not torch.isfinite(result).all():
            raise RuntimeError('ViCLIP produced nonfinite feature distances')
        return {'values':result, 'metric':METRIC_NAME, 'model_id':MODEL_ID,
                'paper_model_exact_match':False, 'lower_is_better':True,
                'definition':'1-cosine(video_feature,text_feature); RGB8-frame stride sampling,224px bilinear,ImageNet normalization; short clips duplicate frames',
                'dtype':str(self.dtype), 'source_root':self.source_root}


def viclip_video_text_distance_npy(rgb_path,texts,config=None,layout=None):
    config = {} if config is None else config
    root = config.get('source_root',config.get('model_path'))
    if not root:
        raise ValueError('ViCLIP config needs source_root (official local HF snapshot)')
    key = (str(Path(root).resolve()),str(config.get('checkpoint','')),config.get('device','cuda:0'),config.get('dtype','float32'))
    if key not in _CACHE:
        _CACHE[key] = ViCLIPDistance(key[0],checkpoint=key[1] or None,device=key[2],dtype=key[3])
    array = np.load(rgb_path,allow_pickle=False)
    return _CACHE[key](array,texts,layout=layout)


def viclip_video_text_distance_file(video_path, text, seed=1234, config=None):
    """Scalar callable plugin for evaluate_rendered_motion (saved RGB.npy only)."""
    config = dict(config or {})
    if Path(video_path).suffix.lower() != '.npy':
        raise ValueError('ViCLIP file plugin expects saved RGB.npy; use explicit RGB export')
    layout = config.get('layout')
    batch = canonical_rgb_batch(np.load(video_path, allow_pickle=False), layout)
    if batch.shape[0] != 1:
        raise ValueError('one manifest sample requires B=1 in the saved RGB array; export per-item files')
    result = viclip_video_text_distance_npy(video_path, [text], config=config, layout=layout)
    values = result.pop('values')
    if len(values) != 1:
        raise RuntimeError('ViCLIP scalar plugin received multiple scores for one manifest sample')
    return {'value': float(values[0]), 'seed': seed, **result}
