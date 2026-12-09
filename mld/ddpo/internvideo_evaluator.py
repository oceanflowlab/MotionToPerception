"""Independent InternVideo2 Stage2-1B video/text cosine distance.

This is an explicitly named substitute for the paper's unspecified InternVideo-1B
checkpoint/feature distance. It uses the official OpenGVLab visual and BERT code
and the complete Stage2 checkpoint. No scoring with partially loaded weights.
Official API references:
https://github.com/OpenGVLab/InternVideo/tree/main/InternVideo2/multi_modality
https://huggingface.co/OpenGVLab/InternVideo2-Stage2_1B-224p-f4
"""
import importlib
from collections import OrderedDict
import importlib.util
import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np

METRIC_NAME = 'Vid-Txt-InternVideo2-Stage2-1B-cosine-distance'
MODEL_ID = 'OpenGVLab/InternVideo2-Stage2_1B-224p-f4'
_CACHE = {}


class AttrDict(dict):
    __getattr__ = dict.__getitem__
    __setattr__ = dict.__setitem__


def official_modules(source_root):
    """Load only the official retrieval backbones, avoiding unrelated LLaMA deps."""
    import torch
    source_root = Path(source_root).resolve()
    if (source_root/'InternVideo2/multi_modality').is_dir():
        source_root = source_root/'InternVideo2/multi_modality'
    expected = source_root/'models/backbones/internvideo2/internvideo2.py'
    if not expected.is_file():
        raise FileNotFoundError(f'Official InternVideo2 source not found: {expected}')
    prefix = '_motionrl_internvideo2_official'
    paths = {'': source_root, '.models': source_root/'models',
             '.models.backbones': source_root/'models/backbones',
             '.models.backbones.internvideo2': source_root/'models/backbones/internvideo2',
             '.models.backbones.bert': source_root/'models/backbones/bert'}
    for suffix, location in paths.items():
        name = prefix+suffix
        if name in sys.modules:
            if list(sys.modules[name].__path__) != [str(location)]:
                raise RuntimeError('Cannot mix two different InternVideo source directories in one worker')
            continue
        package = types.ModuleType(name)
        package.__path__ = [str(location)]
        sys.modules[name] = package
    # The official module imports FlashAttention eagerly even with all fused flags
    # disabled. Its eager PyTorch attention is used below; the disabled class can
    # never produce an output, preventing a silent fallback to incorrect kernels.
    if importlib.util.find_spec('flash_attn') is None:
        name = prefix+'.models.backbones.internvideo2.flash_attention_class'
        module = types.ModuleType(name)
        class DisabledFlashAttention(torch.nn.Module):
            def __init__(self, *args, **kwargs):
                raise RuntimeError('FlashAttention disabled; configure the eager attention path')
        module.FlashAttention = DisabledFlashAttention
        sys.modules[name] = module
    # Official BERT imports these utilities at their pre-transformers-4.40 path.
    import transformers.modeling_utils as modeling_utils
    import transformers.pytorch_utils as pytorch_utils
    for name in ('apply_chunking_to_forward', 'find_pruneable_heads_and_indices', 'prune_linear_layer'):
        if not hasattr(modeling_utils, name):
            setattr(modeling_utils, name, getattr(pytorch_utils, name))
    visual = importlib.import_module(prefix+'.models.backbones.internvideo2.internvideo2')
    bert = importlib.import_module(prefix+'.models.backbones.bert.xbert')
    tokenizer = importlib.import_module(prefix+'.models.backbones.bert.tokenization_bert')
    return source_root, visual, bert, tokenizer


def sample_frame_indices(total, count=4):
    if total < 1 or count < 1:
        raise ValueError('frame counts must be positive')
    # Same stride/start convention as the official demo for videos >=4 frames.
    if total >= count:
        return np.arange(count, dtype=int) * (total // count)
    return np.linspace(0, total-1, count).round().astype(int)


class InternVideo2Distance:
    def __init__(self, checkpoint, source_root, tokenizer_path, device='cuda:0', dtype='bfloat16'):
        import torch
        self.torch = torch
        self.device = torch.device(device)
        from mld.utils.cuda import ensure_uuid_cuda_device_count
        self.cuda_count_compatibility = (ensure_uuid_cuda_device_count(torch)
            if self.device.type == 'cuda' else {'applied':False,'reason':'cpu_evaluator'})
        self.dtype = {'float32': torch.float32, 'float16': torch.float16,
                      'bfloat16': torch.bfloat16}[dtype]
        self.checkpoint = str(Path(checkpoint).resolve())
        if not Path(self.checkpoint).is_file():
            raise FileNotFoundError(self.checkpoint)
        root, visual, bert, tokenization = official_modules(source_root)
        self.source_root = str(root)
        # Newer transformers inspects get_vocab()/do_lower_case inside its base
        # constructor. The official tokenizer initializes those fields afterwards;
        # preinitialize the same objects, retaining all official tokenization rules.
        class CompatibleTokenizer(tokenization.BertTokenizer):
            def __init__(self, vocab_file, **kwargs):
                self.vocab = tokenization.load_vocab(vocab_file)
                self.ids_to_tokens = OrderedDict((i, token) for token, i in self.vocab.items())
                self.do_basic_tokenize = kwargs.get('do_basic_tokenize', True)
                self.basic_tokenizer = tokenization.BasicTokenizer(
                    do_lower_case=kwargs.get('do_lower_case', True),
                    never_split=kwargs.get('never_split'),
                    tokenize_chinese_chars=kwargs.get('tokenize_chinese_chars', True),
                    strip_accents=kwargs.get('strip_accents'))
                self.wordpiece_tokenizer = tokenization.WordpieceTokenizer(
                    self.vocab, unk_token=kwargs.get('unk_token', '[UNK]'))
                super().__init__(vocab_file, **kwargs)
        self.tokenizer = CompatibleTokenizer.from_pretrained(str(tokenizer_path), local_files_only=True)
        config = AttrDict(vision_encoder=AttrDict(
            clip_embed_dim=768, use_flash_attn=False, use_fused_rmsnorm=False,
            use_fused_mlp=False, num_frames=4, tubelet_size=1,
            sep_image_video_pos_embed=True, use_checkpoint=False, checkpoint_num=0,
            clip_teacher_embed_dim=3200, clip_teacher_final_dim=768,
            clip_norm_type='l2', clip_return_layer=6, clip_student_return_interval=1,
            pretrained=None))
        bert_config = bert.BertConfig.from_json_file(str(root/'configs/config_bert_large.json'))
        bert_config.encoder_width = 1408
        bert_config.fusion_layer = 19
        bert_config.gradient_checkpointing = False
        # Construct architecture only, then restore every required parameter from
        # Stage2; a separate 1.3GB BERT initialization checkpoint is unnecessary.
        model = torch.nn.Module()
        model.vision_encoder = visual.pretrain_internvideo2_1b_patch14_224(config)
        model.text_encoder = bert.BertForMaskedLM(bert_config)
        model.vision_proj = torch.nn.Linear(768, 512)
        model.text_proj = torch.nn.Linear(1024, 512)
        payload = torch.load(self.checkpoint, map_location='cpu', weights_only=False)
        state = payload.get('model', payload.get('module', payload.get('state_dict', payload)))
        if not isinstance(state, dict):
            raise TypeError('InternVideo2 checkpoint does not contain a state dictionary')
        if state and all(key.startswith('module.') for key in state):
            state = {key[7:]: value for key, value in state.items()}
        incompatible = model.load_state_dict(state, strict=False)
        # Extra loss/teacher heads in the official pretraining checkpoint are
        # allowed. Missing learned retrieval weights are an error, never a score.
        parameter_names = set(dict(model.named_parameters()))
        missing = [key for key in incompatible.missing_keys if key in parameter_names]
        if missing:
            raise RuntimeError(f'Incomplete InternVideo2 checkpoint; missing {missing[:20]}')
        self.load_report = {'missing_buffers': list(incompatible.missing_keys),
                            'ignored_checkpoint_keys': list(incompatible.unexpected_keys)}
        model.eval().requires_grad_(False)
        self.model = model.to(device=self.device, dtype=self.dtype)
        del payload, state
        result = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True)
        self.source_commit = result.stdout.strip() if result.returncode == 0 else None

    def __call__(self, videos, texts):
        """videos RGB float [B,C,T,H,W] in [0,1], one matched text per video."""
        import cv2
        torch = self.torch
        if videos.ndim != 5 or videos.shape[1] != 3 or len(texts) != videos.shape[0]:
            raise ValueError('expected [B,3,T,H,W] videos and B matched text strings')
        if not torch.isfinite(videos).all() or videos.min() < 0 or videos.max() > 1:
            raise ValueError('RGB videos must be finite in [0,1]')
        mean = np.array([.485, .456, .406], dtype=np.float32)
        std = np.array([.229, .224, .225], dtype=np.float32)
        scores = []
        with torch.inference_mode():
            for video, text in zip(videos, texts):
                if not isinstance(text, str) or not text.strip():
                    raise ValueError('matched text must be nonempty')
                frames = video.detach().cpu().float().permute(1,2,3,0).numpy()
                frames = frames[sample_frame_indices(len(frames), 4)]
                frames = np.stack([cv2.resize(frame, (224,224), interpolation=cv2.INTER_LINEAR) for frame in frames])
                frames = (frames-mean)/std
                tube = torch.from_numpy(frames).permute(3,0,1,2).unsqueeze(0).to(device=self.device, dtype=self.dtype)
                _, pooled, _, _ = self.model.vision_encoder(tube, None, False)
                visual = torch.nn.functional.normalize(self.model.vision_proj(pooled).float(), dim=-1)
                tokens = self.tokenizer(text, padding='max_length', truncation=True, max_length=40, return_tensors='pt').to(self.device)
                encoded = self.model.text_encoder.bert(tokens.input_ids, attention_mask=tokens.attention_mask, return_dict=True, mode='text')
                textual = torch.nn.functional.normalize(self.model.text_proj(encoded.last_hidden_state[:,0]).float(), dim=-1)
                scores.append((1-(visual*textual).sum(-1)).squeeze(0))
        return {'vid_txt_internvideo2_distance': torch.stack(scores), 'metric': METRIC_NAME,
                'model_id': MODEL_ID, 'lower_is_better': True, 'paper_model_exact_match': False,
                'definition': '1 - cosine_similarity(L2(vision_proj), L2(text_proj)); 4 stride-sampled RGB frames at 224px',
                'source_commit': self.source_commit, 'load_report': self.load_report}


def internvideo2_video_text_distance_file(video_path, text, seed=1234, config=None):
    import cv2
    import torch
    config = {} if config is None else config
    required = ('checkpoint', 'source_root', 'tokenizer_path')
    if any(not config.get(key) for key in required):
        raise ValueError(f'InternVideo2 evaluator config requires {required}')
    key = tuple(str(config.get(name, default)) for name, default in
                [('checkpoint',''), ('source_root',''), ('tokenizer_path',''), ('device','cuda:0'), ('dtype','bfloat16')])
    if key not in _CACHE:
        _CACHE[key] = InternVideo2Distance(*key[:3], device=key[3], dtype=key[4])
    capture = cv2.VideoCapture(str(video_path))
    frames = []
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    finally:
        capture.release()
    if not frames:
        raise ValueError(f'Cannot decode RGB video: {video_path}')
    tensor = torch.from_numpy(np.stack(frames)).permute(3,0,1,2).unsqueeze(0).float()/255
    result = _CACHE[key](tensor, [text])
    value = float(result.pop('vid_txt_internvideo2_distance')[0].cpu())
    if not math.isfinite(value):
        raise RuntimeError('InternVideo2 returned nonfinite distance')
    return {'value': value, 'seed': seed, **result}
