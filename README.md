# From Motion Space to Perception Space: Rendering-Domain Reinforcement Learning for Text-to-Motion Generation

<!-- Replace the # targets below when the public resources are available. -->
[![Paper](https://img.shields.io/badge/Paper-PDF-red?style=plastic&logo=adobeacrobatreader&logoColor=red)](#)
[![arXiv](https://img.shields.io/badge/arXiv-TODO-b31b1b.svg)](#)
[![Project Page](https://img.shields.io/badge/Project-Page-blue?style=plastic&logo=githubpages&logoColor=blue)](https://cxhcmhhh.github.io/FromMotionToPerceptionProject/)
[![Checkpoints](https://img.shields.io/badge/Google_Drive-Storage-dfa12b?style=flat&logo=googledrive&logoColor=white)](https://drive.google.com/drive/folders/1oFDNAf-FkHBBnlCjngBWRfbFO6sYCZYX?usp=sharing)
[![YouTube](https://img.shields.io/badge/YouTube-Video-red?style=plastic&logo=youtube&logoColor=red)](#)

This repository is the official PyTorch implementation of the paper
**From Motion Space to Perception Space: Rendering-Domain Reinforcement Learning for Text-to-Motion Generation**.

**Xinhao Cai**, **Minghang Zheng**, **Xuanlin Ren**, **Qianqian Tang**, **Yang Liu**

[Paper](#) | [arXiv](#) | [Project](https://cxhcmhhh.github.io/FromMotionToPerceptionProject/) | [Checkpoints](https://drive.google.com/drive/folders/1oFDNAf-FkHBBnlCjngBWRfbFO6sYCZYX?usp=sharing) | [Video](#)

Human motion generation aims to synthesize motions that are both physically
natural and consistent with textual conditions. Although recent diffusion-based
approaches achieve promising results, their objectives are mainly defined in
the 3D motion space through reconstruction or distribution matching, providing
only indirect supervision that may be misaligned with the perceptual quality of
rendered motions. In this work, we propose a rendering-domain reinforcement
learning framework that optimizes motion generation through perceptual feedback
from rendered videos. Given a generated motion sequence, we render it into a
video and leverage video models with rich visual priors to evaluate motion
quality beyond local pose- or frame-level criteria. We further introduce a
multidimensional rendering-aware reward that integrates physical plausibility,
temporal coherence, visual realism, and text–motion consistency, providing
comprehensive feedback for refining the generation policy. Motivated by the
same gap between motion-space proximity and visual perception, we also design
rendering-aware metrics that complement conventional motion-space evaluation
and better align with human judgments of individual samples. By bridging 3D
motion synthesis and video-based perceptual assessment, our framework enables
more realistic, coherent, and semantically aligned human motion generation.
Quantitative and qualitative results demonstrate the effectiveness of our
method across multiple motion generation models.

Our work is accepted by AAAI 2027.

<!-- Add the public teaser/framework image here when available.
<div align="center">
  <img src="assets/teaser.png" width="90%">
</div>
-->

## Environment Setup

### Installation

The code was validated on Linux with Python 3.10.20, PyTorch 1.13.1, and CUDA
11.7. A CUDA GPU with at least 16 GB memory is recommended for evaluation and
24 GB+ for end-to-end training.

1. Create the Conda environment.

```bash
conda create -n motionrl python=3.10 -y
conda activate motionrl
```

2. Install PyTorch and the base Python dependencies.

```bash
pip install -r requirements.txt
```

3. *(Training only)* Because the pretrained video prior (`CogVideoX-2b`),
   2D body landmark analyzer (`MediaPipe`), and auxiliary differentiable
   `MotionReward` worker may require separate runtime dependencies from MLD,
   you can point `train_from_scratch.sh` to separate Python executables via
   environment variables (`VIDEO_PYTHON`, `LANDMARK_PYTHON`,
   `MOTIONREWARD_PYTHON`) or the corresponding CLI flags of `train.py`.

### Data Preparation

This repository evaluates and post-trains text-to-motion diffusion models on
[HumanML3D](https://github.com/EricGuo5513/HumanML3D) starting strictly from
the public pretrained [MLD](https://github.com/ChenFengYe/motion-latent-diffusion)
checkpoint (`1222_mld_humanml3d_FID041.ckpt`). Obtain HumanML3D, the pretrained
MLD weights, `CLIP-ViT-L/14`, and the HumanML3D T2M evaluator assets from their
official releases, and place them under the repository root (or update
`configs/assets.yaml`):

```text
datasets/
  humanml3d/
    Mean.npy
    Std.npy
    train.txt
    val.txt
    test.txt
    new_joint_vecs/
    texts/
deps/
  clip-vit-large-patch14/
  glove/
  t2m/
  smpl/                                     # Required for rendering during training
  plain_smpl_rig.npz                        # Built via scripts/build_paper_smpl_asset.py
  CogVideoX-2b/                             # Required for video-prior rewards during training
  sentence-t5-large/                        # Required for MotionReward auxiliary during training
  motionreward/                             # Required for multi-stage from-scratch training
    repo/                                   # Official MotionReward source
    checkpoints/
      stage1_retrieval_backbone_r128.pth
      stage2_critic_lora_r128.pth
      stage2_critic_head_r128.pth
      stage3_ai_detection_lora_r128.pth
      stage3_ai_detection_head_r128.pth
    train_statistics.pt
    motionreward_Mean.npy
    motionreward_Std.npy
    frozen_t5_text_cache.pt
    frozen_t5_paraphrase_consensus_cache.pt
checkpoints/
  1222_mld_humanml3d_FID041.ckpt
  mld_rendering_rl.pt
```

Download our post-trained checkpoint (`mld_rendering_rl.pt`) and the precomputed
`deps/motionreward/` statistics and frozen T5 caches (`motionrl_training_caches.tar.gz`)
from [Google Drive](https://drive.google.com/drive/folders/1oFDNAf-FkHBBnlCjngBWRfbFO6sYCZYX?usp=sharing).
For rendering-domain training, obtain the licensed SMPL model from the
[official SMPL website](https://smpl.is.tue.mpg.de/) and build the fixed rig
asset (`deps/plain_smpl_rig.npz`) using `scripts/build_paper_smpl_asset.py`.

## Training

### End-to-End RL Fine-Tuning (`train_from_scratch.sh`)

`train_from_scratch.sh` (backed by `train.py` and `configs/recipe_stages.json`)
reproduces the complete 20-stage + 2-soup training pipeline starting strictly
from the public pretrained CLIP MLD checkpoint (`checkpoints/1222_mld_humanml3d_FID041.ckpt`).
Every stage preserves full-motion SMPL RGB rendering, all four rendering-domain
rewards ($R_{\mathrm{nat}}$, $R_{\mathrm{txt}}$, $R_{\mathrm{tmp}}$,
$R_{\mathrm{con}}$), terminal DDPO/PPO updates with the fixed reference policy,
and alternating differentiable MotionReward updates with saved optimizer and RNG
states.

1. Run a dry-run preflight check first (verifies dependencies and materializes
   all 20 stage configs without using a GPU):

```bash
bash train_from_scratch.sh ./runs/mld_rendering_rl 0 --dry-run
```

2. Launch full end-to-end training from scratch and automatically evaluate the
   resulting checkpoint on the HumanML3D `test` split (`seed=1295`):

```bash
bash train_from_scratch.sh ./runs/mld_rendering_rl 0 --eval-s1295
```

If `CogVideoX-2b`, `MediaPipe`, or `MotionReward` live in separate Conda
environments, override their Python executables before launching:

```bash
PYTHON_BIN=/path/to/mld/bin/python \
VIDEO_PYTHON=/path/to/video/bin/python \
LANDMARK_PYTHON=/path/to/pose/bin/python \
MOTIONREWARD_PYTHON=/path/to/mr/bin/python \
bash train_from_scratch.sh ./runs/mld_rendering_rl 0 --eval-s1295
```

Training automatically skips stages whose checkpoints already exist
(`--skip-existing`) so interrupted runs can be resumed seamlessly. When all 20
stages and both model soups complete, the final checkpoint is saved to
`runs/mld_rendering_rl/final/mld_rendering_rl.pt`.

*Single-stage training:* To run a standalone single-stage rendering-guided DDPO
experiment directly without the multi-stage schedule, invoke
`scripts/train_ddpo_text.py` with `--reward_fn paper_rendering_reward` and
`--reward_kwargs @configs/reward_4rgb.json`.

## Evaluation

The evaluator runs full HumanML3D `test` motion generation and computes
standard text-to-motion metrics (FID, R-Precision@1/2/3, Matching Score, and
Diversity) using the official pretrained HumanML3D TM2T evaluator and standard
DDIM sampling (`eta=0`, 50 steps, `guidance_scale=7.5`).

### Exact Reproduction on HumanML3D Test (`reproduce_s1295.sh`)

Run the single-seed evaluation script (`seed=1295`, `replication_times=1`,
`batch_size=32`, `num_workers=0`):

```bash
bash reproduce_s1295.sh \
  ./eval_results/mld_rendering_rl_s1295 \
  0 \
  1295 \
  ./checkpoints/mld_rendering_rl.pt
```

Arguments are positional and optional:
`bash reproduce_s1295.sh [OUTPUT_DIR] [GPU_ID_OR_UUID] [SEED] [DDPO_CKPT]`.
You can also invoke the equivalent Python entry point directly (`evaluate.py`
defaults to `--seed 1295 --replication_times 1`):

```bash
python evaluate.py \
  --cfg configs/config_mld_humanml3d.yaml \
  --cfg_assets configs/assets.yaml \
  --base_checkpoint checkpoints/1222_mld_humanml3d_FID041.ckpt \
  --ddpo_checkpoint checkpoints/mld_rendering_rl.pt \
  --split test \
  --seed 1295 \
  --replication_times 1 \
  --device 0 \
  --batch_size 32 \
  --num_workers 0 \
  --skip_multimodality \
  --output_dir eval_results/mld_rendering_rl_s1295
```

<!-- Add rendering-aware evaluation (FSR, Vid-Nat, Vid-Txt) and SALAD adapter commands here when released. -->

### Pretrained Checkpoints

Download our post-trained checkpoint (`mld_rendering_rl.pt`) and optional
from-scratch training caches (`motionrl_training_caches.tar.gz`) from
[Google Drive](https://drive.google.com/drive/folders/1oFDNAf-FkHBBnlCjngBWRfbFO6sYCZYX?usp=sharing).
Obtain the public base MLD checkpoint (`1222_mld_humanml3d_FID041.ckpt`) from
the official [MLD](https://github.com/ChenFengYe/motion-latent-diffusion)
release. The expected layout is:

```text
checkpoints/
  1222_mld_humanml3d_FID041.ckpt
  mld_rendering_rl.pt
```

If running end-to-end training (`train_from_scratch.sh`), extract
`motionrl_training_caches.tar.gz` at the repository root to populate the
statistics and frozen T5 caches under `deps/motionreward/`.

## Verification Tests

Run the lightweight unit tests without requiring datasets or a GPU:

```bash
python -m unittest discover -s tests -v
```

## Citation

If you find this project useful, please consider citing our work.

```bibtex
@inproceedings{cai2027perception,
  title     = {From Motion Space to Perception Space: Rendering-Domain Reinforcement Learning for Text-to-Motion Generation},
  author    = {Cai, Xinhao and Zheng, Minghang and Ren, Xuanlin and Tang, Qianqian and Liu, Yang},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## Acknowledgements

This implementation is built on
[MLD](https://github.com/ChenFengYe/motion-latent-diffusion). We also thank the
authors of [HumanML3D](https://github.com/EricGuo5513/HumanML3D),
[DDPO](https://github.com/kvablack/ddpo-pytorch),
[SALAD](https://github.com/seokhyeonhong/SALAD),
[CogVideoX](https://github.com/THUDM/CogVideo),
[MediaPipe](https://github.com/google-ai-edge/mediapipe),
MotionReward, and
[SMPL](https://smpl.is.tue.mpg.de/).

## License

This project is released under the license in [LICENSE](LICENSE). HumanML3D,
SMPL, pretrained models, and other third-party assets remain subject to their
respective licenses.
