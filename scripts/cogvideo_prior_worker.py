"""CogVideoX denoising-loss worker used by the MLD DDPO reward client."""

import argparse
import json
import sys
import traceback
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from diffusers import CogVideoXPipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
from mld.utils.cuda import ensure_uuid_cuda_device_count


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--lora_path", default=None,
                        help="optional frozen CogVideoX LoRA adapter; loaded without fusion")
    parser.add_argument("--vae-device", default="cuda:0")
    parser.add_argument("--transformer-device", default="cuda:1")
    parser.add_argument("--text-device", default="cuda:0")
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="float16")
    parser.add_argument("--sequential-text-offload", action="store_true",
                        help="alternate T5 and transformer on the same CUDA GPU; cache text embeddings on CPU")
    return parser.parse_args()


def emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


class CogVideoScorer:
    def __init__(self, args):
        self.dtype = getattr(torch, args.dtype)
        self.vae_device = torch.device(args.vae_device)
        self.transformer_device = torch.device(args.transformer_device)
        self.text_device = torch.device(args.text_device)
        self.sequential_text_offload = bool(getattr(args,"sequential_text_offload",False))
        self.lora_path = getattr(args,"lora_path",None)
        self.text_offload_cycles = 0
        if self.sequential_text_offload:
            if (self.text_device.type != "cuda" or self.transformer_device.type != "cuda" or
                    (self.text_device.index or 0) != (self.transformer_device.index or 0)):
                raise ValueError("--sequential-text-offload requires text and transformer on the same CUDA device")
            if self.dtype not in (torch.float16,torch.bfloat16):
                raise ValueError("--sequential-text-offload requires --dtype float16 or bfloat16")
        pipe = CogVideoXPipeline.from_pretrained(
            args.model_path,
            torch_dtype=self.dtype,
            local_files_only=True,
            use_safetensors=True,
        )
        if self.lora_path:
            adapter = Path(self.lora_path)
            weight_name = adapter.name if adapter.is_file() else "pytorch_lora_weights.safetensors"
            adapter_directory = str(adapter.parent) if adapter.is_file() else str(adapter)
            pipe.load_lora_weights(adapter_directory, weight_name=weight_name, local_files_only=True)
        self.vae = pipe.vae.to(args.vae_device).eval()
        self.transformer = pipe.transformer.to(args.transformer_device).eval()
        text_device = self.text_device
        text_dtype = self.dtype if self.sequential_text_offload else (torch.float32 if text_device.type == "cpu" else self.dtype)
        initial_text_device = torch.device("cpu") if self.sequential_text_offload else text_device
        self.text_encoder = pipe.text_encoder.to(
            device=initial_text_device, dtype=text_dtype
        ).eval()
        self.tokenizer = pipe.tokenizer
        self.scheduler = pipe.scheduler
        self.prompt_cache = {}
        for module in (self.vae, self.transformer, self.text_encoder):
            module.eval()
            for parameter in module.parameters():
                parameter.requires_grad_(False)
        del pipe

    def _empty_text_cuda_cache(self):
        with torch.cuda.device(self.text_device):
            torch.cuda.empty_cache()

    def _ensure_prompt_cache(self, prompts):
        missing = list(dict.fromkeys(prompt for prompt in prompts if prompt not in self.prompt_cache))
        if not missing:
            return
        sequential = getattr(self,"sequential_text_offload",False)
        if sequential:
            # The VAE may stay on this GPU; only T5 and the denoiser alternate.
            self.transformer.to("cpu")
            self._empty_text_cuda_cache()
        try:
            if sequential:
                self.text_encoder.to(device=self.text_device,dtype=self.dtype)
                self.text_offload_cycles += 1
            for prompt in missing:
                text_inputs = self.tokenizer(
                    [prompt],padding="max_length",
                    max_length=self.transformer.config.max_text_seq_length,
                    truncation=True,add_special_tokens=True,return_tensors="pt",
                )
                with torch.inference_mode():
                    embeds = self.text_encoder(text_inputs.input_ids.to(self.text_device))[0]
                self.prompt_cache[prompt] = embeds.detach().to("cpu")
                # Drop all GPU outputs before bringing the transformer back.
                del embeds,text_inputs
        finally:
            if sequential:
                self.text_encoder.to(device="cpu",dtype=self.dtype)
                self._empty_text_cuda_cache()
                self.transformer.to(self.transformer_device)

    def warm_prompts(self, request):
        """Prewarm all missing rollout prompts in one cache/offload operation."""
        prompts = request.get("prompts", [])
        reference_prompts = request.get("reference_prompts", [""])
        if isinstance(prompts, str):
            prompts = [prompts]
        else:
            prompts = list(prompts)
        if reference_prompts is None:
            reference_prompts = []
        elif isinstance(reference_prompts, str):
            reference_prompts = [reference_prompts]
        else:
            reference_prompts = list(reference_prompts)
        if any(not isinstance(prompt, str) for prompt in prompts + reference_prompts):
            raise TypeError("warm_prompts expects strings for prompts and reference_prompts")
        unique = list(dict.fromkeys(prompts + reference_prompts))
        cache_before = len(self.prompt_cache)
        cycles_before = self.text_offload_cycles
        hits = sum(prompt in self.prompt_cache for prompt in unique)
        # A single call is essential: _ensure_prompt_cache moves the large
        # models once around all missing prompts, including the empty branch.
        self._ensure_prompt_cache(unique)
        metadata = {
            "command": "warm_prompts",
            "requested_prompts": len(prompts),
            "requested_reference_prompts": len(reference_prompts),
            "requested_unique_prompts": len(unique),
            "cache_hits": hits,
            "cache_misses": len(unique) - hits,
            "cache_entries_before": cache_before,
            "cache_entries": len(self.prompt_cache),
            "prompt_cache_entries": len(self.prompt_cache),
            "new_cache_entries": len(self.prompt_cache) - cache_before,
            "text_offload_cycles": self.text_offload_cycles,
            "text_offload_cycles_delta": self.text_offload_cycles - cycles_before,
            "sequential_text_offload": self.sequential_text_offload,
            "text_compute_dtype": str(getattr(self.text_encoder, "dtype", self.dtype)),
        }
        self.last_warm_metadata = metadata
        return metadata

    def prompt_embeds(self, prompt, batch_size):
        self._ensure_prompt_cache([prompt])
        return self.prompt_cache[prompt].to(self.transformer_device, dtype=self.dtype).repeat(batch_size, 1, 1)

    def prompt_batch_embeds(self, prompts):
        if getattr(self,"sequential_text_offload",False):
            self._ensure_prompt_cache(prompts)
        return torch.cat([self.prompt_embeds(prompt, 1) for prompt in prompts], dim=0)

    @staticmethod
    def preprocess(video, frames, height, width, preserve_temporal_samples=False,
                   return_metadata=False):
        # The input is usually a read-only mmap; copy before exposing it to
        # PyTorch so later interpolation never touches read-only storage.
        video = torch.from_numpy(np.array(video, dtype=np.float32, copy=True))
        if video.ndim != 5 or min(video.shape) < 1:
            raise ValueError(f"Expected nonempty [B,C,T,H,W], got {tuple(video.shape)}")
        if height < 1 or width < 1:
            raise ValueError("Video observation height and width must be positive")
        input_shape = list(video.shape)
        metadata = {"input_shape": input_shape, "spatial_padding_lrtb": [0,0,0,0],
                    "temporal_padding_frames": 0, "spatial_pad_value_rgb_0_1": 1.0}
        if video.shape[1] == 1:
            video = video.repeat(1, 3, 1, 1, 1)
        elif video.shape[1] == 4:
            video = video[:, :3]
        if video.shape[1] != 3:
            raise ValueError(f"CogVideoX expects 1/3/4 video channels, got {video.shape[1]}")
        if video.max() > 1.5:
            video = video / 255.0
        if preserve_temporal_samples or frames < 0:
            # Inputs have already been sampled at 2 FPS by the reward. Spatial
            # resize only; never time-stretch a complete motion into 49 frames.
            batch, channels, count, _, _ = video.shape
            padded_count = ((count - 1 + 3) // 4) * 4 + 1
            if frames > 0 and padded_count > frames:
                raise ValueError(f"{count} 2-FPS frames exceed configured maximum {frames}; use input_frames=-1 or segment clips explicitly")
            spatial = video.permute(0,2,1,3,4).reshape(batch*count,channels,*video.shape[-2:])
            source_height, source_width = spatial.shape[-2:]
            scale = min(height/source_height, width/source_width)
            resized_height = min(height,max(1,round(source_height*scale)))
            resized_width = min(width,max(1,round(source_width*scale)))
            spatial = F.interpolate(spatial,size=(resized_height,resized_width),mode="bilinear",align_corners=False)
            left,top = (width-resized_width)//2,(height-resized_height)//2
            right,bottom = width-resized_width-left,height-resized_height-top
            # Preserve human/body aspect ratio. A fixed white border is neutral
            # and shared across samples; legacy interpolation below is unchanged.
            spatial = F.pad(spatial,(left,right,top,bottom),value=1.0)
            video = spatial.reshape(batch,count,channels,height,width).permute(0,2,1,3,4)
            metadata.update(mode="paper_temporal_samples_letterbox",
                            resized_spatial_shape=[resized_height,resized_width],
                            spatial_padding_lrtb=[left,right,top,bottom],
                            temporal_padding_frames=padded_count-count)
            if padded_count > count:
                video = torch.cat([video,video[:,:,-1:].expand(-1,-1,padded_count-count,-1,-1)],dim=2)
        else:
            video = F.interpolate(video, size=(frames, height, width), mode="trilinear", align_corners=False)
            metadata.update(mode="legacy_trilinear_resize",resized_spatial_shape=[height,width])
        metadata["output_shape"] = list(video.shape)
        video = video.clamp(0, 1).mul(2).sub(1)
        return (video,metadata) if return_metadata else video

    def _timesteps(self, count, seed, requested):
        if requested:
            values = [int(value) for value in requested]
            if any(value < 0 or value >= self.scheduler.config.num_train_timesteps for value in values):
                raise ValueError(f"Timesteps must be in [0, {self.scheduler.config.num_train_timesteps})")
            # Explicit timesteps specify a grid. Approximate E_{k,noise} with
            # count independent noise realizations at *each* requested k.
            return [timestep for timestep in values for _ in range(count)]
        generator = torch.Generator(device="cpu").manual_seed(seed)
        return torch.randint(0, self.scheduler.config.num_train_timesteps, (count,), generator=generator).tolist()

    @staticmethod
    def _request_probe_seeds(request):
        noise_seed = int(request.get("seed", 0))
        requested_timestep_seed = request.get("timestep_seed")
        timestep_seed = noise_seed if requested_timestep_seed is None else int(requested_timestep_seed)
        return noise_seed, timestep_seed

    @staticmethod
    def _antithetic_noise(request):
        enabled = bool(request.get("antithetic_noise", False))
        if enabled:
            count = request.get("num_noise_samples", 1)
            if isinstance(count, bool) or not isinstance(count, int) or count <= 0 or count % 2:
                raise ValueError("antithetic_noise requires positive even num_noise_samples")
            if not request.get("timesteps"):
                raise ValueError("antithetic_noise requires an explicit nonempty timesteps grid")
        return enabled

    def scoring_metadata(self, request, preprocessing, timesteps):
        noise_seed, timestep_seed = self._request_probe_seeds(request)
        antithetic_noise = self._antithetic_noise(request)
        return {"native_prediction_type":self.scheduler.config.prediction_type,
                "requested_timesteps":request.get("timesteps"),
                "evaluated_timesteps":list(timesteps),
                "requested_num_noise_samples":int(request.get("num_noise_samples",1)),
                "denoising_trials_per_video":len(timesteps),
                "noise_realizations_per_video":len(timesteps),
                "independent_noise_draws_per_video":len(timesteps)//2 if antithetic_noise else len(timesteps),
                "antithetic_noise":antithetic_noise,
                "lora_path":getattr(self,"lora_path",None),
                "seed":noise_seed,
                "noise_seed":noise_seed,
                "timestep_seed":timestep_seed,
                "timestep_sampling":"explicit_grid" if request.get("timesteps") else "uniform_native_[0,N)",
                "native_timestep_count":int(self.scheduler.config.num_train_timesteps),
                "seed_rule":("noise_seed + even_trial_index; adjacent trials within each explicit timestep use epsilon and -epsilon; shared within batch and conditioned/unconditioned branches" if antithetic_noise else "noise_seed + trial_index; shared within batch and conditioned/unconditioned branches; independent timestep_seed when provided"),
                "preprocessing":preprocessing,
                "sequential_text_offload":getattr(self,"sequential_text_offload",False),
                "text_offload_cycles":getattr(self,"text_offload_cycles",0),
                "prompt_cache_entries":len(getattr(self,"prompt_cache",{})),
                "text_compute_dtype":str(getattr(getattr(self,"text_encoder",None),"dtype",self.dtype))}

    def score(self, request):
        antithetic_noise = self._antithetic_noise(request)
        video = np.load(request["input_path"], mmap_mode="r", allow_pickle=False)
        video, preprocessing = self.preprocess(
            video,
            int(request["input_frames"]),
            int(request["input_height"]),
            int(request["input_width"]),
            bool(request.get("preserve_temporal_samples",False)),
            return_metadata=True,
        )
        micro_batch = max(1, int(request.get("micro_batch_size", 1)))
        noise_samples = max(1, int(request.get("num_noise_samples", 1)))
        seed, timestep_seed = self._request_probe_seeds(request)
        timesteps = self._timesteps(noise_samples, timestep_seed, request.get("timesteps"))
        if getattr(self,"sequential_text_offload",False):
            self._ensure_prompt_cache([request.get("prompt","")])
        self.last_score_metadata = self.scoring_metadata(request,preprocessing,timesteps)
        losses = []
        for start in range(0, video.shape[0], micro_batch):
            pixels = video[start : start + micro_batch].to(self.vae_device, dtype=self.dtype)
            with torch.inference_mode():
                posterior = self.vae.encode(pixels).latent_dist
                # The posterior mode removes VAE sampling noise from the reward.
                latents = posterior.mode() * self.vae.config.scaling_factor
            del pixels, posterior
            latents = latents.to(self.transformer_device, dtype=self.dtype)
            batch_size = latents.shape[0]
            prompt_embeds = self.prompt_embeds(request.get("prompt", ""), batch_size)
            batch_losses = torch.zeros(batch_size, device=self.transformer_device, dtype=torch.float32)
            for noise_index, timestep_value in enumerate(timesteps):
                seed_index = noise_index - noise_index % 2 if antithetic_noise else noise_index
                generator = torch.Generator(device=self.transformer_device).manual_seed(seed + seed_index)
                shared_noise = torch.randn(
                    (1,) + tuple(latents.shape[1:]),
                    generator=generator,
                    device=self.transformer_device,
                    dtype=self.dtype,
                )
                if antithetic_noise and noise_index % 2:
                    shared_noise = -shared_noise
                noise = shared_noise.expand_as(latents)
                timestep = torch.full((batch_size,), timestep_value, device=self.transformer_device, dtype=torch.long)
                noisy_latents = self.scheduler.add_noise(latents, noise, timestep)
                prediction_type = self.scheduler.config.prediction_type
                if prediction_type == "v_prediction":
                    target = self.scheduler.get_velocity(latents, noise, timestep)
                elif prediction_type == "epsilon":
                    target = noise
                elif prediction_type == "sample":
                    target = latents
                else:
                    raise ValueError(f"Unsupported native video prediction type: {prediction_type}")
                with torch.inference_mode():
                    prediction = self.transformer(
                        hidden_states=noisy_latents.permute(0, 2, 1, 3, 4),
                        encoder_hidden_states=prompt_embeds,
                        timestep=timestep,
                        return_dict=False,
                    )[0].permute(0, 2, 1, 3, 4)
                per_video = (prediction.float() - target.float()).pow(2).flatten(1).mean(1)
                batch_losses += per_video
            losses.append((batch_losses / len(timesteps)).cpu())
            del latents, prompt_embeds, batch_losses
        output = torch.cat(losses).numpy().astype(np.float32, copy=False)
        np.save(request["output_path"], output, allow_pickle=False)
    def score_conditioned(self, request):
        antithetic_noise = self._antithetic_noise(request)
        video = np.load(request["input_path"], mmap_mode="r", allow_pickle=False)
        video, preprocessing = self.preprocess(
            video,
            int(request["input_frames"]),
            int(request["input_height"]),
            int(request["input_width"]),
            bool(request.get("preserve_temporal_samples",False)),
            return_metadata=True,
        )
        prompts = list(request["prompts"])
        reference_prompts = request.get("reference_prompts")
        if len(prompts) != video.shape[0]:
            raise ValueError(f"Expected {video.shape[0]} prompts, got {len(prompts)}")
        if reference_prompts is not None:
            reference_prompts = list(reference_prompts)
            if len(reference_prompts) != video.shape[0]:
                raise ValueError(
                    f"Expected {video.shape[0]} reference prompts, got {len(reference_prompts)}"
                )

        micro_batch = max(1, int(request.get("micro_batch_size", 1)))
        noise_samples = max(1, int(request.get("num_noise_samples", 1)))
        seed, timestep_seed = self._request_probe_seeds(request)
        timesteps = self._timesteps(noise_samples, timestep_seed, request.get("timesteps"))
        if getattr(self,"sequential_text_offload",False):
            self._ensure_prompt_cache(prompts + ([] if reference_prompts is None else reference_prompts))
        self.last_score_metadata = self.scoring_metadata(request,preprocessing,timesteps)
        losses = []
        reference_losses = [] if reference_prompts is not None else None

        for start in range(0, video.shape[0], micro_batch):
            pixels = video[start : start + micro_batch].to(self.vae_device, dtype=self.dtype)
            with torch.inference_mode():
                posterior = self.vae.encode(pixels).latent_dist
                latents = posterior.mode() * self.vae.config.scaling_factor
            del pixels, posterior
            latents = latents.to(self.transformer_device, dtype=self.dtype)
            batch_size = latents.shape[0]
            stop = start + batch_size
            prompt_embeds = self.prompt_batch_embeds(prompts[start:stop])
            reference_embeds = (
                self.prompt_batch_embeds(reference_prompts[start:stop])
                if reference_prompts is not None
                else None
            )
            batch_losses = torch.zeros(batch_size, device=self.transformer_device, dtype=torch.float32)
            batch_reference_losses = (
                torch.zeros_like(batch_losses) if reference_embeds is not None else None
            )

            for noise_index, timestep_value in enumerate(timesteps):
                seed_index = noise_index - noise_index % 2 if antithetic_noise else noise_index
                generator = torch.Generator(device=self.transformer_device).manual_seed(
                    seed + seed_index
                )
                shared_noise = torch.randn(
                    (1,) + tuple(latents.shape[1:]),
                    generator=generator,
                    device=self.transformer_device,
                    dtype=self.dtype,
                )
                if antithetic_noise and noise_index % 2:
                    shared_noise = -shared_noise
                noise = shared_noise.expand_as(latents)
                timestep = torch.full(
                    (batch_size,),
                    timestep_value,
                    device=self.transformer_device,
                    dtype=torch.long,
                )
                noisy_latents = self.scheduler.add_noise(latents, noise, timestep)
                prediction_type = self.scheduler.config.prediction_type
                if prediction_type == "v_prediction":
                    target = self.scheduler.get_velocity(latents, noise, timestep)
                elif prediction_type == "epsilon":
                    target = noise
                elif prediction_type == "sample":
                    target = latents
                else:
                    raise ValueError(f"Unsupported native video prediction type: {prediction_type}")
                hidden_states = noisy_latents.permute(0, 2, 1, 3, 4)

                def _loss_for(encoder_hidden_states):
                    with torch.inference_mode():
                        prediction = self.transformer(
                            hidden_states=hidden_states,
                            encoder_hidden_states=encoder_hidden_states,
                            timestep=timestep,
                            return_dict=False,
                        )[0].permute(0, 2, 1, 3, 4)
                    return (prediction.float() - target.float()).pow(2).flatten(1).mean(1)

                batch_losses += _loss_for(prompt_embeds)
                if reference_embeds is not None:
                    batch_reference_losses += _loss_for(reference_embeds)

            losses.append((batch_losses / len(timesteps)).cpu())
            if reference_losses is not None:
                reference_losses.append((batch_reference_losses / len(timesteps)).cpu())
            del latents, prompt_embeds, reference_embeds, batch_losses

        output = torch.cat(losses).numpy().astype(np.float32, copy=False)
        np.save(request["output_path"], output, allow_pickle=False)
        if reference_losses is not None:
            reference_output = torch.cat(reference_losses).numpy().astype(np.float32, copy=False)
            np.save(request["reference_output_path"], reference_output, allow_pickle=False)


def main():
    ensure_uuid_cuda_device_count()
    try:
        scorer = CogVideoScorer(parse_args())
        emit({"status": "ready"})
    except Exception:
        traceback.print_exc(file=sys.stderr)
        emit({"status": "error", "error": traceback.format_exc()})
        return 1
    for line in sys.stdin:
        try:
            request = json.loads(line)
            if request.get("command") == "close":
                emit({"status": "closed"})
                return 0
            command = request.get("command")
            if command == "warm_prompts":
                scorer.last_score_metadata = scorer.warm_prompts(request)
            elif command == "score":
                scorer.score(request)
            elif command == "score_conditioned":
                scorer.score_conditioned(request)
            else:
                raise ValueError(f"Unknown command: {command}")
            emit({"status": "ok", "metadata": scorer.last_score_metadata})
        except Exception:
            traceback.print_exc(file=sys.stderr)
            emit({"status": "error", "error": traceback.format_exc()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
