"""Persistent cross-environment client for CogVideoX denoising rewards."""

import atexit
import json
import os
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import torch


DEFAULT_COGVIDEO_PYTHON = os.environ.get("COGVIDEO_PYTHON", "python")
DEFAULT_COGVIDEO_MODEL = os.environ.get(
    "COGVIDEO_MODEL_PATH", "deps/CogVideoX-2b"
)


class CogVideoPriorClient:
    """Keep CogVideoX loaded in a worker and exchange batches through .npy files.

    MLD and CogVideoX require incompatible diffusers versions. A persistent worker
    avoids importing both in one process and, unlike ``conda run`` per reward,
    loads the 2B prior only once.
    """

    def __init__(
        self,
        python: str = DEFAULT_COGVIDEO_PYTHON,
        model_path: str = DEFAULT_COGVIDEO_MODEL,
        worker_script: Optional[str] = None,
        cuda_visible_devices: Optional[str] = None,
        vae_device: str = "cuda:0",
        transformer_device: str = "cuda:1",
        text_device: Optional[str] = None,
        dtype: str = "float16",
        prompt: str = "",
        num_noise_samples: int = 1,
        seed: int = 0,
        timesteps: Optional[list] = None,
        micro_batch_size: int = 1,
        input_frames: int = 49,
        input_height: int = 480,
        input_width: int = 720,
        preserve_temporal_samples: bool = False,
        sequential_text_offload: bool = False,
        antithetic_noise: bool = False,
        lora_path: Optional[str] = None,
    ):
        root = Path(__file__).resolve().parents[2]
        self.python = python
        self.worker_script = worker_script or str(root / "scripts" / "cogvideo_prior_worker.py")
        self.model_path = model_path
        self.lora_path = str(lora_path) if lora_path else None
        self.cuda_visible_devices = cuda_visible_devices
        self.vae_device = vae_device
        self.transformer_device = transformer_device
        self.text_device = text_device or vae_device
        self.dtype = dtype
        self.sequential_text_offload = bool(sequential_text_offload)
        if self.sequential_text_offload:
            text_device = torch.device(self.text_device)
            transformer_device = torch.device(self.transformer_device)
            if (text_device.type != "cuda" or transformer_device.type != "cuda" or
                    (text_device.index or 0) != (transformer_device.index or 0)):
                raise ValueError("sequential_text_offload requires text_device and transformer_device on the same CUDA device")
            if self.dtype not in ("float16", "bfloat16"):
                raise ValueError("sequential_text_offload requires float16 or bfloat16")
        self.prompt = prompt
        self.num_noise_samples = int(num_noise_samples)
        self.seed = int(seed)
        self.timesteps = timesteps
        self.antithetic_noise = bool(antithetic_noise)
        if self.antithetic_noise:
            if not self.timesteps:
                raise ValueError("antithetic_noise requires an explicit nonempty timesteps grid")
            if self.num_noise_samples <= 0 or self.num_noise_samples % 2:
                raise ValueError("antithetic_noise requires positive even num_noise_samples")
        self.micro_batch_size = int(micro_batch_size)
        self.input_frames = int(input_frames)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.preserve_temporal_samples = bool(preserve_temporal_samples or input_frames < 0)
        self._process = None
        self._tmpdir = None
        atexit.register(self.close)

    def _start(self):
        if self._process is not None and self._process.poll() is None:
            return
        if not os.path.isfile(self.python):
            raise FileNotFoundError(f"CogVideo Python not found: {self.python}")
        if not os.path.isfile(self.worker_script):
            raise FileNotFoundError(f"CogVideo worker not found: {self.worker_script}")
        if not os.path.isdir(self.model_path):
            raise FileNotFoundError(f"CogVideo model not found: {self.model_path}")

        self._tmpdir = tempfile.TemporaryDirectory(prefix="mld_cogvideo_prior_")
        command = [
            self.python,
            "-u",
            self.worker_script,
            "--model-path",
            self.model_path,
            "--vae-device",
            self.vae_device,
            "--transformer-device",
            self.transformer_device,
            "--text-device",
            self.text_device,
            "--dtype",
            self.dtype,
        ]
        if self.sequential_text_offload:
            command.append("--sequential-text-offload")
        if self.lora_path:
            command.extend(["--lora_path", self.lora_path])
        env = os.environ.copy()
        # Honor the caller's user-site isolation in the separate video runtime.
        # Optional MLD-only rasterizer packages must not enter the modern prior
        # environment (in particular, its different NumPy/Numba versions).
        env.pop("PYTHONPATH", None)
        if self.cuda_visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.cuda_visible_devices)
        self._process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        ready = self._read_response()
        if ready.get("status") != "ready":
            self.close()
            raise RuntimeError(f"CogVideo worker failed to start: {ready}")

    def _read_response(self) -> Dict[str, Any]:
        if self._process is None or self._process.stdout is None:
            raise RuntimeError("CogVideo worker is not running")
        line = self._process.stdout.readline()
        if not line:
            code = self._process.poll()
            raise RuntimeError(f"CogVideo worker exited unexpectedly (code={code})")
        response = json.loads(line)
        if response.get("status") == "error":
            raise RuntimeError(response.get("error", "unknown CogVideo worker error"))
        return response

    def warm_prompts(self, prompts, reference_prompts=""):
        """Cache an entire rollout's transformed prompts before video scoring.

        ``reference_prompts`` defaults to the native unconditional empty prompt,
        independently of the motion policy's CFG setting. One worker request
        preloads all missing embeddings in a single sequential-offload cycle.
        This synchronous client must not be shared by concurrent callers.
        """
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
        self._start()
        request = {"command": "warm_prompts", "prompts": prompts,
                   "reference_prompts": reference_prompts}
        self._process.stdin.write(json.dumps(request) + "\n")
        self._process.stdin.flush()
        response = self._read_response()
        if response.get("status") != "ok":
            raise RuntimeError(f"Unexpected CogVideo warmup response: {response}")
        metadata = response.get("metadata", {})
        if not isinstance(metadata, dict):
            raise RuntimeError("CogVideo warmup response has invalid metadata")
        self.last_warm_metadata = metadata
        return metadata

    def score(self, video: torch.Tensor, noise_seed=None, timestep_seed=None) -> torch.Tensor:
        """Score with optional request-local seeds; defaults retain legacy probes.

        If timestep_seed is omitted, the worker uses the effective noise seed.
        No client state or global RNG is changed by either override.
        """
        self._start()
        request_id = uuid.uuid4().hex
        input_path = os.path.join(self._tmpdir.name, request_id + "_video.npy")
        output_path = os.path.join(self._tmpdir.name, request_id + "_loss.npy")
        array = video.detach().float().cpu().numpy()
        np.save(input_path, array, allow_pickle=False)
        request = {
            "command": "score",
            "input_path": input_path,
            "output_path": output_path,
            "prompt": self.prompt,
            "num_noise_samples": self.num_noise_samples,
            "antithetic_noise": self.antithetic_noise,
            "seed": self.seed if noise_seed is None else int(noise_seed),
            "timesteps": self.timesteps,
            "micro_batch_size": self.micro_batch_size,
            "input_frames": self.input_frames,
            "input_height": self.input_height,
            "input_width": self.input_width,
            "preserve_temporal_samples": self.preserve_temporal_samples,
        }
        if timestep_seed is not None:
            request["timestep_seed"] = int(timestep_seed)
        try:
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
            response = self._read_response()
            if response.get("status") != "ok":
                raise RuntimeError(f"Unexpected CogVideo response: {response}")
            self.last_score_metadata = response.get("metadata", {})
            losses = np.load(output_path, allow_pickle=False).copy()
        finally:
            for path in (input_path, output_path):
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass
        return torch.as_tensor(losses, device=video.device, dtype=torch.float32)
    @staticmethod
    def _normalize_prompts(prompts, batch_size, name):
        if isinstance(prompts, str):
            prompts = [prompts] * batch_size
        else:
            prompts = list(prompts)
        if len(prompts) != batch_size:
            raise ValueError(f"{name} must contain {batch_size} prompts, got {len(prompts)}")
        return [str(prompt) for prompt in prompts]

    def score_with_prompts(self, video, prompts, reference_prompts=None,
                           noise_seed=None, timestep_seed=None):
        """Return paired losses sharing one latent, timestep and noise realization.

        Seed overrides are request-local; omitted timestep_seed falls back to the
        effective noise seed. Omitting both preserves the legacy seed sequence.
        """
        self._start()
        batch_size = int(video.shape[0])
        prompts = self._normalize_prompts(prompts, batch_size, "prompts")
        if reference_prompts is not None:
            reference_prompts = self._normalize_prompts(
                reference_prompts, batch_size, "reference_prompts"
            )

        request_id = uuid.uuid4().hex
        input_path = os.path.join(self._tmpdir.name, request_id + "_video.npy")
        output_path = os.path.join(self._tmpdir.name, request_id + "_loss.npy")
        reference_path = (
            os.path.join(self._tmpdir.name, request_id + "_reference_loss.npy")
            if reference_prompts is not None
            else None
        )
        np.save(input_path, video.detach().float().cpu().numpy(), allow_pickle=False)
        request = {
            "command": "score_conditioned",
            "input_path": input_path,
            "output_path": output_path,
            "reference_output_path": reference_path,
            "prompts": prompts,
            "reference_prompts": reference_prompts,
            "num_noise_samples": self.num_noise_samples,
            "antithetic_noise": self.antithetic_noise,
            "seed": self.seed if noise_seed is None else int(noise_seed),
            "timesteps": self.timesteps,
            "micro_batch_size": self.micro_batch_size,
            "input_frames": self.input_frames,
            "input_height": self.input_height,
            "input_width": self.input_width,
            "preserve_temporal_samples": self.preserve_temporal_samples,
        }
        if timestep_seed is not None:
            request["timestep_seed"] = int(timestep_seed)
        paths = [input_path, output_path]
        if reference_path is not None:
            paths.append(reference_path)
        try:
            self._process.stdin.write(json.dumps(request) + "\n")
            self._process.stdin.flush()
            response = self._read_response()
            if response.get("status") != "ok":
                raise RuntimeError(f"Unexpected CogVideo response: {response}")
            self.last_score_metadata = response.get("metadata", {})
            losses = np.load(output_path, allow_pickle=False).copy()
            reference_losses = (
                np.load(reference_path, allow_pickle=False).copy()
                if reference_path is not None
                else None
            )
        finally:
            for path in paths:
                try:
                    os.remove(path)
                except FileNotFoundError:
                    pass

        losses = torch.as_tensor(losses, device=video.device, dtype=torch.float32)
        if reference_losses is None:
            return losses
        reference_losses = torch.as_tensor(
            reference_losses, device=video.device, dtype=torch.float32
        )
        return losses, reference_losses

    def close(self):
        process, self._process = self._process, None
        if process is not None and process.poll() is None:
            try:
                process.stdin.write(json.dumps({"command": "close"}) + "\n")
                process.stdin.flush()
                process.wait(timeout=10)
            except Exception:
                process.terminate()
        if self._tmpdir is not None:
            self._tmpdir.cleanup()
            self._tmpdir = None
