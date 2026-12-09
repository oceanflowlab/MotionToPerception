"""Narrow process-local compatibility for UUID visibility in legacy PyTorch.

PyTorch 1.13 parses CUDA_VISIBLE_DEVICES as integer ordinals in its NVML count
path, so a valid GPU UUID can report zero despite a working CUDA runtime.
Only a verified UUID/public-zero/native-positive discrepancy enables fallback.
Nothing in the environment or installed torch package is modified.

Reference: https://github.com/pytorch/pytorch/blob/v1.13.1/torch/cuda/__init__.py
"""
import os
import re
import threading

_UUID = re.compile(r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\Z")
_PATCH_LOCK = threading.Lock()


def ensure_uuid_cuda_device_count(torch_module=None, environ=None):
    """Use torch's native fallback only for the diagnosed legacy NVML bug.

    Return an auditable result dictionary. Invalid UUIDs, numerical visibility,
    CPU builds, native CUDA count zero and already-correct counts are unchanged.
    The optional arguments permit hardware-free regression tests.
    """
    env = os.environ if environ is None else environ
    visibility = env.get("CUDA_VISIBLE_DEVICES", "")
    identifiers = [value.strip() for value in visibility.split(",")]
    result = {"applied": False, "cuda_visible_devices": visibility}
    if not identifiers or not all(_UUID.fullmatch(value) for value in identifiers) or len(set(identifiers)) != len(identifiers):
        return {**result, "reason": "visibility_is_not_distinct_full_gpu_uuids"}
    if torch_module is None:
        import torch as torch_module
    cuda = getattr(torch_module, "cuda", None)
    native = getattr(getattr(torch_module, "_C", None), "_cuda_getDeviceCount", None)
    nvml = getattr(cuda, "_device_count_nvml", None)
    public = getattr(cuda, "device_count", None)
    if not all(callable(value) for value in (native, nvml, public)):
        return {**result, "reason": "count_helpers_unavailable"}
    def clear_count_cache():
        clear = getattr(public, "cache_clear", None)
        if callable(clear):
            clear()
        if getattr(cuda, "_cached_device_count", None) is not None:
            cuda._cached_device_count = None

    with _PATCH_LOCK:
        # Discard public counts cached before the caller selected UUIDs. This
        # cannot reset an already initialized native CUDA runtime.
        clear_count_cache()
        native_count = int(native())
        result["native_count"] = native_count
        if native_count > len(identifiers):
            raise RuntimeError(
                f"Native CUDA exposes {native_count} devices but CUDA_VISIBLE_DEVICES selects {len(identifiers)} UUID(s). "
                "CUDA was initialized before visibility was configured. Set CUDA_VISIBLE_DEVICES before starting Python and restart the process."
            )
        public_count = int(public())
        result["public_count_before"] = public_count
        if public_count != 0:
            return {**result, "reason": "public_count_already_available"}
        if native_count <= 0:
            return {**result, "reason": "native_cuda_has_no_visible_device"}

        def native_fallback(*args, **kwargs):
            # Negative NVML count is torch's own signal to query CUDA instead.
            return -1
        native_fallback._motionrl_uuid_count_fallback = True
        cuda._device_count_nvml = native_fallback
        # 1.13 device_count is lru_cached, and may already contain the false zero
        # from Lightning's imports. Newer versions can cache in this attribute.
        clear_count_cache()
        after = int(public())
        if after != native_count:
            # Do not leave an unverified workaround active on another torch API.
            cuda._device_count_nvml = nvml
            clear_count_cache()
            raise RuntimeError(f"UUID CUDA count fallback did not restore native count: {after} != {native_count}")
        return {**result, "applied": True, "public_count_after": after,
                "reason": "legacy_uuid_nvml_zero_replaced_by_native_cuda_fallback"}
