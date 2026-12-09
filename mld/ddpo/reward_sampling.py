"""Replayable video-reward probe seeds and their checkpoint contract.

The ``*_sha256_v1`` protocols hash canonical UTF-8 JSON (sorted keys, compact
separators), take the first eight SHA256 bytes in big-endian order, and clear
the sign bit.  This definition must remain unchanged for checkpoint replay.
No Python hash, process identity, clock, or global random generator is used.
"""

import hashlib
import json
from collections.abc import Mapping
from numbers import Integral


_MAX_SEED = (1 << 63) - 1
_MODES = frozenset(("fixed", "per_round_sha256_v1", "per_trajectory_sha256_v1"))


def _mode(value):
    if not isinstance(value, str):
        raise TypeError("video probe seed mode must be a string")
    if value not in _MODES:
        raise ValueError("Unsupported video probe seed mode: {!r}".format(value))
    return value


def _integer(name, value, minimum=0, maximum=None):
    # bool is an Integral, but accepting True as an epoch/seed hides mistakes.
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise TypeError("{} must be an integer, not {}".format(name, type(value).__name__))
    value = int(value)
    if value < minimum or (maximum is not None and value > maximum):
        limit = "{}..{}".format(minimum, maximum) if maximum is not None else ">={}".format(minimum)
        raise ValueError("{} must be in {}".format(name, limit))
    return value


def derive_video_probe_seeds(mode, base_seed, epoch, batch_index, trajectory_index):
    """Return request-local ``noise_seed`` and ``timestep_seed`` integers.

    Round mode keys only on ``base_seed`` and the zero-based ``epoch``.  Batch
    and trajectory indices remain validated audit context, but do not affect
    either seed.  Trajectory mode additionally keys on both indices.  Distinct
    domains separate noise from timestep draws in both SHA256 modes.

    Fixed mode is defined for convenience; legacy callers should omit request
    overrides entirely in that mode.  Inputs are nonnegative integers, and the
    base seed must fit the same portable nonnegative 63-bit range as outputs.
    """
    mode = _mode(mode)
    base_seed = _integer("base_seed", base_seed, maximum=_MAX_SEED)
    epoch = _integer("epoch", epoch)
    batch_index = _integer("batch_index", batch_index)
    trajectory_index = _integer("trajectory_index", trajectory_index)
    if mode == "fixed":
        return {"noise_seed": base_seed, "timestep_seed": base_seed}

    context = {"protocol": mode, "base_seed": base_seed, "epoch": epoch}
    if mode == "per_trajectory_sha256_v1":
        context.update(batch_index=batch_index, trajectory_index=trajectory_index)

    result = {}
    for key, domain in (("noise_seed", "video_noise"), ("timestep_seed", "video_timestep")):
        payload = dict(context, domain=domain)
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        result[key] = int.from_bytes(hashlib.sha256(encoded).digest()[:8], "big") & _MAX_SEED
    return result


def reward_sampling_contract(kwargs):
    """Extract a validated, JSON-compatible video sampling contract.

    Extra reward kwargs are ignored.  Explicit timestep order and duplicates
    are preserved: both affect which noise realization scores which timestep.
    An empty grid is normalized to None, matching the worker's uniform-timestep
    branch.  Upper timestep bounds belong to the loaded native scheduler.
    """
    if not isinstance(kwargs, Mapping):
        raise TypeError("reward kwargs must be a mapping")
    mode = _mode(kwargs.get("video_probe_seed_mode", "fixed"))
    seed = _integer("seed", kwargs.get("seed", 0), maximum=_MAX_SEED)
    count = _integer("num_noise_samples", kwargs.get("num_noise_samples", 1), minimum=1)
    timesteps = kwargs.get("timesteps")
    if timesteps is not None:
        if not isinstance(timesteps, (list, tuple)):
            raise TypeError("timesteps must be a list, tuple, or None")
        timesteps = [_integer("timesteps[{}]".format(index), value)
                     for index, value in enumerate(timesteps)] or None
    return {"mode": mode, "seed": seed, "timesteps": timesteps, "num_noise_samples": count}
