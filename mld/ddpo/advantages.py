"""NumPy-only trajectory advantages and grouped-rollout identity checks."""
from numbers import Integral

import numpy as np


def grouped_rollout_batches(data_iter, sample_batches_per_epoch, rollouts_per_prompt=1):
    """Repeat each *condition instance*, not every occurrence of its text.

    The returned plan entries are (CPU batch, condition IDs, replica index).
    Sampling the same batch again must create a fresh independent motion draw.
    IDs remain stable before trajectory shuffling and never deduplicate text.
    """
    for name, value in (("sample_batches_per_epoch", sample_batches_per_epoch),
                        ("rollouts_per_prompt", rollouts_per_prompt)):
        if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
            raise ValueError(name + " must be a positive integer")
    if sample_batches_per_epoch % rollouts_per_prompt:
        raise ValueError("sample_batches_per_epoch must be divisible by rollouts_per_prompt")
    plan = []
    next_id = 0
    for _ in range(sample_batches_per_epoch // rollouts_per_prompt):
        batch = next(data_iter)
        size = len(batch["text"])
        if size < 1:
            raise ValueError("Grouped rollout cannot use an empty condition batch")
        group_ids = tuple(range(next_id, next_id + size))
        next_id += size
        for replica in range(rollouts_per_prompt):
            plan.append((batch, group_ids, replica))
    return plan


def validate_group_conditions(group_ids, condition_keys=None, expected_group_size=None):
    """Return index lists; reject changed text/length within a condition ID."""
    if expected_group_size is not None and (isinstance(expected_group_size, bool) or
            not isinstance(expected_group_size, Integral) or expected_group_size < 1):
        raise ValueError("expected_group_size must be a positive integer")
    if condition_keys is not None and len(condition_keys) != len(group_ids):
        raise ValueError("condition_keys must align with trajectory group IDs")
    groups = {}
    for index, group_id in enumerate(group_ids):
        try:
            groups.setdefault(group_id, []).append(index)
        except TypeError as error:
            raise ValueError("Condition group IDs must be hashable") from error
    for group_id, indices in groups.items():
        if expected_group_size is not None and len(indices) != expected_group_size:
            raise ValueError("Condition group {!r} has {} trajectories, expected {}".format(
                group_id, len(indices), expected_group_size))
        if condition_keys is not None:
            first = condition_keys[indices[0]]
            if any(condition_keys[index] != first for index in indices[1:]):
                raise ValueError("Condition group {!r} changed text or length".format(group_id))
    return groups


def estimate_advantages(rewards, estimator="global", group_ids=None,
                        condition_keys=None, expected_group_size=None, epsilon=1e-8):
    """Global standardization or prompt RLOO with ONE rollout-wide scale.

    RLOO subtracts the mean reward of the *other* independently drawn motions
    in the exact same condition group.  Its residuals share a single global
    standard deviation.  No per-group variance division is performed, so the
    relative magnitudes of within-condition reward differences are retained.
    Global mode preserves NumPy's original floating dtype/mean/std behavior.
    """
    values = np.asarray(rewards)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("Need at least two scalar trajectory rewards")
    if not np.issubdtype(values.dtype, np.floating):
        if not np.issubdtype(values.dtype, np.integer) or np.issubdtype(values.dtype, np.bool_):
            raise ValueError("Rewards must be numeric scalars")
        values = values.astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("Rewards must be finite")
    if not isinstance(epsilon, (int, float)) or isinstance(epsilon, bool) or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be positive and finite")
    if estimator not in ("global", "prompt_rloo"):
        raise ValueError("Unknown advantage estimator: " + str(estimator))
    groups = None
    if group_ids is not None:
        if len(group_ids) != len(values):
            raise ValueError("group_ids must align with trajectory rewards")
        groups = validate_group_conditions(group_ids, condition_keys, expected_group_size)
    elif condition_keys is not None or expected_group_size is not None:
        raise ValueError("Group validation needs group_ids")
    if estimator == "global":
        return (values - values.mean()) / (values.std() + epsilon)
    if groups is None or any(len(indices) < 2 for indices in groups.values()):
        raise ValueError("prompt_rloo requires at least two trajectories per condition group")
    residuals = np.empty_like(values)
    for indices in groups.values():
        group = values[indices]
        # Equivalent to r_i - sum_{j != i}(r_j)/(K-1), without cancellation
        # between K*r_i and the total reward when all rewards have a large mean.
        residuals[indices] = (group - group.mean()) * (len(indices) / (len(indices) - 1))
    return residuals / (residuals.std() + epsilon)
