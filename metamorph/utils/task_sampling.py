"""Robot-task pair sampling policies for on-policy RoboSuite training."""

from __future__ import annotations

from typing import Mapping

import numpy as np


ADAPTIVE_STRATEGIES = {
    "balanced_replay_buffer",
    "episode_length_balanced",
    "success_deficit",
}


def _uniform(pair_count: int) -> np.ndarray:
    if pair_count <= 0:
        raise ValueError("pair_count must be positive")
    return np.full(pair_count, 1.0 / pair_count, dtype=np.float64)


def _mix_and_normalize(
    weights: np.ndarray,
    uniform_mix: float,
    max_weight_ratio: float,
) -> np.ndarray:
    if not 0.0 <= uniform_mix <= 1.0:
        raise ValueError("uniform_mix must be in [0, 1]")
    if max_weight_ratio < 1.0:
        raise ValueError("max_weight_ratio must be at least 1")
    if not np.all(np.isfinite(weights)) or np.any(weights <= 0.0):
        raise ValueError(f"sampling weights must be finite and positive: {weights}")

    smallest = float(np.min(weights))
    capped = np.minimum(weights, smallest * max_weight_ratio)
    adaptive = capped / np.sum(capped)
    uniform = _uniform(len(weights))
    probabilities = (1.0 - uniform_mix) * adaptive + uniform_mix * uniform
    return probabilities / np.sum(probabilities)


def compute_pair_probabilities(
    strategy: str,
    pair_count: int,
    meters_by_index: Mapping[int, object],
    *,
    horizon: int,
    probability_exponent: float,
    warmup_episodes_per_pair: int,
    uniform_mix: float,
    success_epsilon: float,
    max_weight_ratio: float,
) -> tuple[np.ndarray, dict]:
    """Return episode-start probabilities and auditable diagnostics."""

    if strategy == "uniform_random_strategy":
        return _uniform(pair_count), {"reason": "uniform"}
    if strategy not in ADAPTIVE_STRATEGIES:
        raise ValueError(f"Unknown task sampling strategy: {strategy!r}")
    if probability_exponent < 0.0:
        raise ValueError("probability_exponent must be non-negative")
    if warmup_episodes_per_pair < 0:
        raise ValueError("warmup_episodes_per_pair must be non-negative")

    episode_counts = np.array(
        [getattr(meters_by_index.get(index), "ep_count", 0) for index in range(pair_count)],
        dtype=np.int64,
    )
    if np.any(episode_counts < warmup_episodes_per_pair):
        return _uniform(pair_count), {
            "reason": "warmup",
            "episode_counts": episode_counts.tolist(),
        }

    if strategy in ("balanced_replay_buffer", "episode_length_balanced"):
        episode_lengths = []
        for index in range(pair_count):
            meter = meters_by_index[index]
            ema = float(getattr(meter, "ep_len_ema", -1.0))
            if not np.isfinite(ema) or ema <= 0.0:
                recent = list(getattr(meter, "ep_len", []))
                ema = float(np.mean(recent)) if recent else float(horizon)
            episode_lengths.append(max(ema, 1.0))
        episode_lengths = np.asarray(episode_lengths, dtype=np.float64)
        raw_weights = np.power(float(horizon) / episode_lengths, probability_exponent)
        diagnostics = {
            "reason": "inverse_episode_length",
            "episode_counts": episode_counts.tolist(),
            "episode_length_ema": episode_lengths.tolist(),
            "raw_weights": raw_weights.tolist(),
        }
    else:
        if success_epsilon <= 0.0:
            raise ValueError("success_epsilon must be positive")
        success_ema = np.asarray(
            [float(getattr(meters_by_index[index], "success_ema")) for index in range(pair_count)],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(success_ema)):
            return _uniform(pair_count), {
                "reason": "missing_success_ema",
                "episode_counts": episode_counts.tolist(),
            }
        success_ema = np.clip(success_ema, 0.0, 1.0)
        raw_weights = np.power(success_epsilon + 1.0 - success_ema, probability_exponent)
        diagnostics = {
            "reason": "success_deficit",
            "episode_counts": episode_counts.tolist(),
            "success_ema": success_ema.tolist(),
            "raw_weights": raw_weights.tolist(),
        }

    probabilities = _mix_and_normalize(
        raw_weights,
        uniform_mix=uniform_mix,
        max_weight_ratio=max_weight_ratio,
    )
    diagnostics["probabilities"] = probabilities.tolist()
    return probabilities, diagnostics


def validate_sampling_state(state: dict, expected_pair_count: int) -> np.ndarray:
    """Validate a sampling-state file before a worker consumes it."""

    if not isinstance(state, dict):
        raise ValueError("sampling state must be a mapping")
    probabilities = np.asarray(state.get("probabilities"), dtype=np.float64)
    if probabilities.shape != (expected_pair_count,):
        raise ValueError(
            f"expected {expected_pair_count} probabilities, got {probabilities.shape}"
        )
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0.0):
        raise ValueError("sampling probabilities must be finite and non-negative")
    total = float(np.sum(probabilities))
    if not np.isclose(total, 1.0, atol=1e-8):
        raise ValueError(f"sampling probabilities sum to {total}, expected 1")
    return probabilities
