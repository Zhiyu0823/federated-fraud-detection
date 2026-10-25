"""
Differential-privacy extension experiment (DP_EPSILON set): each bank clips
and noises its model update before sending it (Gaussian mechanism).

Privacy unit - stated plainly because it decides what epsilon means:
BANK-LEVEL. The guarantee covers any change to one bank's whole training
partition, per release of its update, composed over all rounds. It is NOT
record-level (single-transaction) DP, which would need per-example gradient
clipping (DP-SGD); sklearn's SGD offers no per-example hook, so that stays
future work.

  update      delta = w_local - w_global, clipped to L2 norm DP_CLIP_NORM (C)
  sensitivity 2C (replacing a bank's data moves the clipped delta at most 2C)
  noise       N(0, (z * 2C)^2) per coordinate, added by the bank itself
  accounting  Renyi DP of the Gaussian mechanism, alpha / (2 z^2) per round,
              composed over NUM_ROUNDS rounds (every bank takes part every
              round, no subsampling), converted to (epsilon, delta) with
              epsilon = min_alpha [rounds * alpha / (2 z^2) + log(1/delta) / (alpha - 1)]

Selecting the round and threshold on the evaluator's validation set is
post-processing of the released model and costs no privacy. The noise is
drawn from a seeded generator so runs are reproducible; a deployment would
use an unpredictable source.
"""

import numpy as np

_ALPHAS = np.concatenate([np.linspace(1.01, 10, 400), np.linspace(10, 5000, 10000)])


def epsilon_for(noise_multiplier, rounds, delta):
    """(epsilon, delta)-DP of `rounds` Gaussian releases with multiplier z."""
    rdp = rounds * _ALPHAS / (2 * noise_multiplier ** 2)
    return float(np.min(rdp + np.log(1 / delta) / (_ALPHAS - 1)))


def noise_multiplier_for(epsilon, rounds, delta):
    """Smallest z whose composed guarantee is at most `epsilon` (bisection on a log scale)."""
    low, high = 1e-4, 1e4
    for _ in range(200):
        mid = (low * high) ** 0.5
        if epsilon_for(mid, rounds, delta) > epsilon:
            low = mid
        else:
            high = mid
    return high


def privatize_update(parameters, global_parameters, clip_norm, noise_multiplier, rng):
    """Clip the bank's update to clip_norm and add the calibrated Gaussian noise."""
    deltas = [np.asarray(p, dtype=np.float64) - np.asarray(g, dtype=np.float64)
              for p, g in zip(parameters, global_parameters)]
    norm = float(np.sqrt(sum((d ** 2).sum() for d in deltas)))
    scale = min(1.0, clip_norm / norm) if norm > 0 else 1.0
    sigma = noise_multiplier * 2 * clip_norm
    noised = [np.asarray(g, dtype=np.float64) + d * scale + rng.normal(0.0, sigma, size=d.shape)
              for g, d in zip(global_parameters, deltas)]
    return [n.astype(np.asarray(p).dtype) for n, p in zip(noised, parameters)], norm


def validation_limit(clip_norm, noise_multiplier, dimension):
    """Payload size bound for noised updates: C plus four standard deviations of the noise norm."""
    return clip_norm + 4 * noise_multiplier * 2 * clip_norm * np.sqrt(dimension)
