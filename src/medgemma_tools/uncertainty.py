"""What a tool says about its own certainty, from the sampled passes of a network. numpy only.

samples = the probabilities of S passes through the network. A Bayesian network gives a different answer at every pass
(new weights drawn from its posterior, dropout left on, another member of an ensemble); a deterministic network has
S = 1, and then it has no interval and no model uncertainty: those fields are None, never 0.

For ONE yes/no finding, with p the mean of the samples:
    entropy              H(p) in bits: 1 at p = 0.5, 0 at p = 0 and 1. It is a function of p alone, so it ranks the cases
                         exactly as |p - 0.5| does. A deterministic network has it too.
    low, high            the central `level` interval of the samples
    model_uncertainty    H(p) - mean of H(sample), in bits: the part of the entropy that comes from not knowing the
                         weights (the mutual information between the finding and the weights)
    variance             of the samples around their mean: how far the passes scatter
Only the last three need a Bayesian network.
"""
import numpy as np


def entropy(p):
    """H(p) in bits of a yes/no finding"""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-12, 1 - 1e-12)
    return -(p * np.log2(p) + (1 - p) * np.log2(1 - p))


def variance(samples):
    """the variance of the S samples [S, ...] (divided by S - 1); None for S = 1"""
    s = np.asarray(samples, dtype=np.float64)
    return s.var(0, ddof=1) if len(s) > 1 else None


def summarise(samples, level=0.95):
    """samples [S, ...] -> {'p', 'entropy', 'low', 'high', 'model_uncertainty'}, arrays of shape [...].
    The last three are None for S = 1."""
    s = np.asarray(samples, dtype=np.float64)
    p = s.mean(0)
    out = dict(p=p, entropy=entropy(p), low=None, high=None, model_uncertainty=None)
    if len(s) > 1:
        out['low'], out['high'] = np.quantile(s, [(1 - level) / 2, (1 + level) / 2], axis=0)
        out['model_uncertainty'] = np.maximum(out['entropy'] - entropy(s).mean(0), 0.0)
    return out


def summarise_masks(samples, voxel_volume=1.0, level=0.95):
    """The same for a segmentation network (no tool type is built on it yet): samples [S, ...] of voxel probabilities
    of one structure ->
        volume, volume_low, volume_high   of the structure (mask = probability >= 0.5): of the mean of the samples, and
                                          the interval over the samples
        agreement                         mean Dice of every sample's mask with the mask of the mean (1: every sample
                                          draws the same outline)
        entropy                           mean voxel entropy inside the union of the sampled masks, in bits
    Interval and agreement are None for a deterministic network."""
    s = np.asarray(samples, dtype=np.float64)
    masks, mean = s >= 0.5, s.mean(0)
    whole = mean >= 0.5
    union = masks.any(0) | whole
    out = dict(volume=whole.sum() * voxel_volume, volume_low=None, volume_high=None, agreement=None,
               entropy=float(entropy(mean)[union].mean()) if union.any() else 0.0)
    if len(s) > 1:
        volumes = masks.reshape(len(s), -1).sum(1) * voxel_volume
        out['volume_low'], out['volume_high'] = np.quantile(volumes, [(1 - level) / 2, (1 + level) / 2])
        dice = [1.0 if not (m.any() or whole.any()) else 2 * (m & whole).sum() / (m.sum() + whole.sum()) for m in masks]
        out['agreement'] = float(np.mean(dice))
    return out
