"""Uncertainty from sampled passes: results worked out by hand."""
import numpy as np

from helpers import near
from medgemma_tools import uncertainty as U


def test_entropy_interval_and_model_uncertainty():
    # samples 0.2 and 0.4: mean 0.3. H(0.3) = 0.881291, H(0.2) = 0.721928, H(0.4) = 0.970951 bits,
    # so the part that comes from the weights is 0.881291 - (0.721928 + 0.970951) / 2 = 0.034851
    s = U.summarise(np.array([[0.2], [0.4]]), level=0.5)
    assert near(s['p'], 0.3) and near(s['entropy'], 0.8812909)
    assert near(s['model_uncertainty'], 0.8812909 - (0.7219281 + 0.9709506) / 2)
    assert near(s['low'], 0.25) and near(s['high'], 0.35)            # the middle half of two samples


def test_entropy_at_its_ends():
    assert near(U.entropy([0.5, 0.0, 1.0]), [1, 0, 0])


def test_a_deterministic_network_has_no_interval():
    one = U.summarise(np.array([[0.3]]))
    assert near(one['entropy'], 0.8812909)
    assert one['low'] is None and one['high'] is None and one['model_uncertainty'] is None      # None, never 0: it does not know


def test_samples_that_agree_have_no_model_uncertainty():
    s = U.summarise(np.full((5, 3), 0.7))
    assert near(s['model_uncertainty'], 0) and near(s['low'], 0.7) and near(s['high'], 0.7)


def test_shapes_follow_the_cases():
    s = U.summarise(np.random.RandomState(0).rand(30, 7, 4))
    assert s['p'].shape == s['low'].shape == s['model_uncertainty'].shape == (7, 4)


def test_masks():
    # two sampled masks of 4 voxels of 2 mm3: the first holds 2 voxels, the second all 4. Mean 0.95, 0.95, 0.55, 0.55: all 4 voxels, 8 mm3.
    # Dice of the samples with it: 2 * 2 / (2 + 4) and 1. Volumes 4 and 8: the middle half is [5, 7].
    m = U.summarise_masks(np.array([[0.9, 0.9, 0.1, 0.1], [1.0, 1.0, 1.0, 1.0]]), voxel_volume=2.0, level=0.5)
    assert near(m['volume'], 8) and near([m['volume_low'], m['volume_high']], [5, 7]) and near(m['agreement'], (2 / 3 + 1) / 2)
    one = U.summarise_masks(np.array([[0.9, 0.9, 0.1, 0.1]]))
    assert near(one['volume'], 2) and one['volume_low'] is None and one['agreement'] is None
