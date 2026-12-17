from __future__ import annotations

import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.toolkit.stats import ci_positions, paired_bootstrap_ci, verdict  # noqa: E402


class VerdictTest(unittest.TestCase):
    def test_verdict_equivalent(self) -> None:
        self.assertEqual(verdict((0.00, -0.15, 0.15), {}).label, "equivalent")

    def test_verdict_worse(self) -> None:
        self.assertEqual(verdict((-0.25, -0.40, -0.11), {}).label, "worse")

    def test_significant_but_small_drop_is_uncertain(self) -> None:
        # CI below 0 and outside the margin, but the estimate is above -delta/2: not "worse"
        self.assertEqual(verdict((-0.08, -0.22, -0.01), {}).label, "uncertain")
        # entirely inside the margin is equivalent even when it excludes 0
        self.assertEqual(verdict((-0.08, -0.12, -0.03), {}).label, "equivalent")

    def test_verdict_uncertain_when_ci_crosses_margin(self) -> None:
        self.assertEqual(verdict((-0.09, -0.23, 0.05), {}).label, "uncertain")

    def test_secondary_drop_adds_warning_not_verdict(self) -> None:
        result = verdict((0.0, -0.07, 0.07), {"pq": (-0.09, -0.16, -0.01), "pf": (0.0, -0.1, 0.1)})
        self.assertEqual(result.label, "equivalent")
        self.assertEqual(result.warnings, ["pq"])


class BootstrapTest(unittest.TestCase):
    def test_the_bounds_sit_at_the_rounded_positions(self) -> None:
        # (1 - 0.90) / 2 * 2000 is 99.99999999999997 in floating point: int() made the lower bound position 99.
        self.assertEqual(ci_positions(0.90, 2000), (100, 1900))
        self.assertEqual(ci_positions(0.95, 2000), (50, 1950))
        self.assertEqual(ci_positions(0.90, 10), (0, 9))
        # The same draws, sorted independently: the bounds are the values at positions 100 and 1900.
        import random
        import statistics
        diffs = [i ** 1.5 % 7.3 - 3 for i in range(30)]  # irregular values: resampled means rarely tie
        rng = random.Random(0)
        boot = sorted(statistics.fmean(diffs[rng.randrange(30)] for _ in range(30)) for _ in range(2000))
        _, low, high = paired_bootstrap_ci(diffs, resamples=2000, seed=0)
        self.assertEqual((low, high), (boot[100], boot[1900]))
        self.assertNotEqual(boot[99], boot[100])  # the old position would give another value here

    def test_bootstrap_is_seeded(self) -> None:
        diffs = [0.1, -0.2, 0.05, 0.3, -0.1, 0.0, 0.2, -0.05]
        self.assertEqual(paired_bootstrap_ci(diffs), paired_bootstrap_ci(diffs))

    def test_bootstrap_mean_and_order(self) -> None:
        mean, lo, hi = paired_bootstrap_ci([1.0, 2.0, 3.0, 4.0])
        self.assertAlmostEqual(mean, 2.5)
        self.assertLessEqual(lo, mean)
        self.assertGreaterEqual(hi, mean)

    def test_constant_differences_give_zero_width(self) -> None:
        self.assertEqual(paired_bootstrap_ci([0.5] * 10), (0.5, 0.5, 0.5))

    def test_differences_with_the_same_cluster_label_are_drawn_together(self) -> None:
        photos = [0.4, -0.3, 0.1, 0.25, -0.2, 0.05, 0.3, -0.1]
        samples = [value for value in photos for _ in range(2)]  # the two samples of a photo carry the same value
        labels = [index for index in range(len(photos)) for _ in range(2)]
        clustered = paired_bootstrap_ci(samples, clusters=labels)
        for got, want in zip(clustered, paired_bootstrap_ci(photos)):
            self.assertAlmostEqual(got, want)
        independent = paired_bootstrap_ci(samples)  # treats the 16 samples as 16 independent observations
        self.assertGreater(clustered[2] - clustered[1], independent[2] - independent[1])

    def test_clusters_of_unequal_size_keep_the_mean_over_all_differences(self) -> None:
        diffs, labels = [1.0, 1.0, 1.0, -2.0, 0.5], ["a", "a", "a", "b", "c"]
        mean, low, high = paired_bootstrap_ci(diffs, clusters=labels)
        self.assertAlmostEqual(mean, 0.3)
        self.assertLessEqual(low, mean)
        self.assertGreaterEqual(high, mean)
        self.assertGreaterEqual(low, -2.0)  # the lowest resample draws only cluster "b"
        self.assertLessEqual(high, 1.0)

    def test_one_cluster_per_difference_is_the_plain_bootstrap(self) -> None:
        diffs = [0.1, -0.2, 0.05, 0.3, -0.1, 0.0, 0.2, -0.05]
        self.assertEqual(paired_bootstrap_ci(diffs, clusters=list("abcdefgh")), paired_bootstrap_ci(diffs))

    def test_cluster_labels_must_cover_every_difference(self) -> None:
        with self.assertRaises(ValueError):
            paired_bootstrap_ci([0.1, 0.2], clusters=["a"])


if __name__ == "__main__":
    unittest.main()
