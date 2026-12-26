"""Tests for the CerebroSpheroid V6 3-head pretraining dataset blend."""

from __future__ import annotations

import random
from collections import Counter

from src.v6_three_head_blend import load_three_head_blend


def test_three_head_blend_validates_and_covers_all_heads():
    sched = load_three_head_blend()
    assert len(sched.stages) == 4
    assert set(sched.heads.keys()) == {"draft", "verify", "critique"}
    assert sched.min_head_share >= 0.15

    # Every stage keeps all three heads >= 15% and summing to 1.0
    for p in (0.0, 0.25, 0.50, 0.80, 0.95, 1.0):
        shares = sched.get_head_shares(p)
        assert abs(sum(shares.values()) - 1.0) < 1e-6
        for h in ("draft", "verify", "critique"):
            assert shares[h] >= 0.15


def test_three_head_blend_sampling_distribution_tracks_targets():
    sched = load_three_head_blend()
    rng = random.Random(2026)

    for progress in (0.10, 0.55, 0.80, 0.95):
        n = 4000
        counts = Counter()
        cross_count = 0
        for _ in range(n):
            spec = sched.sample(progress, rng=rng)
            if not spec.is_cross_head:
                counts[spec.source.head] += 1
            else:
                cross_count += 1
            assert spec.loop_budget in (1, 2, 3, 4, 5, 6, 7, 8)
            assert spec.target_head_id in (0, 1, 2)

        non_cross = n - cross_count
        targets = sched.get_head_shares(progress)
        for h in ("draft", "verify", "critique"):
            emp = counts[h] / non_cross
            assert abs(emp - targets[h]) < 0.04, (
                f"progress={progress}, head={h}: empirical={emp:.3f} vs target={targets[h]:.3f}"
            )
