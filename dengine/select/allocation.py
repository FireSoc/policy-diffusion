"""Split the demo budget B across failure clusters (shared by both targeted arms).

Method: largest-remainder (Hamilton) apportionment of B in proportion to cluster size, with a minimum
of 1 demo for every cluster of at least `min_cluster_size` frames. Clusters whose proportional quota is
below 1 are pinned to 1 and the rest of the budget is re-apportioned over the others, repeating until
no quota falls below 1. Pinning first, rather than rounding first and patching zeros afterwards, keeps
the large clusters as close to proportional as possible.

Ties are broken by larger cluster, then smaller cluster id, so the result does not depend on any seed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from dengine.select.frames import NOISE_CLUSTER


def allocate_budget(cluster_sizes: Mapping[int, int], budget: int, min_cluster_size: int) -> dict[int, int]:
    """Return {cluster_id: n_demos} for every cluster in `cluster_sizes`, summing exactly to `budget`.

    Clusters below `min_cluster_size` and the noise cluster get 0. If `budget` is smaller than the
    number of eligible clusters, the `budget` largest clusters get 1 each.
    """
    if budget < 0:
        raise ValueError(f"budget must be >= 0, got {budget}")
    eligible = {
        c: n for c, n in cluster_sizes.items() if c != NOISE_CLUSTER and n >= max(min_cluster_size, 1)
    }
    if budget > 0 and not eligible:
        raise ValueError(
            f"no failure cluster has >= {min_cluster_size} frames; cannot allocate a budget of {budget}"
        )
    alloc = {c: 0 for c in cluster_sizes}
    by_size = sorted(eligible, key=lambda c: (-eligible[c], c))

    if budget < len(eligible):
        for c in by_size[:budget]:
            alloc[c] = 1
        return alloc

    pinned: set[int] = set()
    while True:
        free = [c for c in by_size if c not in pinned]
        quotas = _quotas({c: eligible[c] for c in free}, budget - len(pinned))
        below_one = {c for c in free if quotas[c] < 1}
        if not below_one:
            break
        pinned |= below_one

    for c in pinned:
        alloc[c] = 1
    alloc.update(_largest_remainder(quotas, budget - len(pinned), eligible))
    return alloc


def _quotas(sizes: Mapping[int, int], seats: int) -> dict[int, float]:
    total = sum(sizes.values())
    return {c: seats * n / total for c, n in sizes.items()}


def _largest_remainder(quotas: Mapping[int, float], seats: int, sizes: Mapping[int, int]) -> dict[int, int]:
    """Floor every quota, then hand the leftover seats to the largest fractional parts."""
    out = {c: math.floor(q) for c, q in quotas.items()}
    leftover = seats - sum(out.values())
    order = sorted(quotas, key=lambda c: (-(quotas[c] - out[c]), -sizes[c], c))
    for c in order[:leftover]:
        out[c] += 1
    return out
