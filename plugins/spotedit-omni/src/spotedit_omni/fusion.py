from __future__ import annotations

import math


def paper_cache_weight(sigma: float) -> float:
    """Literal paper Eq. 8: sigma decreases 1 -> 0; cache weight increases 0 -> 1.

    This is an explicit ablation, not an unlabelled correction of the paper prose.
    """
    if not 0 <= sigma <= 1:
        raise ValueError("paper_formula requires sigma in [0,1]")
    return math.cos(math.pi * sigma / 2) ** 2


def fuse_in_place(key, value, reuse, output_tokens: int, sigma: float):
    alpha = paper_cache_weight(sigma)
    indices = reuse.nonzero(as_tuple=True)[0]
    for tensor in (key, value):
        old = tensor.index_select(1, indices)
        reference = tensor.index_select(1, indices + output_tokens)
        tensor.index_copy_(1, indices, alpha * old + (1-alpha) * reference)
