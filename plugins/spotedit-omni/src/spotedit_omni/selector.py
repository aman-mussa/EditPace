"""Per-token routing. No CPU transfer of the score vector is required."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import SpotEditConfig


def kmeans2_reuse(scores: torch.Tensor) -> torch.Tensor:
    """Exact 1D two-cluster SSE split, matching the author's sorted split algorithm."""
    values = scores.detach().to(torch.float64).sort().values
    n = values.numel()
    if n < 2:
        return torch.ones_like(scores, dtype=torch.bool)
    prefix, squared = values.cumsum(0), values.square().cumsum(0)
    counts = torch.arange(1, n, device=scores.device, dtype=torch.float64)
    loss = squared[:-1] - prefix[:-1].square() / counts
    loss += squared[-1] - squared[:-1] - (prefix[-1] - prefix[:-1]).square() / (n - counts)
    boundary = loss.argmin()
    cutoff = (values[boundary] + values[boundary + 1]) / 2
    return scores <= cutoff


def select_reuse(scores: torch.Tensor, grid: tuple[int, int], cfg: SpotEditConfig):
    if scores.ndim != 1 or scores.numel() != grid[0] * grid[1]:
        raise ValueError("Selector score/grid mismatch")
    if not bool(torch.isfinite(scores).all()):
        return torch.zeros_like(scores, dtype=torch.bool), "nonfinite_scores"
    reuse = kmeans2_reuse(scores) if cfg.selector == "lpips_kmeans" else scores < cfg.threshold
    if cfg.max_reuse_score is not None:
        reuse &= scores <= cfg.max_reuse_score
    if cfg.dilation_radius:
        r = cfg.dilation_radius
        active = (~reuse).float().view(1, 1, *grid)
        reuse = ~F.max_pool2d(active, 2*r+1, 1, r).flatten().bool()
    count = int(reuse.sum())
    if count == scores.numel():
        # Avoid all-reuse collapse (including uniform score distributions).
        return torch.zeros_like(reuse), "all_reuse_guard"
    if count == 0 or count / scores.numel() < cfg.min_reuse_fraction:
        return torch.zeros_like(reuse), "insufficient_reuse"
    return reuse, None
