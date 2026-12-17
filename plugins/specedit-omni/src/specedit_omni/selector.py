import torch
import torch.nn.functional as F


def select(scores, grid, config):
    h, w = grid
    if scores.numel() != h*w or not bool(torch.isfinite(scores).all()):
        raise ValueError("Invalid perceptual score grid")
    if h % 2 or w % 2:
        raise ValueError("Odd grid")
    # One changed child is sufficient to refine its parent cell.
    semantic = F.max_pool2d(scores.reshape(1, 1, h, w), 2, 2).flatten() > config.threshold
    yy, xx = torch.meshgrid(torch.arange(h//2, device=scores.device),
                            torch.arange(w//2, device=scores.device), indexing="ij")
    uniform = ((yy % config.uniform_stride == 0) & (xx % config.uniform_stride == 0)).flatten()
    if config.selection == "all":
        result = torch.ones_like(semantic)
    elif config.selection == "uniform":
        result = uniform
    elif config.selection == "semantic":
        result = semantic
    else:
        result = semantic | uniform
    return result, {"semantic_cells": int(semantic.sum()), "uniform_cells": int(uniform.sum()),
                    "selected_cells": int(result.sum()), "total_cells": result.numel(),
                    "refine_fraction": float(result.float().mean())}
