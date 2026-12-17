from __future__ import annotations

import torch


def active_image_indices(reuse, cache_reference):
    active = (~reuse).nonzero(as_tuple=True)[0]
    if not cache_reference:
        n = reuse.numel()
        active = torch.cat([active, torch.arange(n, 2*n, device=reuse.device)])
    return active


def reconstruct_velocity(latents, reference, active_prediction, reuse, sigma,
                         reuse_mode="velocity", previous=None):
    active = (~reuse).nonzero(as_tuple=True)[0]
    if reuse_mode == "velocity":
        # Cast to FP32 before division to avoid BF16 cancellation near sigma=0.
        if float(sigma) <= 0:
            raise ValueError("Cannot restore velocity at sigma=0")
        full = ((latents.float()-reference.float()) / sigma).to(latents.dtype)
    else:
        if previous is None:
            raise ValueError("overwrite requires the preceding dense prediction")
        full = previous.clone()
    full.index_copy_(1, active, active_prediction)
    return full
