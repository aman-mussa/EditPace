"""Packed-token quadtree and noise-preserving Haar synthesis.

Engineering choice, not a claim to reproduce the unpublished author operator.
Each 2x2 group of packed tokens has one DC coefficient and three detail coefficients.
Expansion retains the estimated clean signal and synthesizes unit-variance noise
using an orthonormal basis, rather than repeating a noisy coarse token four times.
"""
import torch
from .adapters.qwen2511 import resize_tokens


def children(grid, device):
    h, w = grid
    if h % 2 or w % 2:
        raise ValueError("Mixed layout requires even token grid dimensions")
    indices = torch.arange(h*w, device=device).reshape(h, w)
    return indices.reshape(h//2, 2, w//2, 2).permute(0, 2, 1, 3).reshape(-1, 4)


def haar_matrix(device, dtype):
    return torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                         [1, 1, -1, -1], [1, -1, -1, 1]], device=device, dtype=dtype) / 2


def noise_coefficients(full, grid):
    groups = full[:, children(grid, full.device)]
    return torch.einsum("ij,bnjc->bnic", haar_matrix(full.device, full.dtype), groups)


def expand(coarse, velocity, sigma, details, clean_children=None):
    clean = (coarse - sigma * velocity).unsqueeze(2) if clean_children is None else clean_children
    epsilon = coarse + (1-sigma) * velocity
    coefficients = torch.cat([epsilon.unsqueeze(2), details], dim=2)
    noise = torch.einsum("ij,bnjc->bnic", haar_matrix(coarse.device, coarse.dtype), coefficients)
    return (1-sigma) * clean + sigma * noise


class Layout:
    def __init__(self, grid, selected):
        self.grid = tuple(grid)
        self.child = children(grid, selected.device)
        if selected.dtype != torch.bool or selected.numel() != self.child.shape[0]:
            raise ValueError("Selection must contain one boolean per coarse cell")
        self.selected = selected.flatten()
        self.fine = self.child[self.selected].flatten().sort().values
        self.coarse = (~self.selected).nonzero().flatten()
        self.count = self.fine.numel() + self.coarse.numel()

    def from_coarse(self, coarse, velocity, sigma, details):
        coarse_grid = (self.grid[0]//2, self.grid[1]//2)
        # A packed token contains a 2x2 *spatial* VAE patch. Repeating its
        # channels into four children tiles that patch and creates checkerboards.
        # Interpolate the unpacked clean latent, and synthesize noise separately.
        clean = resize_tokens(coarse-sigma*velocity, coarse_grid, self.grid)
        grouped = expand(coarse, velocity, sigma, details, clean[:, self.child])
        full = torch.empty((coarse.shape[0], self.child.numel(), coarse.shape[-1]),
                           device=coarse.device, dtype=coarse.dtype)
        full[:, self.child.flatten()] = grouped.flatten(1, 2)
        return torch.cat([full[:, self.fine], coarse[:, self.coarse]], dim=1)

    def restore(self, mixed, velocity, sigma, details):
        n = self.fine.numel()
        full = torch.empty((mixed.shape[0], self.child.numel(), mixed.shape[-1]),
                           device=mixed.device, dtype=mixed.dtype)
        full[:, self.fine] = mixed[:, :n]
        if self.coarse.numel():
            fine_clean = torch.zeros_like(full)
            fine_clean[:, self.fine] = mixed[:, :n]-sigma*velocity[:, :n]
            coarse_grid = (self.grid[0]//2, self.grid[1]//2)
            coarse_clean = resize_tokens(fine_clean, self.grid, coarse_grid)
            coarse_clean[:, self.coarse] = mixed[:, n:]-sigma*velocity[:, n:]
            clean = resize_tokens(coarse_clean, coarse_grid, self.grid)
            grouped = expand(mixed[:, n:], velocity[:, n:], sigma, details[:, self.coarse],
                             clean[:, self.child[self.coarse]])
            full[:, self.child[self.coarse].flatten()] = grouped.flatten(1, 2)
        return full

    def rope(self, full):
        # Circular mean gives each coarse cell its center on the original grid.
        # Fine coordinates and reference-image frame IDs remain unchanged.
        center = full[self.child].mean(dim=1)
        center = center / center.abs().clamp_min(1e-8)
        return torch.cat([full[self.fine], center[self.coarse]], dim=0)
