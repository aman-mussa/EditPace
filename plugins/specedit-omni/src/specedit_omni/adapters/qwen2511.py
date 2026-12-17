from __future__ import annotations

import torch
import torch.nn.functional as F


def unpack_tokens(tokens, grid):
    b, n, c = tokens.shape
    h, w = grid
    if n != h*w or c % 4:
        raise ValueError("Packed latent does not match the original image grid")
    return tokens.view(b,h,w,c//4,2,2).permute(0,3,1,4,2,5).reshape(b,c//4,1,h*2,w*2)


def pack_latent(z):
    b, c, _, h, w = z.shape
    return z.reshape(b, c, h//2, 2, w//2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, h*w//4, c*4)


def resize_tokens(tokens, source_grid, destination_grid):
    z = unpack_tokens(tokens, source_grid)[:, :, 0]
    z = F.interpolate(z.float(), size=(destination_grid[0]*2, destination_grid[1]*2),
                      mode="bilinear", align_corners=False).to(tokens.dtype)
    return pack_latent(z.unsqueeze(2))


class QwenPerceptualScorer:
    """Shares the pipeline VAE, caches only reference shallow decoder features."""
    def __init__(self, vae, reference, grid):
        self.vae, self.grid = vae, grid
        self.reference = self.features(reference)

    @torch.no_grad()
    def features(self, tokens):
        z = unpack_tokens(tokens, self.grid)
        param = next(self.vae.decoder.parameters())
        z = z.to(device=param.device, dtype=param.dtype)
        mean = torch.as_tensor(self.vae.config.latents_mean, device=z.device, dtype=z.dtype).view(1,-1,1,1,1)
        std = torch.as_tensor(self.vae.config.latents_std, device=z.device, dtype=z.dtype).view(1,-1,1,1,1)
        z = z * std + mean
        decoder = self.vae.decoder
        x = decoder.conv_in(z)
        features = [F.normalize(x.float(), dim=1)]
        index = [0]
        x = decoder.mid_block(x, None, index)
        features.append(F.normalize(x.float(), dim=1))
        x = decoder.up_blocks[0](x, None, index)
        features.append(F.normalize(x.float(), dim=1))
        return features

    @torch.no_grad()
    def __call__(self, estimate):
        size = (1, self.grid[0]*2, self.grid[1]*2)
        scores = []
        for current, reference in zip(self.features(estimate), self.reference):
            distance = (current-reference).square().sum(1, keepdim=True)
            if distance.shape[-3:] != size:
                distance = F.interpolate(distance, size=size, mode="trilinear", align_corners=False)
            scores.append(distance)
        distance = torch.stack(scores).mean(0).mean(2)
        return F.avg_pool2d(distance, 2, 2).flatten(1).mean(0)
