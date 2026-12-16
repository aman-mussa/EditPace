"""SSIM and DISTS against the same verified D0 image pairs as PSNR/LPIPS."""
from __future__ import annotations

import hashlib
import math
from importlib.metadata import version

import numpy as np


class StructuralMetrics:
    def __init__(self, device="cpu"):
        import piq
        import torch

        self.torch, self.piq = torch, piq
        self.device = torch.device(device)
        if self.device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
        self.model = piq.DISTS(reduction="mean").to(self.device).eval()
        weights = hashlib.sha256()
        for key, tensor in sorted(self.model.state_dict().items()):
            weights.update(key.encode())
            weights.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        learned_weights = hashlib.sha256()
        for tensor in self.model.weights:
            learned_weights.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        self.metadata = {
            "piq": version("piq"), "torch": torch.__version__, "torchvision": version("torchvision"),
            "numpy": np.__version__, "pillow": version("Pillow"), "device": str(self.device),
            "ssim": {"channels": "RGB mean", "data_range": 1, "kernel_size": 11,
                     "kernel_sigma": 1.5, "k1": 0.01, "k2": 0.03, "downsample": False},
            "dists": {"network": "pretrained VGG16 + learned DISTS weights", "input_range": [0, 1],
                      "resize": "PIQ 0.8.0: bilinear short side to 256 only if larger; no crop",
                      "weights_sha256": weights.hexdigest(), "learned_weights_sha256": learned_weights.hexdigest()},
        }
        self.cache = {}
        if self.device.type == "cuda":
            self.metadata.update(precision="float32; TF32 disabled", device_name=torch.cuda.get_device_name(self.device))

    def __call__(self, reference, candidate):
        if (reference.shape != candidate.shape or reference.ndim != 3 or reference.shape[2] != 3
                or reference.dtype != np.uint8 or candidate.dtype != np.uint8):
            raise ValueError("SSIM/DISTS require matching original-size uint8 RGB images")
        if min(reference.shape[:2]) < 16:
            raise ValueError("SSIM/DISTS require image sides of at least 16 pixels")
        key = (reference.shape, hashlib.sha256(reference.tobytes()).digest(),
               hashlib.sha256(candidate.tobytes()).digest())
        if key in self.cache:
            return dict(self.cache[key])

        def tensor(array):
            return self.torch.from_numpy(array.copy()).permute(2, 0, 1).unsqueeze(0).to(
                device=self.device, dtype=self.torch.float32) / 255.0

        with self.torch.inference_mode():
            left, right = tensor(reference), tensor(candidate)
            ssim = float(self.piq.ssim(left, right, data_range=1, kernel_size=11,
                                     kernel_sigma=1.5, k1=0.01, k2=0.03, downsample=False).item())
            dists = float(self.model(left, right).item())
        if not all(math.isfinite(v) for v in (ssim, dists)):
            raise ValueError("SSIM/DISTS returned non-finite values")
        self.cache[key] = dict(ssim=ssim, dists=dists)
        return dict(self.cache[key])
