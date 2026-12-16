"""SpecEdit and SpotEdit, each run by its own vLLM-Omni plugin package."""
from __future__ import annotations

from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


@register
class Specedit(ConfigMethod):
    name = "specedit"
    title = "SpecEdit"
    paper = "SpecEdit: Training-Free Acceleration for Diffusion based Image Editing via Semantic Locking"
    arxiv = "2605.02152"
    axis = "model"
    factors = ("T",)
    backend = "vllm_omni"
    formula = r"T_{\text{draft}} = T / s^2,\ s = 4"
    diagram = grid(40, "LLLLLLLLPPPPPPPPPPPPPPPPPPPPFFFFFFFFFFFF",
                   "LLLLLLLLPPPPPPPPPPPPPPPPPPPPFFFFFFFFFFFF", illustrative=True)
    variants = (
        Variant("default", {"specedit": {"enabled": True,
                              "implementation": "draft_haar_spatial_cfg_v2",
                              "mode": "mixed",
                              "draft_steps": 8,
                              "draft_scale": 4,
                              "expand_step": 4,
                              "restore_steps": 20,
                              "threshold": 0.75,
                              "selection": "semantic_uniform",
                              "uniform_stride": 3,
                              "max_refine_fraction": 0.85,
                              "profile_steps": False}}, representative=True),
        Variant("dense", {"specedit": {"enabled": True,
                              "implementation": "draft_haar_spatial_cfg_v2",
                              "mode": "dense",
                              "draft_steps": 8,
                              "draft_scale": 4,
                              "expand_step": 4,
                              "restore_steps": 20,
                              "threshold": 0.75,
                              "selection": "semantic_uniform",
                              "uniform_stride": 3,
                              "max_refine_fraction": 0.85,
                              "profile_steps": False}}),
    )


@register
class Spotedit(ConfigMethod):
    name = "spotedit"
    title = "SpotEdit"
    paper = "SpotEdit: Selective Region Editing in Diffusion Transformers"
    arxiv = "2512.22323"
    axis = "model"
    factors = ("T",)
    backend = "vllm_omni"
    formula = r"v_t[i] = \begin{cases} F_\theta(x_t)[i] & i \in M_t \\ v_{\text{cache}}[i] & i \notin M_t\end{cases}"
    diagram = grid(40, "FFFFPPPPPPPPPFPPPPPPPPFPPPPPPPPFPPPPPPPP",
                   "FFFFPPPPPPPPPFPPPPPPPPFPPPPPPPPFPPPPPPPP")
    variants = (
        Variant("kmeans", {"spotedit": {"enabled": True,
                              "implementation": "author_current_cfg_port",
                              "mode": "sparse",
                              "initial_steps": 4,
                              "reset_steps": [13, 22, 31],
                              "selector": "lpips_kmeans",
                              "threshold": 0.15,
                              "dilation_radius": 1,
                              "select_every_step": False,
                              "reuse_mode": "velocity",
                              "fusion": "author_current",
                              "cache_reference": True,
                              "min_reuse_fraction": 0.1,
                              "max_reuse_score": 0.2,
                              "profile_steps": False}}, representative=True),
        Variant("dense", {"spotedit": {"enabled": True,
                              "implementation": "author_current_cfg_port",
                              "mode": "dense",
                              "initial_steps": 4,
                              "reset_steps": [13, 22, 31],
                              "selector": "lpips_kmeans",
                              "threshold": 0.15,
                              "dilation_radius": 1,
                              "select_every_step": False,
                              "reuse_mode": "velocity",
                              "fusion": "author_current",
                              "cache_reference": True,
                              "min_reuse_fraction": 0.1,
                              "max_reuse_score": 0.2,
                              "profile_steps": False}}),
    )
