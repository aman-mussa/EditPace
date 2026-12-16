"""RegionE on Qwen-Image-Edit-2511."""
from __future__ import annotations

from .. import region_e  # noqa: F401 - registers its hook
from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


@register
class Regione(ConfigMethod):
    name = "regione"
    title = "RegionE: region-aware generation"
    paper = "RegionE: Adaptive Region-Aware Generation for Efficient Image Editing"
    arxiv = "2510.25590"
    axis = "model"
    factors = ("T", "N")
    backend = "diffusers"
    formula = r"x_{t_b}[U] = x_{t_s}[U] - (t_s - t_b)\, v_{t_s}[U],\quad v_t[E] = \mathrm{DiT}\big([X_P, X_E];\ K^C_{U,I}, V^C_{U,I}\big)\ \text{or}\ v_{t_c}[E]\cdot\gamma_t (1-\Delta t)"
    diagram = grid(40, "FFFFFFFFPPPPPPPPPPPPPFPPPPPPPPPPPPPPPFFF",
                   "FFFFFFFFPPPPPPPPPPPPPFPPPPPPPPPPPPPPPFFF", illustrative=True)
    variants = (
        Variant("paper", {"region_e": {"warmup_step": 8,
                              "refresh_step": [22],
                              "post_step": 3,
                              "threshold": 0.8,
                              "cache_threshold": 0.03,
                              "erosion_dilation": True,
                              "gamma": [1.018, 1.0211, 1.0115, 1.0169, 1.0117, 1.0194, 1.0185, 1.0133, 1.015,
                                        1.0172, 1.0147, 1.0183, 1.0182, 1.0215, 1.0147, 1.0246, 1.022, 1.0216,
                                        1.0166, 1.0266, 1.0257, 1.0197, 1.024, 1.0306, 1.0255, 1.0304, 1.0271,
                                        1.0306, 1.0292, 1.0329, 1.0337, 1.0312, 1.0376, 1.0319, 1.0301, 1.0227,
                                        1.0133, 0.9656, 0.6407],
                              "save_maps": True}}, representative=True),
        Variant("noavd", {"region_e": {"warmup_step": 8,
                              "refresh_step": [22],
                              "post_step": 3,
                              "threshold": 0.8,
                              "cache_threshold": 0.0,
                              "erosion_dilation": True,
                              "gamma": None,
                              "save_maps": True}}),
        Variant("steps28", {"region_e": {"warmup_step": 6,
                              "refresh_step": [16],
                              "post_step": 2,
                              "threshold": 0.8,
                              "cache_threshold": 0.03,
                              "erosion_dilation": True,
                              "gamma": [1.018, 1.0211, 1.0115, 1.0169, 1.0117, 1.0194, 1.0185, 1.0133, 1.015,
                                        1.0172, 1.0147, 1.0183, 1.0182, 1.0215, 1.0147, 1.0246, 1.022, 1.0216,
                                        1.0166, 1.0266, 1.0257, 1.0197, 1.024, 1.0306, 1.0255, 1.0304, 1.0271,
                                        1.0306, 1.0292, 1.0329, 1.0337, 1.0312, 1.0376, 1.0319, 1.0301, 1.0227,
                                        1.0133, 0.9656, 0.6407],
                              "save_maps": True}}),
        Variant("eta070", {"region_e": {"warmup_step": 8,
                              "refresh_step": [22],
                              "post_step": 3,
                              "threshold": 0.7,
                              "cache_threshold": 0.03,
                              "erosion_dilation": True,
                              "gamma": [1.018, 1.0211, 1.0115, 1.0169, 1.0117, 1.0194, 1.0185, 1.0133, 1.015,
                                        1.0172, 1.0147, 1.0183, 1.0182, 1.0215, 1.0147, 1.0246, 1.022, 1.0216,
                                        1.0166, 1.0266, 1.0257, 1.0197, 1.024, 1.0306, 1.0255, 1.0304, 1.0271,
                                        1.0306, 1.0292, 1.0329, 1.0337, 1.0312, 1.0376, 1.0319, 1.0301, 1.0227,
                                        1.0133, 0.9656, 0.6407],
                              "save_maps": True}}),
        Variant("eta090", {"region_e": {"warmup_step": 8,
                              "refresh_step": [22],
                              "post_step": 3,
                              "threshold": 0.9,
                              "cache_threshold": 0.03,
                              "erosion_dilation": True,
                              "gamma": [1.018, 1.0211, 1.0115, 1.0169, 1.0117, 1.0194, 1.0185, 1.0133, 1.015,
                                        1.0172, 1.0147, 1.0183, 1.0182, 1.0215, 1.0147, 1.0246, 1.022, 1.0216,
                                        1.0166, 1.0266, 1.0257, 1.0197, 1.024, 1.0306, 1.0255, 1.0304, 1.0271,
                                        1.0306, 1.0292, 1.0329, 1.0337, 1.0312, 1.0376, 1.0319, 1.0301, 1.0227,
                                        1.0133, 0.9656, 0.6407],
                              "save_maps": True}}),
        Variant("d006", {"region_e": {"warmup_step": 8,
                              "refresh_step": [22],
                              "post_step": 3,
                              "threshold": 0.8,
                              "cache_threshold": 0.06,
                              "erosion_dilation": True,
                              "gamma": [1.018, 1.0211, 1.0115, 1.0169, 1.0117, 1.0194, 1.0185, 1.0133, 1.015,
                                        1.0172, 1.0147, 1.0183, 1.0182, 1.0215, 1.0147, 1.0246, 1.022, 1.0216,
                                        1.0166, 1.0266, 1.0257, 1.0197, 1.024, 1.0306, 1.0255, 1.0304, 1.0271,
                                        1.0306, 1.0292, 1.0329, 1.0337, 1.0312, 1.0376, 1.0319, 1.0301, 1.0227,
                                        1.0133, 0.9656, 0.6407],
                              "save_maps": True}}),
        Variant("off", {"region_e": {"enabled": False}}),
    )
