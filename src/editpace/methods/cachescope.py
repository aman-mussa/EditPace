"""CacheScope on Qwen-Image-Edit-2511."""
from __future__ import annotations

from .. import cache_scope  # noqa: F401 - registers its hook
from ..toolkit.diagram import grid
from ..toolkit.method import ConfigMethod, Variant, register


@register
class Cachescope(ConfigMethod):
    name = "cachescope"
    title = "CacheScope: online allocation of exact computes"
    paper = "CacheScope: Exact-Compute Allocation for Training-Free Diffusion Acceleration"
    arxiv = "2610.12530"
    axis = "model"
    factors = ("N",)
    backend = "diffusers"
    formula = r"s_t = \frac{\Delta y_t}{\Delta x_t + \epsilon},\quad \Delta u_t = \frac{\overline{|u_t - u_{t-1}|}}{\overline{|u_{t-1}|} + \epsilon},\quad A_t = A_{t-1} + s_t,\ \text{exact} \iff A_t \ge \tau,\quad \text{else } \hat r_t = r_{t_1} + \gamma_t\,(r_{t_2} - r_{t_1}),\ \gamma_t \in [1, 1.5]"
    diagram = grid(40, "FFFFFRFRRFRRRFRRRRFRRRRRRRRFRRRRRRFRRRFF",
                   "FFFFFRFRRFRRRFRRRRFRRRRRRRRFRRRRRRFRRRFF")
    variants = (
        Variant("ratio_f26", {"cache_scope": {"mode": "adaptive",
                                 "signal": "ratio",
                                 "tau": 6.983157668917307,
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}, representative=True),
        Variant("ratio_f30", {"cache_scope": {"mode": "adaptive",
                                 "signal": "ratio",
                                 "tau": 5.126566581227472,
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
        Variant("ratio_f20", {"cache_scope": {"mode": "adaptive",
                                 "signal": "ratio",
                                 "tau": 12.346095858503523,
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
        Variant("dy_f26", {"cache_scope": {"mode": "adaptive",
                                 "signal": "delta_y",
                                 "tau": 0.17320563311336884,
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
        Variant("dy_f20", {"cache_scope": {"mode": "adaptive",
                                 "signal": "delta_y",
                                 "tau": 0.3108085056330445,
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
        Variant("dm_f26", {"cache_scope": {"mode": "adaptive",
                                 "signal": "delta_minus",
                                 "tau": 0.06562959803580044,
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
        Variant("ratio_f26_g1", {"cache_scope": {"mode": "adaptive",
                                 "signal": "ratio",
                                 "tau": 6.983157668917307,
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.0,
                                 "eps": 1e-06}}),
        Variant("replay_branch26", {"cache_scope": {"mode": "replay",
                                 "schedule": {"cond": "FFFFFFRRFRRRFRRRRFRRRRRFRRRRRRRRRRFRRFRF",
                                              "uncond": "FFFFFFRRFRRRFRRRRFRRRRRFRRRRRRRRRRFRRFRF"},
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
        Variant("replay_branch26_g1", {"cache_scope": {"mode": "replay",
                                 "schedule": {"cond": "FFFFFFRRFRRRFRRRRFRRRRRFRRRRRRRRRRFRRFRF",
                                              "uncond": "FFFFFFRRFRRRFRRRRFRRRRRFRRRRRRRRRRFRRFRF"},
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.0,
                                 "eps": 1e-06}}),
        Variant("off", {"cache_scope": {"mode": "off",
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
        Variant("trace", {"cache_scope": {"mode": "trace",
                                 "signal": "ratio",
                                 "retention_ratio": 0.1,
                                 "tail_steps": 1,
                                 "probe_depth": 1,
                                 "gamma_max": 1.5,
                                 "eps": 1e-06}}),
    )
