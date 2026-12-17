"""RegionE (arXiv 2510.25590, ICLR 2026) for FLUX.2-klein-base-9B on Diffusers (``Flux2KleinPipeline``).

Port of the Qwen-Image-Edit-2511 implementation (``qwen_benchmark/region_e.py``, E-A14), which follows the
official code line by line (github.com/Peyton-Chen/RegionE @ df66d2e). For FLUX the closest official variant is
``RegionE/FluxKontext/{inplace,utils}.py`` (FLUX.1 Kontext: double- and single-stream blocks, the reference image
in the image stream). With ``N`` steps, ``W = warmup_step``, ``P = post_step`` and the 1-based ``refresh_step``:

* Stabilization stage (STS): steps ``0 .. W-1`` dense. At step ``W-1`` every attention layer (8 double-stream and
  24 single-stream) caches the image-stream K/V (target + reference rows, after RoPE), per guidance branch.
* Adaptive region partition (ARP) after step ``W-1``: ``x0 = x + (sigma_last - sigma) v`` against the reference
  latent on the target grid, ``cos <= threshold`` = edited, 3x3-cross erosion then 5x5 dilation; fixed after.
* Region-aware generation (RAGS), steps ``W .. N-P-1``: unedited target tokens jump in one Euler step to the next
  boundary (refresh step, then the first SMS step) and are held; only the edited target tokens and the text are
  queries of the DiT, every attention layer attends to ``[text, edited, cached unedited target + reference]``
  (Region-Instruction KV cache; the reference image is not an input, as in the official condition dropout).
* Forced refresh steps run the dense model, renew the K/V cache and re-estimate the unedited tokens.
* AVDCache on RAGS steps (official decision rule, ``ratio_i = gamma[i-1] (1 + (t_i - t_{i-1}) / 1000)``): while
  ``1 - prod ratio <= cache_threshold`` both branches return the last computed guided velocity times ratio_i.
* Smooth stage (SMS): the last ``P`` steps dense.

Attachment (instance attributes only, like ``cache_scope.py`` / ``real_sampler.py``): ``transformer.forward`` (the
controller runs its own copy of the Diffusers 0.38 ``Flux2Transformer2DModel.forward`` so it can keep only the
edited rows with their full-grid RoPE positions), ``transformer.cache_context`` (the guidance branch: the pipeline
runs ``cache_context("cond")`` / ``("uncond")``), every attention processor (copies of ``Flux2AttnProcessor`` and
``Flux2ParallelSelfAttnProcessor`` with K/V capture / append hooks that are idle in dense forwards) and
``scheduler.step`` (exact Euler step, then the unedited rows are overwritten). ``close()`` undoes all of it.

Differences to the Qwen port, all forced by FLUX.2-klein:

* single-stream blocks: their joint ``[text, image]`` attention captures / appends the image rows only;
* no ``zero_cond_t``: reference rows use the same timestep modulation as the target, so nothing special is needed;
* the guidance branch comes from ``cache_context`` instead of call parity;
* the pipeline keeps the reference image at its own resolution (<= 1 MP), while the target is ~1 MP: the token-wise
  cosine needs one reference latent per target token, so when the grids differ the input image is encoded once more
  with the pipeline's own VAE path, resized (``resize_mode="crop"``) to the target size (``reference_source``).
"""
from __future__ import annotations

import contextlib
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

# Official settings for FLUX.1 Kontext, 28 steps (RegionE/tool/RegionE.py).
OFFICIAL_FLUX_KONTEXT_28 = {"warmup_step": 6, "post_step": 2, "refresh_step": [16], "threshold": 0.93,
                            "cache_threshold": 0.04, "erosion_dilation": True}
BRANCHES = ("cond", "uncond")
REFERENCE_T = 10  # Flux2KleinPipeline._prepare_image_ids: first reference image at t = 10


# --------------------------------------------------------------------------- settings
def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class RegionESettings:
    enabled: bool = True
    warmup_step: int = 6
    post_step: int = 2
    refresh_step: tuple[int, ...] = (16,)
    threshold: float = 0.93
    cache_threshold: float = 0.04
    erosion_dilation: bool = True
    gamma: tuple[float, ...] | None = None
    cumulative_decay: bool = False

    FIELDS = ("enabled", "warmup_step", "post_step", "refresh_step", "threshold", "cache_threshold",
              "erosion_dilation", "gamma", "cumulative_decay")

    @classmethod
    def from_config(cls, raw: dict[str, Any], num_steps: int) -> "RegionESettings":
        if not isinstance(raw, dict):
            raise ValueError("region_e must be an object")
        unknown = set(raw) - set(cls.FIELDS)
        if unknown:
            raise ValueError(f"Unknown region_e fields: {sorted(unknown)}")
        for key in ("enabled", "erosion_dilation", "cumulative_decay"):
            if not isinstance(raw.get(key, False), bool):
                raise ValueError(f"region_e.{key} must be boolean")
        warmup, post = raw.get("warmup_step", 6), raw.get("post_step", 2)
        if not _is_int(warmup) or warmup < 1:
            raise ValueError("region_e.warmup_step must be an integer >= 1")
        if not _is_int(post) or post < 0:
            raise ValueError("region_e.post_step must be an integer >= 0")
        refresh = raw.get("refresh_step", [16])
        if not isinstance(refresh, list) or not all(_is_int(r) for r in refresh):
            raise ValueError("region_e.refresh_step must be a list of 1-based step numbers")
        refresh = sorted(refresh)
        enabled = raw.get("enabled", True)
        # The official assertions (FluxKontextManager.set_parameters); a disabled controller has no schedule.
        if enabled and refresh and not (min(refresh) > warmup + 1 and max(refresh) <= num_steps - post - 1):
            raise ValueError(f"region_e.refresh_step must lie in ({warmup + 1}, {num_steps - post - 1}]")
        if any(b - a == 1 for a, b in zip(refresh, refresh[1:])) or len(set(refresh)) != len(refresh):
            raise ValueError("region_e.refresh_step entries must not be adjacent or repeated")
        if enabled and warmup >= num_steps - post:
            raise ValueError("region_e.warmup_step must leave at least one region-aware step")
        threshold = raw.get("threshold", 0.93)
        cache_threshold = raw.get("cache_threshold", 0.04)
        if not _is_number(threshold) or not -1.0 <= threshold <= 1.0:
            raise ValueError("region_e.threshold is a cosine similarity in [-1, 1]")
        if not _is_number(cache_threshold) or cache_threshold < 0:
            raise ValueError("region_e.cache_threshold must be a number >= 0")
        gamma = raw.get("gamma")
        if gamma is not None:
            if not isinstance(gamma, list) or len(gamma) != num_steps - 1 or not all(_is_number(g) for g in gamma):
                raise ValueError(f"region_e.gamma must be null or {num_steps - 1} numbers (one per step after the first)")
            gamma = tuple(float(g) for g in gamma)
        elif cache_threshold > 0 and enabled:
            raise ValueError("region_e.cache_threshold > 0 needs the decay factors gamma for this schedule")
        return cls(enabled=enabled, warmup_step=warmup, post_step=post, refresh_step=tuple(refresh),
                   threshold=float(threshold), cache_threshold=float(cache_threshold),
                   erosion_dilation=raw.get("erosion_dilation", True), gamma=gamma,
                   cumulative_decay=raw.get("cumulative_decay", False))

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in self.FIELDS}
        out["refresh_step"] = list(self.refresh_step)
        out["gamma"] = None if self.gamma is None else list(self.gamma)
        return out

    @property
    def avd(self) -> bool:
        return self.gamma is not None and self.cache_threshold > 0


def validate_config(config: dict[str, Any]) -> None:
    """Contract check of ``backend_kwargs.region_e`` (called from ``validate_benchmark_config``)."""
    if config["backend"] != "diffusers":
        raise ValueError("backend_kwargs.region_e is implemented by the diffusers backend only")
    if config.get("experiment_track") != "base":
        raise ValueError("backend_kwargs.region_e needs the base track (many steps with a guidance branch)")
    sampling = config["sampling_params"]
    if not sampling.get("guidance_scale", 1.0) > 1.0:
        raise ValueError("backend_kwargs.region_e keeps per-branch K/V caches and expects guidance_scale > 1")
    RegionESettings.from_config(config["backend_kwargs"]["region_e"], int(sampling["num_inference_steps"]))


def stage_plan(settings: RegionESettings, num_steps: int) -> tuple[list[str], list[int]]:
    """Kind of every step (``sts`` / ``arp`` / ``rags`` / ``refresh`` / ``sms``) and the 0-based jump boundaries."""
    if not settings.enabled:
        return ["sts"] * num_steps, []
    w, s = settings.warmup_step, num_steps - settings.post_step
    refresh = {r - 1 for r in settings.refresh_step}
    kinds = []
    for i in range(num_steps):
        if i < w - 1:
            kinds.append("sts")
        elif i == w - 1:
            kinds.append("arp")
        elif i >= s:
            kinds.append("sms")
        elif i in refresh:
            kinds.append("refresh")
        else:
            kinds.append("rags")
    return kinds, sorted(refresh) + [s]


def flux2_klein_sigmas(num_steps: int, image_seq_len: int) -> list[float]:
    """Sigmas of Flux2KleinPipeline (linspace + exponential dynamic shift with compute_empirical_mu)."""
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        mu = a2 * image_seq_len + b2
    else:
        m_200, m_10 = a2 * image_seq_len + b2, a1 * image_seq_len + b1
        a = (m_200 - m_10) / 190.0
        mu = a * num_steps + (m_200 - 200.0 * a)
    out = []
    for i in range(num_steps):
        s = 1.0 - i * (1.0 - 1.0 / num_steps) / (num_steps - 1) if num_steps > 1 else 1.0
        out.append(math.exp(mu) / (math.exp(mu) + (1.0 / s - 1.0)))
    return out


def sigma_mapped_schedule(num_steps: int, image_seq_len: int = 4096,
                          official: dict[str, Any] = OFFICIAL_FLUX_KONTEXT_28) -> dict[str, Any]:
    """Official 28-step stage boundaries moved to the same sigma on ``num_steps`` steps of this model's schedule."""
    s28, sn = flux2_klein_sigmas(28, image_seq_len), flux2_klein_sigmas(num_steps, image_seq_len)

    def nearest(index_28: int) -> int:
        return min(range(num_steps), key=lambda j: abs(sn[j] - s28[index_28]))

    arp = nearest(official["warmup_step"] - 1)
    refresh = [nearest(r - 1) + 1 for r in official["refresh_step"]]
    sms = nearest(28 - official["post_step"])
    return {"warmup_step": arp + 1, "refresh_step": refresh, "post_step": num_steps - sms}


# --------------------------------------------------------------------------- pure math (official utils.py)
def remove_scattered_points(mask: Any) -> Any:
    """Official ``remove_scattered_points``: erosion (3x3 cross) then dilation (5x5 square), zero padding."""
    import torch
    import torch.nn.functional as F

    image = mask.float()[None, None]
    cross = torch.zeros(1, 1, 3, 3, device=mask.device)
    cross[0, 0, 1, :] = 1
    cross[0, 0, :, 1] = 1
    eroded = (F.conv2d(image, cross, padding=1) == cross.sum()).float()
    square = torch.ones(1, 1, 5, 5, device=mask.device)
    return (F.conv2d(eroded, square, padding=2) > 0)[0, 0]


def partition(x0: Any, reference: Any, threshold: float, rows: int, cols: int,
              erosion_dilation: bool) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Official ``token_selector`` (cosine): edited where ``cos(x0, ref) <= threshold``; batch size 1."""
    import torch
    import torch.nn.functional as F

    if x0.shape[0] != 1 or x0.shape[1] != rows * cols or reference.shape[1] != rows * cols:
        raise ValueError("partition expects one image whose tokens match the grid")
    similarity = torch.sum(F.normalize(x0, dim=-1) * F.normalize(reference, dim=-1), dim=-1)[0]
    raw = similarity <= threshold
    mask = remove_scattered_points(raw.reshape(rows, cols)).flatten() if erosion_dilation else raw
    index = torch.arange(rows * cols, device=x0.device)
    quantiles = torch.quantile(similarity.float(), torch.tensor([0.05, 0.25, 0.5, 0.75, 0.95], device=x0.device))
    info = {
        "edited_fraction_raw": float(raw.float().mean()),
        "edited_fraction": float(mask.float().mean()),
        "similarity_mean": float(similarity.float().mean()),
        "similarity_quantiles": [round(float(q), 4) for q in quantiles],
        # raw edited fraction (before the morphology) at other thresholds, for calibration
        "edited_fraction_raw_at": {f"{t:.2f}": round(float((similarity <= t).float().mean()), 4)
                                   for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.88, 0.93)},
    }
    return index[mask], index[~mask], similarity, info


def decay_ratio(gamma: Any, timesteps: Any, i: int) -> Any:
    """Eq. 7 as the official loop computes it: ``gamma[i-1] * (1 + (t_i - t_{i-1}) / 1000)``."""
    return gamma[i - 1] * (1 + (timesteps[i] - timesteps[i - 1]) / 1000)


class VelocityDecayCache:
    """AVDCache decision rule of the official denoising loop (Eq. 8 with threshold delta)."""

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold
        self.accumulate: Any = 1
        self.since_compute: Any = 1

    def decide(self, forced: bool, ratio: Any) -> bool:
        """True when the step reuses the cached velocity."""
        if forced or ratio is None or bool(ratio >= 1):
            self._reset()
            return False
        self.accumulate = self.accumulate * ratio
        if bool((1 - self.accumulate) > self.threshold):
            self._reset()
            return False
        self.since_compute = self.since_compute * ratio
        return True

    def _reset(self) -> None:
        self.accumulate = 1
        self.since_compute = 1


# --------------------------------------------------------------------------- attention processors
class AttnState:
    """What the attention processors do during one forward."""

    def __init__(self) -> None:
        self.capture: Callable[[int, Any, Any], None] | None = None  # (layer, img_k, img_v) after RoPE
        self.context: list[Any] | None = None  # per layer: (k, v) appended to every query
        self.txt_len = 0  # text rows at the front of the single-stream sequence


class RegionEDoubleAttnProcessor:
    """Copy of diffusers 0.38 ``Flux2AttnProcessor`` with K/V capture and append hooks (idle: same operations)."""

    def __init__(self, base: Any, state: AttnState, layer: int) -> None:
        self.base, self.state, self.layer = base, state, layer

    def __call__(self, attn: Any, hidden_states: Any, encoder_hidden_states: Any = None, attention_mask: Any = None,
                 image_rotary_emb: Any = None) -> Any:
        import torch
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.embeddings import apply_rotary_emb
        from diffusers.models.transformers.transformer_flux2 import _get_qkv_projections

        query, key, value, encoder_query, encoder_key, encoder_value = _get_qkv_projections(
            attn, hidden_states, encoder_hidden_states)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if attn.added_kv_proj_dim is not None:
            encoder_query = encoder_query.unflatten(-1, (attn.heads, -1))
            encoder_key = encoder_key.unflatten(-1, (attn.heads, -1))
            encoder_value = encoder_value.unflatten(-1, (attn.heads, -1))
            encoder_query = attn.norm_added_q(encoder_query)
            encoder_key = attn.norm_added_k(encoder_key)
            query = torch.cat([encoder_query, query], dim=1)
            key = torch.cat([encoder_key, key], dim=1)
            value = torch.cat([encoder_value, value], dim=1)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        txt = encoder_hidden_states.shape[1] if encoder_hidden_states is not None else 0
        if self.state.capture is not None:
            self.state.capture(self.layer, key[:, txt:], value[:, txt:])
        if self.state.context is not None:
            context_key, context_value = self.state.context[self.layer]
            key = torch.cat([key, context_key], dim=1)
            value = torch.cat([value, context_value], dim=1)

        hidden_states = dispatch_attention_fn(query, key, value, attn_mask=attention_mask,
                                              backend=self.base._attention_backend,
                                              parallel_config=self.base._parallel_config)
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        if encoder_hidden_states is not None:
            encoder_hidden_states, hidden_states = hidden_states.split_with_sizes(
                [encoder_hidden_states.shape[1], hidden_states.shape[1] - encoder_hidden_states.shape[1]], dim=1)
            encoder_hidden_states = attn.to_add_out(encoder_hidden_states)
        hidden_states = attn.to_out[0](hidden_states)
        hidden_states = attn.to_out[1](hidden_states)
        if encoder_hidden_states is not None:
            return hidden_states, encoder_hidden_states
        return hidden_states


class RegionESingleAttnProcessor:
    """Copy of diffusers 0.38 ``Flux2ParallelSelfAttnProcessor`` with K/V capture and append hooks on the image rows."""

    def __init__(self, base: Any, state: AttnState, layer: int) -> None:
        self.base, self.state, self.layer = base, state, layer

    def __call__(self, attn: Any, hidden_states: Any, attention_mask: Any = None, image_rotary_emb: Any = None) -> Any:
        import torch
        from diffusers.models.attention_dispatch import dispatch_attention_fn
        from diffusers.models.embeddings import apply_rotary_emb

        hidden_states = attn.to_qkv_mlp_proj(hidden_states)
        qkv, mlp_hidden_states = torch.split(
            hidden_states, [3 * attn.inner_dim, attn.mlp_hidden_dim * attn.mlp_mult_factor], dim=-1)
        query, key, value = qkv.chunk(3, dim=-1)
        query = query.unflatten(-1, (attn.heads, -1))
        key = key.unflatten(-1, (attn.heads, -1))
        value = value.unflatten(-1, (attn.heads, -1))
        query = attn.norm_q(query)
        key = attn.norm_k(key)
        if image_rotary_emb is not None:
            query = apply_rotary_emb(query, image_rotary_emb, sequence_dim=1)
            key = apply_rotary_emb(key, image_rotary_emb, sequence_dim=1)

        txt = self.state.txt_len
        if self.state.capture is not None:
            self.state.capture(self.layer, key[:, txt:], value[:, txt:])
        if self.state.context is not None:
            context_key, context_value = self.state.context[self.layer]
            key = torch.cat([key, context_key], dim=1)
            value = torch.cat([value, context_value], dim=1)

        hidden_states = dispatch_attention_fn(query, key, value, attn_mask=attention_mask,
                                              backend=self.base._attention_backend,
                                              parallel_config=self.base._parallel_config)
        hidden_states = hidden_states.flatten(2, 3)
        hidden_states = hidden_states.to(query.dtype)
        mlp_hidden_states = attn.mlp_act_fn(mlp_hidden_states)
        hidden_states = torch.cat([hidden_states, mlp_hidden_states], dim=-1)
        return attn.to_out(hidden_states)


def install_processors(transformer: Any, state: AttnState) -> list[Any]:
    """Wrap every attention processor (double layers first, then single); returns the originals in that order."""
    originals = []
    layer = 0
    for blocks, cls in ((transformer.transformer_blocks, RegionEDoubleAttnProcessor),
                        (transformer.single_transformer_blocks, RegionESingleAttnProcessor)):
        for block in blocks:
            base = block.attn.processor
            base = base.base if isinstance(base, (RegionEDoubleAttnProcessor, RegionESingleAttnProcessor)) else base
            originals.append(base)
            block.attn.set_processor(cls(base, state, layer))
            layer += 1
    return originals


def restore_processors(transformer: Any, originals: list[Any]) -> None:
    blocks = list(transformer.transformer_blocks) + list(transformer.single_transformer_blocks)
    for block, base in zip(blocks, originals):
        block.attn.set_processor(base)


# --------------------------------------------------------------------------- transformer forward
def run_transformer(tr: Any, state: AttnState, kwargs: dict[str, Any], keep: Any = None, context: Any = None,
                    capture: Callable[[int, Any, Any], None] | None = None) -> Any:
    """Diffusers 0.38 ``Flux2Transformer2DModel.forward`` (no KV-cache mode, no guidance embedding) over image rows
    ``keep`` (all rows if None). ``context`` (per layer ``(k, v)``) is appended to every attention; ``capture``
    receives ``(layer, img_k, img_v)`` after RoPE."""
    import torch

    if kwargs.get("guidance") is not None or kwargs.get("kv_cache") is not None \
            or kwargs.get("kv_cache_mode") is not None or kwargs.get("joint_attention_kwargs"):
        raise ValueError("region_e supports neither guidance embeddings, the KV-cache modes nor attention kwargs")
    hidden_states = kwargs["hidden_states"]
    encoder_hidden_states = kwargs["encoder_hidden_states"]
    num_txt_tokens = encoder_hidden_states.shape[1]

    timestep = kwargs["timestep"].to(hidden_states.dtype) * 1000
    temb = tr.time_guidance_embed(timestep, None)
    double_stream_mod_img = tr.double_stream_modulation_img(temb)
    double_stream_mod_txt = tr.double_stream_modulation_txt(temb)
    single_stream_mod = tr.single_stream_modulation(temb)

    if keep is not None:
        hidden_states = hidden_states.index_select(1, keep)
    hidden_states = tr.x_embedder(hidden_states)
    encoder_hidden_states = tr.context_embedder(encoder_hidden_states)

    img_ids, txt_ids = kwargs["img_ids"], kwargs["txt_ids"]
    if img_ids.ndim == 3:
        img_ids = img_ids[0]
    if txt_ids.ndim == 3:
        txt_ids = txt_ids[0]
    image_rotary_emb = tr.pos_embed(img_ids)
    text_rotary_emb = tr.pos_embed(txt_ids)
    if keep is not None:  # RoPE positions of the full grid
        image_rotary_emb = (image_rotary_emb[0].index_select(0, keep), image_rotary_emb[1].index_select(0, keep))
    concat_rotary_emb = (
        torch.cat([text_rotary_emb[0], image_rotary_emb[0]], dim=0),
        torch.cat([text_rotary_emb[1], image_rotary_emb[1]], dim=0),
    )

    state.capture, state.context, state.txt_len = capture, context, num_txt_tokens
    try:
        for block in tr.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states, encoder_hidden_states=encoder_hidden_states,
                temb_mod_img=double_stream_mod_img, temb_mod_txt=double_stream_mod_txt,
                image_rotary_emb=concat_rotary_emb, joint_attention_kwargs=None)
        hidden_states = torch.cat([encoder_hidden_states, hidden_states], dim=1)
        for block in tr.single_transformer_blocks:
            hidden_states = block(hidden_states=hidden_states, encoder_hidden_states=None,
                                  temb_mod=single_stream_mod, image_rotary_emb=concat_rotary_emb,
                                  joint_attention_kwargs=None)
    finally:
        state.capture, state.context, state.txt_len = None, None, 0
    hidden_states = hidden_states[:, num_txt_tokens:, ...]
    hidden_states = tr.norm_out(hidden_states, temb)
    return tr.proj_out(hidden_states)


# --------------------------------------------------------------------------- controller
@dataclass
class _Request:
    num_target: int = 0
    num_reference: int = 0
    num_text: int = 0
    rows: int = 0
    cols: int = 0
    reference_grid: tuple[int, int] | None = None
    eligible: bool = False
    skip_reason: str | None = None
    reference_source: str | None = None
    kinds: list[str] = field(default_factory=list)
    boundaries: list[int] = field(default_factory=list)
    reference: Any = None  # reference latent on the target grid, at the ARP step
    edited: Any = None
    unedited: Any = None
    context_rows: Any = None  # image rows served from the K/V cache: unedited target + reference
    context: list[Any] = field(default_factory=lambda: [None, None])  # per branch: per layer (k, v)
    captures: list[Any] = field(default_factory=lambda: [None, None])
    velocity: Any = None  # guided velocity of the last computed step (full target)
    cached_output: Any = None
    decision: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    forwards: list[tuple[int, str, str, int]] = field(default_factory=list)  # (step, branch, type, image rows)
    velocity_norms: list[Any] = field(default_factory=list)


class RegionEController:
    """Attaches RegionE to a ``Flux2KleinPipeline`` (transformer forward + branch context + processors + scheduler)."""

    def __init__(self, pipeline: Any, settings: RegionESettings, num_steps: int, guidance_scale: float) -> None:
        if not guidance_scale > 1:
            raise ValueError("region_e expects classifier-free guidance (guidance_scale > 1)")
        self.pipeline = pipeline
        self.transformer = pipeline.transformer
        self.scheduler = pipeline.scheduler
        self.settings = settings
        self.num_steps = num_steps
        self._attn = AttnState()
        self._context_name: str | None = None
        self._gamma = None
        self._saved: dict[str, Any] = {}
        self._processors: list[Any] = []
        self._image: Any = None
        self.request: _Request | None = None
        self.reset()

    @classmethod
    def install(cls, pipeline: Any, raw: dict[str, Any], num_steps: int, guidance_scale: float) -> "RegionEController":
        controller = cls(pipeline, RegionESettings.from_config(raw, num_steps), num_steps, guidance_scale)
        controller._wrap()
        return controller

    def _wrap(self) -> None:
        tr, scheduler = self.transformer, self.scheduler
        self._saved = {"forward": tr.__dict__.get("forward"), "cache_context": tr.__dict__.get("cache_context"),
                       "step": scheduler.__dict__.get("step")}
        self._processors = install_processors(tr, self._attn)
        cache_context = tr.cache_context
        step_fn = scheduler.step
        controller = self

        def controlled(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError("region_e expects keyword arguments, as Flux2KleinPipeline passes them")
            return controller(**kwargs)

        @contextlib.contextmanager
        def named_context(name: str):
            previous, controller._context_name = controller._context_name, name
            try:
                with cache_context(name):
                    yield
            finally:
                controller._context_name = previous

        def controlled_step(model_output: Any, timestep: Any, sample: Any, *args: Any, **kwargs: Any) -> Any:
            return controller._step(step_fn, model_output, timestep, sample, *args, **kwargs)

        tr.forward = controlled
        tr.cache_context = named_context
        scheduler.step = controlled_step

    def close(self) -> None:
        """Undo every wrapper and drop every reference (pipeline, transformer, caches)."""
        tr, scheduler = self.transformer, self.scheduler
        if tr is not None:
            for name in ("forward", "cache_context"):
                if self._saved.get(name) is None:
                    tr.__dict__.pop(name, None)
                else:
                    setattr(tr, name, self._saved[name])
            restore_processors(tr, self._processors)
        if scheduler is not None:
            if self._saved.get("step") is None:
                scheduler.__dict__.pop("step", None)
            else:
                scheduler.step = self._saved["step"]
        self._saved, self._processors = {}, []
        self.pipeline = self.transformer = self.scheduler = None
        self.request, self._image, self._gamma = None, None, None

    def reset(self, image: Any = None) -> None:
        """Start a new image; ``image`` is the input image (re-encoded on the target grid when the grids differ)."""
        self._step_index = -1
        self._calls = {b: -1 for b in BRANCHES}
        self._step_calls = 0
        self._cached = False
        self._image = image
        self.request = _Request()
        self.avd = VelocityDecayCache(self.settings.cache_threshold)

    # ------------------------------------------------------------------ transformer side
    def __call__(self, **kwargs: Any) -> Any:
        branch = self._context_name
        if branch not in BRANCHES:
            raise RuntimeError(f"region_e: transformer called outside cache_context('cond'/'uncond') ({branch!r})")
        if branch == "cond":
            self._step_index += 1
        step = self._step_index
        if step < 0 or step >= self.num_steps or self._calls[branch] == step:
            raise RuntimeError(f"region_e: unexpected {branch} call at step {step}; was reset() called?")
        if branch == "uncond" and self._calls["cond"] != step:
            raise RuntimeError("region_e: an uncond call must follow the cond call of the same step")
        self._calls[branch] = step
        if branch == "cond":
            self._begin_step(step, kwargs)
        output = self._forward(step, BRANCHES.index(branch), kwargs)
        if kwargs.get("return_dict", True):
            from diffusers.models.transformers.transformer_flux2 import Flux2Transformer2DModelOutput

            return Flux2Transformer2DModelOutput(sample=output)
        return (output,)

    def _begin_step(self, step: int, kwargs: dict[str, Any]) -> None:
        req, s = self.request, self.settings
        if step == 0:
            self._setup_request(kwargs)
        sigma = float(self.scheduler.sigmas[step])
        if abs(float(kwargs["timestep"].flatten()[0]) - sigma) > 1e-2:
            raise RuntimeError(f"transformer timestep does not match scheduler sigma {sigma} at step {step}")
        kind = self._kind(step)
        # Official loop: steps <= warmup_step, refresh steps and SMS always compute and reset the accumulator.
        forced = kind != "rags" or not s.avd or step <= s.warmup_step
        ratio = None
        if not forced:
            if self._gamma is None:
                import torch

                self._gamma = torch.tensor(s.gamma, dtype=torch.float16)  # official dtype
            ratio = decay_ratio(self._gamma, self.scheduler.timesteps, step)
        self._cached = self.avd.decide(forced, ratio)
        record: dict[str, Any] = {"step": step, "kind": kind, "cached": self._cached}
        if ratio is not None:
            record["ratio"] = ratio
        req.steps.append(record)
        if self._cached:
            factor = self.avd.since_compute if s.cumulative_decay else ratio
            req.cached_output = req.velocity * factor

    def _kind(self, step: int) -> str:
        req = self.request
        if not req.eligible:
            return "sts"
        kind = req.kinds[step]
        if kind in ("rags", "refresh") and req.edited is None:
            raise RuntimeError("region-aware step before the partition")
        return kind

    def _setup_request(self, kwargs: dict[str, Any]) -> None:
        req, s = self.request, self.settings
        ids = kwargs["img_ids"]
        ids = ids[0] if ids.ndim == 3 else ids
        t = ids[:, 0]
        target = ids[t == 0]
        req.num_target = int(target.shape[0])
        req.rows, req.cols = int(target[:, 1].max()) + 1, int(target[:, 2].max()) + 1
        req.num_text = int(kwargs["encoder_hidden_states"].shape[1])
        req.num_reference = int(ids.shape[0]) - req.num_target
        others = sorted({int(v) for v in t.tolist()} - {0})
        if req.num_reference:
            ref = ids[t == REFERENCE_T]
            req.reference_grid = (int(ref[:, 1].max()) + 1, int(ref[:, 2].max()) + 1) if ref.shape[0] else None
        if not s.enabled:
            req.skip_reason = "disabled"
        elif kwargs["hidden_states"].shape[0] != 1:
            req.skip_reason = "batch size must be 1"
        elif req.num_target != req.rows * req.cols or not bool((t[: req.num_target] == 0).all()):
            req.skip_reason = "target tokens are not a full grid at the front of the image stream"
        elif others != [REFERENCE_T]:
            req.skip_reason = f"needs exactly one reference image, got image t coordinates {others}"
        elif len(self.scheduler.sigmas) != self.num_steps + 1:
            req.skip_reason = "scheduler schedule length does not match num_inference_steps"
        elif req.reference_grid != (req.rows, req.cols) and self._image is None:
            req.skip_reason = "reference grid differs from the target grid and no input image was given"
        else:
            req.eligible = True
            req.kinds, req.boundaries = stage_plan(s, self.num_steps)

    def _encode_reference(self, rows: int, cols: int, device: Any, dtype: Any) -> Any:
        """The input image on the target grid, through the pipeline's own preprocessing and VAE path.

        Plain resize to the target size (the processor's default mode). Not ``resize_mode="crop"``: diffusers'
        ``_resize_and_crop`` pastes an upscaled image off-centre onto a black canvas, so it only works when the size
        does not grow (the pipeline uses it at the image's own size only)."""
        pipe = self.pipeline
        scale = pipe.vae_scale_factor * 2
        image = pipe.image_processor.preprocess(self._image, height=rows * scale, width=cols * scale)
        latent = pipe._encode_vae_image(image=image.to(device=device, dtype=pipe.vae.dtype), generator=None)
        return pipe._pack_latents(latent).to(device=device, dtype=dtype)

    def _forward(self, step: int, branch: int, kwargs: dict[str, Any]) -> Any:
        req = self.request
        kind = self._kind(step)
        name = BRANCHES[branch]
        if kind == "rags":
            if self._cached:
                req.forwards.append((step, name, "cached", 0))
                return req.cached_output
            return self._compact(step, branch, kwargs)
        capture = None
        if kind == "arp":
            capture = self._keep_all(branch)
            if branch == 0:
                n = req.num_target
                if req.reference_grid == (req.rows, req.cols):
                    req.reference = kwargs["hidden_states"][:, n: 2 * n]
                    req.reference_source = "sequence"
                else:
                    hidden = kwargs["hidden_states"]
                    req.reference = self._encode_reference(req.rows, req.cols, hidden.device, hidden.dtype)
                    req.reference_source = "encoded_at_target_grid"
        elif kind == "refresh":
            capture = self._replace(branch)
        output = run_transformer(self.transformer, self._attn, kwargs, capture=capture)
        req.forwards.append((step, name, "full", int(kwargs["hidden_states"].shape[1])))
        return output

    def _compact(self, step: int, branch: int, kwargs: dict[str, Any]) -> Any:
        req = self.request
        if req.edited.numel() == 0:  # nothing to generate; the text stream alone cannot change the output
            req.forwards.append((step, BRANCHES[branch], "empty", 0))
            return req.velocity
        output = run_transformer(self.transformer, self._attn, kwargs, keep=req.edited, context=req.context[branch])
        req.forwards.append((step, BRANCHES[branch], "compact", int(req.edited.numel())))
        full = req.velocity[:, : req.num_target].clone()  # filler for the unedited rows; the scheduler ignores them
        full.index_copy_(1, req.edited, output.to(full.dtype))
        return full

    def _keep_all(self, branch: int) -> Callable[..., None]:
        store: dict[int, Any] = {}
        self.request.captures[branch] = store

        def keep(layer: int, img_k: Any, img_v: Any) -> None:
            store[layer] = (img_k, img_v)

        return keep

    def _replace(self, branch: int) -> Callable[..., None]:
        req = self.request
        store, rows = req.context[branch], req.context_rows

        def replace(layer: int, img_k: Any, img_v: Any) -> None:
            store[layer] = (img_k.index_select(1, rows), img_v.index_select(1, rows))

        return replace

    # ------------------------------------------------------------------ scheduler side
    def _step(self, step_fn: Callable[..., Any], model_output: Any, timestep: Any, sample: Any, *args: Any,
              **kwargs: Any) -> Any:
        if args or kwargs.get("return_dict", True) or set(kwargs) - {"return_dict"}:
            raise RuntimeError("region_e expects scheduler.step(noise_pred, t, latents, return_dict=False)")
        i = self._step_calls
        self._step_calls += 1
        if self.scheduler.step_index not in (None, i):
            raise RuntimeError(f"scheduler step_index {self.scheduler.step_index} != region_e step {i}")
        if self._calls["uncond"] != i or self._calls["cond"] != i:
            raise RuntimeError(f"region_e: step {i} did not run both guidance branches")
        out = step_fn(model_output, timestep, sample, return_dict=False)[0]  # exact Euler for every row
        out = self._after_step(i, model_output, sample, out)
        if i == self.num_steps - 1:
            self._release()
        return (out,)

    def _after_step(self, i: int, model_output: Any, sample: Any, out: Any) -> Any:
        import torch

        req = self.request
        req.velocity_norms.append(torch.linalg.vector_norm(model_output.float()))
        kind = self._kind(i)
        cached = bool(req.steps and req.steps[-1]["step"] == i and req.steps[-1]["cached"])
        if not cached:
            req.velocity = model_output  # official: ``cache = noise_pred`` on computed steps only
        if kind == "arp":
            self._decide(i, model_output, sample)
        if kind in ("arp", "refresh"):
            target = next(b for b in req.boundaries if b > i)
            sigmas = self.scheduler.sigmas
            # Official RegionEFlowMatchEulerDiscreteScheduler: sample (fp32) + dt_direct * v, cast back.
            jumped = (sample.to(torch.float32) + (sigmas[target] - sigmas[i]) * model_output).to(model_output.dtype)
            out = out.clone()
            out.index_copy_(1, req.unedited, jumped.index_select(1, req.unedited))
        elif kind == "rags":
            out = out.clone()
            out.index_copy_(1, req.unedited, sample.index_select(1, req.unedited))
        return out

    def _decide(self, i: int, model_output: Any, sample: Any) -> None:
        import torch

        req, s = self.request, self.settings
        sigmas = self.scheduler.sigmas
        x0 = sample.to(torch.float32) + (sigmas[-1] - sigmas[i]) * model_output  # official dt_final
        edited, unedited, _, info = partition(x0, req.reference, s.threshold, req.rows, req.cols, s.erosion_dilation)
        info["edited_tokens"] = int(edited.numel())
        req.decision = info
        req.edited, req.unedited = edited, unedited
        n = req.num_target
        req.context_rows = torch.cat([unedited, torch.arange(n, n + req.num_reference, device=unedited.device)])
        for branch in (0, 1):
            capture = req.captures[branch]
            layers = len(self._processors)
            if capture is None or sorted(capture) != list(range(layers)):
                raise RuntimeError("K/V capture incomplete at the partition step")
            context = []
            for layer in range(layers):
                img_k, img_v = capture.pop(layer)  # free as we go
                context.append((img_k.index_select(1, req.context_rows), img_v.index_select(1, req.context_rows)))
            req.context[branch] = context
        req.captures = [None, None]
        req.reference = None

    def _release(self) -> None:
        req = self.request
        req.context, req.captures, req.velocity, req.cached_output, req.reference = [None, None], [None, None], None, None, None

    # ------------------------------------------------------------------ telemetry
    def report(self) -> dict[str, Any]:
        req = self.request
        counts = {"full": 0, "compact": 0, "cached": 0, "empty": 0}
        computed = 0
        for _, _, kind, rows in req.forwards:
            counts[kind] += 1
            computed += rows
        image_tokens = req.num_target + req.num_reference
        dense = 2 * self.num_steps * image_tokens
        schedule = "".join({"sts": "D", "arp": "A", "rags": "r", "refresh": "F", "sms": "S"}[r["kind"]]
                           if not r["cached"] else "c" for r in req.steps)
        return {
            "settings": self.settings.to_dict(),
            "eligible": req.eligible,
            "skip_reason": req.skip_reason,
            "reference_source": req.reference_source,
            "decision": req.decision,
            "num_target_tokens": req.num_target,
            "num_reference_tokens": req.num_reference,
            "num_text_tokens": req.num_text,
            "target_grid": [req.rows, req.cols],
            "reference_grid": list(req.reference_grid) if req.reference_grid else None,
            "full_forwards": counts["full"],
            "compact_forwards": counts["compact"],
            "cached_forwards": counts["cached"],
            "empty_forwards": counts["empty"],
            "image_tokens_computed": computed,
            "image_tokens_dense": dense,
            "image_token_fraction": computed / dense if dense else None,
            "schedule": schedule,
            "velocity_norms": [float(v) for v in req.velocity_norms],
            "timesteps": [float(t) for t in self.scheduler.timesteps] if self.scheduler is not None else None,
        }
