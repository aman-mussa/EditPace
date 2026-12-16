"""RegionE (arXiv 2510.25590, ICLR 2026) for Qwen-Image-Edit-2511 with true CFG, on Diffusers.

Follows the official code (github.com/Peyton-Chen/RegionE, commit df66d2e,
``RegionE/QwenImageEditPlus/{inplace,utils}.py``, written for Qwen-Image-Edit-2509 and
28 steps). With ``N`` steps, ``W = warmup_step``, ``P = post_step`` and the 1-based
``refresh_step`` list:

* Stabilization stage (STS): steps ``0 .. W-1`` run the dense model. At step ``W-1``
  every attention layer caches the image-stream K/V (target + reference, per CFG branch).
* Adaptive region partition (ARP), after step ``W-1``: the one-step estimate
  ``x0 = x - sigma * v`` is compared token-wise with the reference latent;
  ``cos(x0, ref) <= threshold`` marks a token *edited*, then the mask is eroded with a
  3x3 cross and dilated with a 5x5 square (``erosion_dilation``). The partition is fixed
  for the rest of the run.
* Region-aware generation stage (RAGS), steps ``W .. N-P-1``: unedited tokens jump in one
  Euler step from ``sigma_{W-1}`` to the next boundary (each refresh step, then the start
  of SMS) with the velocity of the step before, and are held there. Edited tokens are the
  only image queries of the DiT; text stays live; every attention layer attends to
  ``[text K/V, edited K/V, cached K/V of unedited target + reference tokens]``
  (Region-Instruction KV cache, Eq. 6).
* Forced steps (``refresh_step``) run the dense model on the reassembled latent, renew
  the K/V cache and re-estimate the unedited tokens to the next boundary.
* Adaptive velocity decay cache (AVDCache, Eq. 7-9) on RAGS steps: with
  ``ratio_i = gamma[i-1] * (1 - (sigma_{i-1} - sigma_i))`` the controller accumulates
  ``prod ratio`` since the last computed step and skips the DiT (both CFG branches)
  while ``1 - prod <= cache_threshold``, returning ``v_cached * ratio_i``. Like the
  official code (and unlike Eq. 9, which multiplies all ratios), the cached velocity is
  scaled by the current step's ratio only; ``cumulative_decay`` switches to Eq. 9.
* Smooth stage (SMS): the last ``P`` steps run the dense model on the full image.

How it plugs into the stock QwenImageEditPlusPipeline (the official code replaces the
pipeline class and scheduler instead):

* ``transformer.forward`` is replaced by the controller (cond / uncond told apart by call
  parity, like :mod:`freeze_plan`); it runs its own copy of the Diffusers 0.38 forward so
  it can keep only the edited rows (with their full-grid RoPE positions and the 2511
  ``zero_cond_t`` modulation index) and capture / append K/V through
  :class:`freeze_plan.FreezeAttnProcessor`. RAGS outputs are scattered into a full-size
  velocity whose unedited rows are a filler the scheduler ignores; a cached step returns
  the same tensor for both branches, so CFG and the per-token rescale leave it unchanged.
* ``scheduler.step`` is wrapped: it always runs the original Euler step (exact for edited
  tokens), then overwrites the unedited rows with the one-step jump (ARP / refresh steps,
  same arithmetic as the official scheduler) or with the held latent (other RAGS steps).

2511 differences handled here: ``zero_cond_t`` (reference rows are modulated with t = 0;
compact forwards contain target rows only), true CFG = 4 with two branch caches (as the
official code: ``k_cache_even`` / ``k_cache_odd``), 40 steps (stage boundaries and the
decay factors ``gamma`` must be set for the schedule).
"""
from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .backends.hooks import FORWARD, QWEN, DiffusersHook, register_hook
from .backends.sections import Tag, settings_fields
from .freeze_plan import FreezeAttnProcessor, _AttnState

# Official defaults for Qwen-Image-Edit(-Plus), 28 steps (RegionE/tool/RegionE.py).
OFFICIAL_28 = {"warmup_step": 6, "post_step": 2, "refresh_step": [16], "threshold": 0.80,
               "cache_threshold": 0.03, "erosion_dilation": True}
# Official decay factors for Qwen-Image-Edit-2509, 28 steps (RegionE/QwenImageEditPlus/inplace.py).
OFFICIAL_GAMMA_2509_28 = (1.0186, 1.0241, 1.0236, 1.0205, 1.0298, 1.0221, 1.0248, 1.0246, 1.0269, 1.0275,
                          1.0323, 1.0311, 1.0298, 1.0353, 1.0343, 1.0397, 1.0387, 1.0393, 1.0404, 1.0458,
                          1.0507, 1.0418, 1.0518, 1.0426, 1.0311, 1.0068, 0.7628)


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
    threshold: float = 0.80
    cache_threshold: float = 0.03
    erosion_dilation: bool = True
    gamma: tuple[float, ...] | None = None
    cumulative_decay: bool = False
    rikv: bool = True
    save_maps: bool = False

    FIELDS = ("enabled", "warmup_step", "post_step", "refresh_step", "threshold", "cache_threshold",
              "erosion_dilation", "gamma", "cumulative_decay", "rikv", "save_maps")

    @classmethod
    def from_config(cls, raw: dict[str, Any], num_steps: int) -> "RegionESettings":
        if not isinstance(raw, dict):
            raise ValueError("region_e must be an object")
        unknown = set(raw) - set(cls.FIELDS)
        if unknown:
            raise ValueError(f"Unknown region_e fields: {sorted(unknown)}")
        for key in ("enabled", "erosion_dilation", "cumulative_decay", "rikv", "save_maps"):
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
        # The official assertions (QwenImageEditPlusManager.set_parameters); a disabled controller has no schedule.
        if enabled and refresh and not (min(refresh) > warmup + 1 and max(refresh) <= num_steps - post - 1):
            raise ValueError(f"region_e.refresh_step must lie in ({warmup + 1}, {num_steps - post - 1}]")
        if any(b - a == 1 for a, b in zip(refresh, refresh[1:])) or len(set(refresh)) != len(refresh):
            raise ValueError("region_e.refresh_step entries must not be adjacent or repeated")
        if enabled and warmup >= num_steps - post:
            raise ValueError("region_e.warmup_step must leave at least one region-aware step")
        threshold = raw.get("threshold", 0.80)
        cache_threshold = raw.get("cache_threshold", 0.03)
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
        return cls(
            enabled=enabled,
            warmup_step=warmup,
            post_step=post,
            refresh_step=tuple(refresh),
            threshold=float(threshold),
            cache_threshold=float(cache_threshold),
            erosion_dilation=raw.get("erosion_dilation", True),
            gamma=gamma,
            cumulative_decay=raw.get("cumulative_decay", False),
            rikv=raw.get("rikv", True),
            save_maps=raw.get("save_maps", False),
        )

    def to_dict(self) -> dict[str, Any]:
        out = {name: getattr(self, name) for name in self.FIELDS}
        out["refresh_step"] = list(self.refresh_step)
        out["gamma"] = None if self.gamma is None else list(self.gamma)
        return out

    @property
    def avd(self) -> bool:
        return self.gamma is not None and self.cache_threshold > 0


def stage_plan(settings: RegionESettings, num_steps: int) -> tuple[list[str], list[int]]:
    """Kind of every step and the jump boundaries (0-based) of the unedited tokens.

    Kinds: ``sts`` dense, ``arp`` dense + K/V capture + partition, ``rags`` edited tokens
    only, ``refresh`` dense + K/V renewal, ``sms`` dense. Boundaries are the indices the
    unedited tokens are moved to: every refresh step, then the first SMS step.
    """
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


# --------------------------------------------------------------------------- pure math (official utils.py)
def _cross_kernel(device: Any) -> Any:
    import torch

    kernel = torch.zeros(1, 1, 3, 3, device=device)
    kernel[0, 0, 1, :] = 1
    kernel[0, 0, :, 1] = 1
    return kernel


def remove_scattered_points(mask: Any) -> Any:
    """Official ``remove_scattered_points``: erosion (3x3 cross) then dilation (5x5 square), zero padding."""
    import torch
    import torch.nn.functional as F

    image = mask.float()[None, None]
    cross = _cross_kernel(mask.device)
    eroded = (F.conv2d(image, cross, padding=1) == cross.sum()).float()
    square = torch.ones(1, 1, 5, 5, device=mask.device)
    return (F.conv2d(eroded, square, padding=2) > 0)[0, 0]


def partition(x0: Any, reference: Any, threshold: float, rows: int, cols: int,
              erosion_dilation: bool) -> tuple[Any, Any, Any, dict[str, Any]]:
    """Official ``token_selector`` (cosine): edited where ``cos(x0, ref) <= threshold``, batch size 1.

    Returns (edited rows, unedited rows, similarity [rows*cols], info), rows in ascending order.
    """
    import torch
    import torch.nn.functional as F

    if x0.shape[0] != 1 or x0.shape[1] != rows * cols:
        raise ValueError("partition expects one image whose tokens match the grid")
    similarity = torch.sum(F.normalize(x0, dim=-1) * F.normalize(reference, dim=-1), dim=-1)[0]
    raw = similarity <= threshold
    mask = remove_scattered_points(raw.reshape(rows, cols)).flatten() if erosion_dilation else raw
    index = torch.arange(rows * cols, device=x0.device)
    info = {
        "edited_fraction_raw": float(raw.float().mean()),
        "edited_fraction": float(mask.float().mean()),
        "similarity_median": float(similarity.median()),
        "similarity_mean": float(similarity.float().mean()),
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
        self.since_compute: Any = 1  # product of the ratios of the cached steps since the last compute

    def decide(self, forced: bool, ratio: Any) -> bool:
        """True when step i reuses the cached velocity."""
        if forced or ratio is None:
            self._reset()
            return False
        if bool(ratio >= 1):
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


# --------------------------------------------------------------------------- transformer forward
def run_transformer(tr: Any, attn: _AttnState, kwargs: dict[str, Any], keep: Any = None, context: Any = None,
                    capture: Callable[..., None] | None = None) -> Any:
    """The transformer forward of diffusers 0.38 over image rows ``keep`` (all rows if None).

    ``keep`` must be target rows only (2511 ``zero_cond_t``: they all use the t modulation).
    ``context`` (per layer ``(k, v)``) is appended to every attention; ``capture`` receives
    ``(layer, txt_k, txt_v, img_k, img_v)`` after RoPE.
    """
    import torch
    from diffusers.models.transformers.transformer_qwenimage import compute_text_seq_len_from_mask

    if kwargs.get("guidance") is not None or kwargs.get("controlnet_block_samples") is not None:
        raise ValueError("region_e does not support guidance embeddings or ControlNet")
    hidden_states = kwargs["hidden_states"]
    if keep is not None:
        hidden_states = hidden_states.index_select(1, keep)
    hidden_states = tr.img_in(hidden_states)

    timestep = kwargs["timestep"].to(hidden_states.dtype)
    img_shapes = kwargs["img_shapes"]
    if tr.zero_cond_t:
        timestep = torch.cat([timestep, timestep * 0], dim=0)
        if keep is None:
            modulate_index = torch.tensor(
                [[0] * math.prod(sample[0]) + [1] * sum([math.prod(s) for s in sample[1:]]) for sample in img_shapes],
                device=timestep.device,
                dtype=torch.int,
            )
        else:
            modulate_index = torch.zeros((1, keep.numel()), device=timestep.device, dtype=torch.int)
    else:
        modulate_index = None

    encoder_hidden_states = tr.txt_norm(kwargs["encoder_hidden_states"])
    encoder_hidden_states = tr.txt_in(encoder_hidden_states)
    text_seq_len, _, encoder_mask = compute_text_seq_len_from_mask(
        encoder_hidden_states, kwargs.get("encoder_hidden_states_mask")
    )
    temb = tr.time_text_embed(timestep, hidden_states, kwargs.get("additional_t_cond"))
    img_freqs, txt_freqs = tr.pos_embed(img_shapes, max_txt_seq_len=text_seq_len, device=hidden_states.device)
    if keep is not None:
        img_freqs = img_freqs.index_select(0, keep)  # RoPE positions of the full grid
    image_rotary_emb = (img_freqs, txt_freqs)

    block_kwargs = dict(kwargs.get("attention_kwargs") or {})
    if encoder_mask is not None:
        batch_size, image_seq_len = hidden_states.shape[:2]
        extra = 0 if context is None else context[0][0].shape[1]
        image_mask = torch.ones((batch_size, image_seq_len + extra), dtype=torch.bool, device=hidden_states.device)
        block_kwargs["attention_mask"] = torch.cat([encoder_mask, image_mask], dim=1)[:, None, None, :]

    attn.capture, attn.context = capture, context
    try:
        for block in tr.transformer_blocks:
            encoder_hidden_states, hidden_states = block(
                hidden_states=hidden_states,
                encoder_hidden_states=encoder_hidden_states,
                encoder_hidden_states_mask=None,
                temb=temb,
                image_rotary_emb=image_rotary_emb,
                joint_attention_kwargs=block_kwargs,
                modulate_index=modulate_index,
            )
    finally:
        attn.capture, attn.context = None, None

    if tr.zero_cond_t:
        temb = temb.chunk(2, dim=0)[0]
    hidden_states = tr.norm_out(hidden_states, temb)
    return tr.proj_out(hidden_states)


# --------------------------------------------------------------------------- controller
@dataclass
class _Request:
    num_target: int = 0
    rows: int = 0
    cols: int = 0
    eligible: bool = False
    skip_reason: str | None = None
    kinds: list[str] = field(default_factory=list)
    boundaries: list[int] = field(default_factory=list)
    reference: Any = None  # reference latent at the ARP step
    edited: Any = None
    unedited: Any = None
    context_rows: Any = None  # image-stream rows served from the K/V cache: unedited target + reference
    context: list[Any] = field(default_factory=lambda: [None, None])  # per branch: per layer (k, v)
    captures: list[Any] = field(default_factory=lambda: [None, None])
    velocity: Any = None  # AVDCache: guided velocity of the last computed step (full target)
    cached_output: Any = None  # what both branches return on a cached step
    decision: dict[str, Any] = field(default_factory=dict)
    maps: dict[str, Any] = field(default_factory=dict)
    steps: list[dict[str, Any]] = field(default_factory=list)
    velocity_norms: list[Any] = field(default_factory=list)


class RegionEController:
    def __init__(self, transformer: Any, scheduler: Any, settings: RegionESettings, true_cfg_scale: float,
                 num_steps: int) -> None:
        if true_cfg_scale <= 1:
            raise ValueError("region_e expects true CFG (true_cfg_scale > 1)")
        self.transformer = transformer
        self.scheduler = scheduler
        self.settings = settings
        self.num_steps = num_steps
        self._attn = _AttnState()
        for layer, block in enumerate(transformer.transformer_blocks):
            base = block.attn.processor
            base = base.base if isinstance(base, FreezeAttnProcessor) else base
            block.attn.set_processor(FreezeAttnProcessor(base, self._attn, layer))
        self._gamma = None
        self.reset()

    @staticmethod
    def settings_for(raw: dict[str, Any], sampling_params: dict[str, Any]) -> RegionESettings:
        """The settings install uses, parsed without the pipeline (also the hook's preflight check)."""
        return RegionESettings.from_config(raw, int(sampling_params["num_inference_steps"]))

    @classmethod
    def install(cls, pipeline: Any, raw: dict[str, Any], sampling_params: dict[str, Any]) -> "RegionEController":
        steps = int(sampling_params["num_inference_steps"])
        settings = cls.settings_for(raw, sampling_params)
        controller = cls(pipeline.transformer, pipeline.scheduler, settings, sampling_params["true_cfg_scale"], steps)
        pipeline.transformer.forward = controller.wrap_forward(pipeline.transformer.forward)
        pipeline.scheduler.step = controller.wrap_step(pipeline.scheduler.step)
        return controller

    def reset(self) -> None:
        self._calls = 0
        self._step_calls = 0
        self._cached = False
        self.request = _Request()
        self.avd = VelocityDecayCache(self.settings.cache_threshold)

    # ------------------------------------------------------------------ transformer side
    def wrap_forward(self, forward: Callable[..., Any]) -> Callable[..., Any]:
        del forward  # the controller runs its own copy of the forward

        def controlled(*args: Any, **kwargs: Any) -> Any:
            if args:
                raise TypeError("region_e expects keyword arguments, as QwenImageEditPlusPipeline passes them")
            return self(**kwargs)

        return controlled

    def __call__(self, **kwargs: Any) -> Any:
        step, branch = divmod(self._calls, 2)
        self._calls += 1
        if step >= self.num_steps:
            raise RuntimeError("more transformer calls than 2 x num_inference_steps; is true CFG enabled?")
        if branch == 0:
            self._begin_step(step, kwargs)
        output = self._forward(step, branch, kwargs)
        if kwargs.get("return_dict", True):
            from diffusers.models.modeling_outputs import Transformer2DModelOutput

            return Transformer2DModelOutput(sample=output)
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
            record["error"] = 1 - self.avd.accumulate if self._cached else None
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
        shapes = kwargs["img_shapes"][0]
        req.num_target = int(math.prod(shapes[0]))
        _, req.rows, req.cols = shapes[0]
        if not s.enabled:
            req.skip_reason = "disabled"
        elif len(shapes) != 2 or tuple(shapes[1]) != tuple(shapes[0]):
            req.skip_reason = f"needs exactly one reference image on the target grid, got {shapes}"
        elif kwargs["hidden_states"].shape[0] != 1:
            req.skip_reason = "batch size must be 1"
        elif len(self.scheduler.sigmas) != self.num_steps + 1:
            req.skip_reason = "scheduler schedule length does not match num_inference_steps"
        else:
            req.eligible = True
            req.kinds, req.boundaries = stage_plan(s, self.num_steps)

    def _forward(self, step: int, branch: int, kwargs: dict[str, Any]) -> Any:
        req = self.request
        kind = self._kind(step)
        record = req.steps[-1]
        if kind == "rags":
            if self._cached:
                return req.cached_output
            return self._compact(branch, kwargs, record)
        capture = None
        if kind == "arp":
            capture = self._keep_all(branch)
            if branch == 0:
                req.reference = kwargs["hidden_states"][:, req.num_target: 2 * req.num_target]
        elif kind == "refresh" and self.settings.rikv:
            capture = self._replace(branch)
        output = run_transformer(self.transformer, self._attn, kwargs, capture=capture)
        record.setdefault("query_rows", []).append(int(kwargs["hidden_states"].shape[1] + kwargs["encoder_hidden_states"].shape[1]))
        return output

    def _compact(self, branch: int, kwargs: dict[str, Any], record: dict[str, Any]) -> Any:
        req = self.request
        n = req.num_target
        if req.edited.numel() == 0:  # nothing to generate; the text stream alone cannot change the output
            record["empty"] = True
            return req.velocity
        output = run_transformer(self.transformer, self._attn, kwargs, keep=req.edited, context=req.context[branch])
        record.setdefault("query_rows", []).append(int(req.edited.numel() + kwargs["encoder_hidden_states"].shape[1]))
        full = req.velocity[:, :n].clone()  # filler for the unedited rows; the wrapped scheduler ignores them
        full.index_copy_(1, req.edited, output.to(full.dtype))
        return full

    def _keep_all(self, branch: int) -> Callable[..., None]:
        store: list[Any] = [None] * len(self.transformer.transformer_blocks)
        self.request.captures[branch] = store

        def keep(layer: int, txt_k: Any, txt_v: Any, img_k: Any, img_v: Any) -> None:
            store[layer] = (img_k, img_v)

        return keep

    def _replace(self, branch: int) -> Callable[..., None]:
        req = self.request
        store = req.context[branch]
        rows = req.context_rows

        def replace(layer: int, txt_k: Any, txt_v: Any, img_k: Any, img_v: Any) -> None:
            store[layer] = (img_k.index_select(1, rows), img_v.index_select(1, rows))

        return replace

    # ------------------------------------------------------------------ scheduler side
    def wrap_step(self, step_fn: Callable[..., Any]) -> Callable[..., Any]:
        def controlled_step(model_output: Any, timestep: Any, sample: Any, *args: Any, **kwargs: Any) -> Any:
            if args or kwargs.get("return_dict", True) or set(kwargs) - {"return_dict"}:
                raise RuntimeError("region_e expects scheduler.step(noise_pred, t, latents, return_dict=False)")
            i = self._step_calls
            self._step_calls += 1
            if self.scheduler.step_index not in (None, i):
                raise RuntimeError(f"scheduler step_index {self.scheduler.step_index} != region_e step {i}")
            out = step_fn(model_output, timestep, sample, return_dict=False)[0]  # exact Euler for every row
            out = self._after_step(i, model_output, sample, out)
            if i == self.num_steps - 1:
                self._release()
            return (out,)

        return controlled_step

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
        edited, unedited, similarity, info = partition(x0, req.reference, s.threshold, req.rows, req.cols,
                                                      s.erosion_dilation)
        info["edited_tokens"] = int(edited.numel())
        req.decision = info
        req.edited, req.unedited = edited, unedited
        n = req.num_target
        req.context_rows = torch.cat([unedited, torch.arange(n, 2 * n, device=unedited.device)])
        if s.save_maps:
            req.maps["similarity"] = similarity.to(torch.float16).cpu().numpy()
            mask = torch.zeros(n, dtype=torch.bool, device=edited.device)
            mask[edited] = True
            req.maps["edited"] = mask.cpu().numpy()
        for branch in (0, 1):
            capture = req.captures[branch]
            if capture is None or any(item is None for item in capture):
                raise RuntimeError("K/V capture incomplete at the partition step")
            context = []
            for layer in range(len(capture)):
                img_k, img_v = capture[layer]
                capture[layer] = None  # free as we go
                context.append((img_k.index_select(1, req.context_rows), img_v.index_select(1, req.context_rows)))
            req.context[branch] = context if s.rikv else None
        req.captures = [None, None]
        req.reference = None

    def _release(self) -> None:
        req = self.request
        req.context, req.captures, req.velocity, req.cached_output, req.reference = [None, None], [None, None], None, None, None

    # ------------------------------------------------------------------ telemetry
    def report(self, output_dir: Path | None = None) -> dict[str, Any]:
        req = self.request
        steps = []
        full = compact = cached = empty = 0
        query_fraction = []
        full_rows = None
        for record in req.steps:
            rows = record.get("query_rows") or []
            if record["kind"] != "rags" and rows:
                full_rows = full_rows or rows[0]
        for record in req.steps:
            kind = record["kind"]
            rows = record.get("query_rows") or []
            if record.get("cached"):
                cached += 2
            elif record.get("empty"):
                empty += 2
            elif kind == "rags":
                compact += len(rows)
                if full_rows:
                    query_fraction.extend(r / full_rows for r in rows)
            else:
                full += len(rows)
            entry = {"step": record["step"], "kind": kind, "cached": bool(record.get("cached"))}
            if "ratio" in record:
                entry["ratio"] = float(record["ratio"])
            if record.get("error") is not None:
                entry["error"] = float(record["error"])
            steps.append(entry)
        summary: dict[str, Any] = {
            "settings": self.settings.to_dict(),
            "eligible": req.eligible,
            "skip_reason": req.skip_reason,
            "decision": req.decision,
            "num_target_tokens": req.num_target,
            "full_forwards": full,
            "compact_forwards": compact,
            "cached_forwards": cached,
            "empty_forwards": empty,
            "query_fraction_compact": sum(query_fraction) / len(query_fraction) if query_fraction else None,
            "velocity_norms": [float(v) for v in req.velocity_norms],
            "timesteps": [float(t) for t in self.scheduler.timesteps],
            "steps": steps,
        }
        if req.maps and output_dir is not None:
            import numpy as np

            path = Path(output_dir) / "region_e_maps.npz"
            np.savez_compressed(path, rows=req.rows, cols=req.cols, **req.maps)
            summary["maps_path"] = str(path)
        return summary


@register_hook
class RegionEBackendHook(DiffusersHook):
    """RegionE region-aware generation; it runs its own transformer forward and wraps scheduler.step."""

    key = "region_e"
    models = QWEN
    fields = settings_fields(RegionESettings)
    tags = (Tag("token", "region_e (RegionE)"),)
    order = 50
    group = FORWARD

    @staticmethod
    def check(config: dict[str, Any]) -> Any:
        return RegionEController.settings_for(config["region_e"], config["sampling_params"])

    def setup(self, pipeline: Any) -> None:
        self.controller = RegionEController.install(pipeline, self.config[self.key], self.config["sampling_params"])

    def describe(self) -> Any:
        return self.controller.settings.to_dict()

    def reset(self) -> None:
        self.controller.reset()

    def sample_metrics(self, request: Any) -> dict[str, Any]:
        return {self.key: self.controller.report(request.input_path.parent)}
