from __future__ import annotations

import torch

from .adapters.qwen2511 import QwenPerceptualScorer
from .controller import active_image_indices, reconstruct_velocity
from .selector import select_reuse
from .telemetry import StepTimer


class SpotDenoiseMixin:
    @torch.no_grad()
    def diffuse(self, prompt_embeds, prompt_embeds_mask, negative_prompt_embeds,
                negative_prompt_embeds_mask, latents, img_shapes, txt_seq_lens,
                negative_txt_seq_lens, timesteps, do_true_cfg, guidance, true_cfg_scale,
                image_latents=None, cfg_normalize=True, additional_transformer_kwargs=None):
        cfg, state = self.spot_config, self.spot_state
        fallback = None
        if cfg.mode == "dense" or not cfg.enabled or cfg.initial_steps >= len(timesteps):
            fallback = "dense_passthrough"
        elif latents.shape[0] != 1 or len(img_shapes[0]) != 2:
            fallback = "unsupported_batch_or_reference_count"
        elif image_latents is None or tuple(latents.shape) != tuple(image_latents.shape):
            fallback = "reference_shape_mismatch"
        elif tuple(img_shapes[0][0]) != tuple(img_shapes[0][1]):
            fallback = "reference_geometry_mismatch"
        if fallback:
            self.spot_report["fallback"] = fallback
            return super().diffuse(
                prompt_embeds, prompt_embeds_mask, negative_prompt_embeds,
                negative_prompt_embeds_mask, latents, img_shapes, txt_seq_lens,
                negative_txt_seq_lens, timesteps, do_true_cfg, guidance, true_cfg_scale,
                image_latents=image_latents, cfg_normalize=cfg_normalize,
                additional_transformer_kwargs=additional_transformer_kwargs,
            )
        grid = tuple(img_shapes[0][0][-2:])
        state.output_tokens = latents.shape[1]
        state.image_tokens = latents.shape[1] + image_latents.shape[1]
        self.scheduler.set_begin_index(0)
        self.transformer.do_true_cfg = do_true_cfg
        scorer = None
        previous = estimate = None
        reuse = torch.zeros(latents.shape[1], dtype=torch.bool, device=latents.device)
        last_reuse = reuse.clone()
        timer = StepTimer(cfg.profile_steps)
        self.spot_report.update(cfg_branches=2 if do_true_cfg else 1, true_cfg_scale=true_cfg_scale,
                                output_tokens=state.output_tokens, reference_tokens=image_latents.shape[1])
        extra = additional_transformer_kwargs or {}
        with self.progress_bar(total=len(timesteps)) as progress:
            for i, t in enumerate(timesteps):
                if self.interrupt:
                    raise RuntimeError("SpotEdit request interrupted")
                self._current_timestep = t
                # Scheduler sigmas, including a shifted schedule, are the source of truth.
                sigma = float(self.scheduler.sigmas[i])
                state.sigma = sigma
                reset = i < cfg.initial_steps or i in cfg.reset_steps
                select = not reset and (i == cfg.initial_steps or i-1 in cfg.reset_steps or cfg.select_every_step)
                row = {"step": i, "sigma": sigma, "mode": "dense", "fallback": None}
                if reset:
                    reuse.zero_()
                elif select:
                    start = timer.start()
                    if scorer is None:
                        scorer = QwenPerceptualScorer(self.vae, image_latents, grid)
                    reuse, row["fallback"] = select_reuse(scorer(estimate), grid, cfg)
                    state.mask_epoch += 1
                    timer.stop(row, "selector_seconds", start)
                count = int(reuse.sum())
                sparse = cfg.mode == "sparse" and count > 0 and not reset
                state.enabled = cfg.mode == "sparse"
                state.reuse = reuse
                state.active = active_image_indices(reuse, cfg.cache_reference) if sparse else None
                row.update(mode="sparse" if sparse else "dense", reuse_tokens=count,
                           output_tokens=state.output_tokens, mask_epoch=state.mask_epoch,
                           image_query_tokens=int(state.active.numel()) if sparse else state.image_tokens,
                           image_kv_tokens=state.image_tokens)
                full_input = torch.cat([latents, image_latents], dim=1)
                model_input = full_input.index_select(1, state.active) if sparse else full_input
                timestep = t.expand(latents.shape[0]).to(device=latents.device, dtype=latents.dtype)
                common = dict(hidden_states=model_input, timestep=timestep/1000, guidance=guidance,
                              img_shapes=img_shapes, **extra)
                active_outputs = state.output_tokens-count if sparse else state.output_tokens
                start = timer.start()
                state.branch = "cond"
                pos = self.predict_noise(**common, encoder_hidden_states=prompt_embeds,
                                         encoder_hidden_states_mask=prompt_embeds_mask,
                                         txt_seq_lens=txt_seq_lens)[:, :active_outputs]
                if do_true_cfg:
                    state.branch = "uncond"
                    neg = self.predict_noise(**common, encoder_hidden_states=negative_prompt_embeds,
                                             encoder_hidden_states_mask=negative_prompt_embeds_mask,
                                             txt_seq_lens=negative_txt_seq_lens)[:, :active_outputs]
                    velocity = self.combine_cfg_noise(pos, neg, true_cfg_scale, cfg_normalize)
                else:
                    velocity = pos
                timer.stop(row, "dit_seconds", start)
                if sparse:
                    velocity = reconstruct_velocity(latents, image_latents, velocity, reuse,
                                                    sigma, cfg.reuse_mode, previous)
                previous = velocity
                estimate = latents - sigma*velocity
                latents = self.scheduler_step_maybe_with_cfg(velocity, t, latents, do_true_cfg)
                last_reuse = reuse.clone() if sparse else torch.zeros_like(reuse)
                state.steps.append(row)
                progress.update()
        if cfg.reuse_mode == "overwrite" and cfg.mode == "sparse":
            latents[:,last_reuse] = image_latents[:,last_reuse]
        timer.collect()
        self.spot_report["sparse_steps"] = sum(s["mode"] == "sparse" for s in state.steps)
        self.spot_report["dense_steps"] = len(state.steps)-self.spot_report["sparse_steps"]
        # The native pipeline decodes after diffuse() returns. Keeping both CFG
        # caches until forward() exits needlessly overlaps ~11 GiB with the VAE
        # upsampling workspace and can OOM on 72 GiB devices.
        self.spot_report["cache_bytes"] = state.cache_bytes()
        state.clear()
        self.spot_report["cache_released_before_decode"] = True
        # Scorer and its request-local reference features are released here.
        return latents
