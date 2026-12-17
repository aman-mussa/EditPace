import copy
from pathlib import Path

import torch

from .adapters.qwen2511 import QwenPerceptualScorer, resize_tokens
from .resolution import Layout, noise_coefficients
from .selector import select
from .telemetry import StepTimer


class SpecDenoiseMixin:
    @torch.no_grad()
    def diffuse(self, prompt_embeds, prompt_embeds_mask, negative_prompt_embeds,
                negative_prompt_embeds_mask, latents, img_shapes, txt_seq_lens,
                negative_txt_seq_lens, timesteps, do_true_cfg, guidance, true_cfg_scale,
                image_latents=None, cfg_normalize=True, additional_transformer_kwargs=None):
        cfg, report = self.spec_config, self.spec_report
        original_scheduler = self.scheduler
        original_latents = latents
        extra = additional_transformer_kwargs or {}
        native_args = (prompt_embeds, prompt_embeds_mask, negative_prompt_embeds,
                       negative_prompt_embeds_mask, original_latents, img_shapes, txt_seq_lens,
                       negative_txt_seq_lens, timesteps, do_true_cfg, guidance, true_cfg_scale)

        def native(reason):
            self.spec_adapter.layout = None
            self.scheduler = original_scheduler
            report["fallback"] = reason
            return super(SpecDenoiseMixin, self).diffuse(
                *native_args, image_latents=image_latents, cfg_normalize=cfg_normalize,
                additional_transformer_kwargs=extra)

        report.update(cfg_branches=2 if do_true_cfg else 1, true_cfg_scale=true_cfg_scale,
                      main_steps=len(timesteps), draft_steps=0, steps=[],
                      reference_policy="full_resolution_main_downsampled_draft",
                      schedule_policy="native_full_grid_sigmas",
                      expansion_policy="estimated_clean_haar_noise_original_details",
                      coarse_position_policy="full_grid_cell_center")
        if not cfg.enabled or cfg.mode == "dense":
            return native("dense_passthrough")
        if (latents.shape[0] != 1 or len(img_shapes[0]) != 2 or image_latents is None
                or tuple(latents.shape) != tuple(image_latents.shape)
                or tuple(img_shapes[0][0]) != tuple(img_shapes[0][1])):
            return native("unsupported_reference_geometry")
        grid = tuple(img_shapes[0][0][-2:])
        if any(n % 2 or n < 8 for n in grid):
            return native("unsupported_grid")
        if cfg.expand_step + cfg.restore_steps >= len(timesteps):
            # Omni initializes pipelines with a one-step dummy request. The public
            # config validator rejects short real experiments; warmup stays native.
            return native("short_schedule")
        if original_scheduler.__class__.__name__ != "FlowMatchEulerDiscreteScheduler":
            raise ValueError("Only the stateless FlowMatch Euler update is validated")
        timer = StepTimer(cfg.profile_steps)
        self.transformer.do_true_cfg = do_true_cfg

        def predict(x, reference, shapes, t):
            if self.interrupt:
                raise RuntimeError("SpecEdit request interrupted")
            self._current_timestep = t
            common = dict(hidden_states=torch.cat([x, reference], dim=1),
                          timestep=t.expand(x.shape[0]).to(x.device, x.dtype)/1000,
                          guidance=guidance, img_shapes=shapes, **extra)
            positive = dict(common, encoder_hidden_states=prompt_embeds,
                            encoder_hidden_states_mask=prompt_embeds_mask, txt_seq_lens=txt_seq_lens)
            negative = dict(common, encoder_hidden_states=negative_prompt_embeds,
                            encoder_hidden_states_mask=negative_prompt_embeds_mask,
                            txt_seq_lens=negative_txt_seq_lens) if do_true_cfg else None
            return self.predict_noise_maybe_with_cfg(
                do_true_cfg, true_cfg_scale, positive, negative, cfg_normalize, x.shape[1])

        try:
            # Independent scheduler and generator: no global RNG or main schedule consumption.
            self.scheduler = copy.deepcopy(original_scheduler)
            draft_grid = tuple(max(2, n//cfg.draft_scale) for n in grid)
            draft_shape = [[(1, *draft_grid), (1, *draft_grid)]]
            generator = torch.Generator(device=latents.device).manual_seed(self.spec_seed ^ 0x53504543)
            draft = torch.randn((1, draft_grid[0]*draft_grid[1], latents.shape[-1]),
                                generator=generator, device=latents.device, dtype=latents.dtype)
            draft_reference = resize_tokens(image_latents, grid, draft_grid)
            draft_times, _ = self.prepare_timesteps(cfg.draft_steps, None, draft.shape[1])
            self.scheduler.set_begin_index(0)
            start = timer.start()
            for t in draft_times:
                v = predict(draft, draft_reference, draft_shape, t)
                draft = self.scheduler_step_maybe_with_cfg(v, t, draft, do_true_cfg)
            timer.stop(report, "draft_seconds", start)
            report.update(draft_steps=len(draft_times), draft_target_tokens=draft.shape[1],
                          draft_reference_tokens=draft_reference.shape[1])
            self.scheduler = original_scheduler

            start = timer.start()
            scorer = QwenPerceptualScorer(self.vae, image_latents, grid)
            scores = scorer(resize_tokens(draft, draft_grid, grid))
            selected, selection = select(scores, grid, cfg)
            report["selection"] = selection
            self._write_selection(scores, selected, grid)
            del scorer, draft, draft_reference
            timer.stop(report, "selector_seconds", start)
            if cfg.mode == "selector_only":
                return native("selector_only")
            if selection["refine_fraction"] >= cfg.max_refine_fraction:
                return native("insufficient_spatial_savings")

            layout = Layout(grid, selected)
            coarse_layout = Layout(grid, torch.zeros_like(selected))
            coefficients = noise_coefficients(original_latents, grid)
            latents, details = coefficients[:, :, 0], coefficients[:, :, 1:]
            self.spec_adapter.layout = coarse_layout
            self.scheduler.set_begin_index(0)
            previous = None
            mode = "coarse"
            with self.progress_bar(total=len(timesteps)) as progress:
                for i, t in enumerate(timesteps):
                    sigma = float(self.scheduler.sigmas[i])
                    if i == cfg.expand_step:
                        start = timer.start()
                        latents = layout.from_coarse(latents, previous, sigma, details)
                        self.spec_adapter.layout = layout
                        mode = "mixed"
                        timer.stop(report, "expand_seconds", start)
                    elif i == len(timesteps)-cfg.restore_steps:
                        start = timer.start()
                        latents = layout.restore(latents, previous, sigma, details)
                        self.spec_adapter.layout = None
                        mode = "restored"
                        timer.stop(report, "restore_seconds", start)
                    row = {"step": i, "sigma": sigma, "mode": mode,
                           "target_tokens": latents.shape[1], "full_target_tokens": original_latents.shape[1],
                           "reference_tokens": image_latents.shape[1],
                           "image_tokens": latents.shape[1]+image_latents.shape[1],
                           "positive_text_tokens": prompt_embeds.shape[1],
                           "negative_text_tokens": negative_prompt_embeds.shape[1] if do_true_cfg else 0}
                    start = timer.start()
                    velocity = predict(latents, image_latents, img_shapes, t)
                    timer.stop(row, "dit_seconds", start)
                    latents = self.scheduler_step_maybe_with_cfg(velocity, t, latents, do_true_cfg)
                    previous = velocity
                    report["steps"].append(row)
                    progress.update()
            report["reduced_steps"] = sum(s["target_tokens"] < s["full_target_tokens"] for s in report["steps"])
            return latents
        finally:
            timer.collect()
            self.scheduler = original_scheduler
            self.spec_adapter.layout = None
            self._current_timestep = None
            report["transformer_calls"] = (report["draft_steps"] + (len(timesteps) if report.get("fallback")
                                             else len(report["steps"]))) * report["cfg_branches"]

    def _write_selection(self, scores, selected, grid):
        if not self.spec_trace:
            return
        from PIL import Image
        import numpy as np
        root = Path(self.spec_trace).with_suffix("")
        score = scores.reshape(grid).float().cpu().numpy()
        mask = selected.reshape(grid[0]//2, grid[1]//2).cpu().numpy()
        root.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.uint8(np.clip(score/4, 0, 1)*255)).save(str(root)+"-scores.png")
        Image.fromarray(np.uint8(mask)*255).resize((grid[1], grid[0]), Image.Resampling.NEAREST).save(str(root)+"-mask.png")
        self.spec_report["selection_files"] = [root.name+"-scores.png", root.name+"-mask.png"]
