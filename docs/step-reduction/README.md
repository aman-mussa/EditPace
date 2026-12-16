# The step-reduction line

[中文](README.zh-CN.md) · [All docs](../README.md)

## Why a line, and not only D0

The simplest way to make an image-editing model faster is to run fewer denoising steps. Qwen-Image-Edit-2511 runs 40 steps by default; at 20 steps it is about 2× faster, at 10 steps about 4×. This is **plain step reduction**. Its quality at each speed traces a curve: the **step-reduction line**.

Any acceleration method has to beat this line to be worth using. A method that is 4× faster and equivalent to D0 sounds good, but if 10 plain steps are also 4× faster and also equivalent, the method adds nothing.

## The same-speed comparison

Each method is compared with the plain step-reduction run closest to it in speed, its **control**:

- the difference is the paired EditScore difference, method minus control, per photo;
- the interval is the same 90 % photo-level bootstrap as in [Scoring](../scoring/README.md#the-interval);
- an interval to the right of 0 means the method is better than step reduction at its speed.

`editpace paper --split confirm` prints it as the `vs_plain` columns.

## The registered points

| Model and backend | Step counts | Variants |
|---|---|---|
| Qwen-Image-Edit-2511, Diffusers (default 40) | 6–30 and 33 | `uniform_steps:s6` … `uniform_steps:s33` |
| Qwen-Image-Edit-2511, vLLM-Omni with compilation and INT8 | 8, 10, 12, 14, 16, 20, 40 | `steps_omni_stack:s12_c1_int8`, … |
| FLUX.2-klein-base-9B (default 50) | 8, 10, 12, 16, 20, 25, 30, 40 | `fluxb_steps:s8` … `fluxb_steps:s40` |
| Qwen-Image-2.1 (default 40) | 6, 8, 10, 13, 16, 20, 26, 32 | `q21_steps:s6` … `q21_steps:s32` |
| FLUX.3 Image Klein base (default 50) | 5, 6, 8, 10, 12, 16, 20, 25, 32, 40 | `f3_steps:s5` … `f3_steps:s40` |

## Stacks start on the line

On Qwen-Image-Edit-2511, Qwen-Image-2.1 and FLUX.3, `stack(steps=N, ...)` builds every new stack on the line's point at N steps. A stack and its same-speed control then share the same execution base (compilation, INT8, attention kernel), so the comparison measures only what the stack adds. A step count with no registered point is refused, and the message lists the registered counts.

```bash
editpace compose --steps 16 --guidance 0.5 --cache teacache:t010   # starts from the 16-step point
```
