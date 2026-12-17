# specedit-omni

SpecEdit for Qwen-Image-Edit-2511 on vLLM-Omni 0.26, one GPU: a vLLM-Omni plugin after the SpecEdit paper (arXiv
2605.02152). A low-resolution draft finds the region the edit changes; the main pass starts on a coarse token grid,
refines the selected cells, and returns to the full resolution for its last steps. The reference tokens are always
computed at full resolution. This is an implementation of the paper, not the authors' code.

EditPace loads it for a config with a `specedit` section (`editpace list --family specedit`). Install it in the
environment that runs Qwen-Image-Edit-2511 on vLLM-Omni:

```bash
pip install --no-deps -e plugins/specedit-omni
python -m unittest discover -s plugins/specedit-omni/tests
```

Not supported: several GPUs, batches, compilation, quantization, offload or a cache in the same run, and SpotEdit in
the same run; such configs are refused. An odd token grid or a reference image on another grid falls back to the
model's own computation and the reason is recorded.
