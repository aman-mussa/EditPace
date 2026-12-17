# spotedit-omni

SpotEdit for Qwen-Image-Edit-2511 on vLLM-Omni 0.26, one GPU: a vLLM-Omni plugin that computes the tokens of the region
being edited and reuses the cached keys and values of the rest. Both guidance branches keep their own keys and values.
Based on the SpotEdit paper (arXiv 2512.22323) and its reference code; see NOTICE.

EditPace loads it for a config with a `spotedit` section (`editpace list --family spotedit`). Install it in the
environment that runs Qwen-Image-Edit-2511 on vLLM-Omni:

```bash
pip install --no-deps -e plugins/spotedit-omni
python -m unittest discover -s plugins/spotedit-omni/tests
```

`mode: "dense"` computes every token and must give V0's images exactly. Not supported: several GPUs, batches, and
compilation, quantization or a cache in the same run; such configs are refused before the engine starts. A second
reference image, or one on another grid, falls back to dense computation and the fallback is recorded.
