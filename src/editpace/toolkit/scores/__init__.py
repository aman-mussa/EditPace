"""Added scores: one module per evaluator, loaded by toolkit/evaluators.py; nothing else to edit.

A judge that is a vision-language model needs no module: write a judge card (judges/*.toml, judges/README.md), which
cards.py here turns into an evaluator. A module is for any other score, written as below.

A module here defines an ``Evaluator`` subclass with ``@register_evaluator``::

    from ..evaluators import Evaluator, Metric, paired_interval, passed_samples, register_evaluator

    @register_evaluator
    class Sharpness(Evaluator):
        name = "sharpness"                    # --evaluator sharpness
        title = "Sharpness (variance of the Laplacian)"
        measures = "how sharp the images are"
        how = "variance of the Laplacian per image, paired difference against D0"
        version = "sharpness-v1"              # bump when collect() reports something else
        metrics = (Metric("sharpness_mean", "mean sharpness", "higher"),
                   Metric("sharpness_delta", "sharpness − D0", "higher", interval=True))

        def collect(self, record, reference, **kwargs):
            mine = {r["sample_id"]: score(r["candidate_path"]) for r in passed_samples(record)}
            ...
            return [{"metric": "sharpness_mean", "sample_id": None, "value": ..., "n": len(mine)},
                    paired_interval("sharpness_delta", samples, diffs, record, reference)]

- ``metrics`` lists every run-level row collect() writes (``sample_id`` None); a metric name must be new across all
  evaluators. ``evaluate`` refuses to store a run-level row whose metric is not declared.
- A score that needs a GPU or another environment returns its subprocesses from ``commands(records, reference, gpu)``
  and sets ``needs_gpu`` and ``venv``; collect() then reads what they wrote. ``setup()`` names what produced the raw
  outputs (weights and their sha256, prompts, seeds), as the judges do.
- ``default = False`` (the default) keeps it out of a plain ``editpace evaluate``: run it with ``--evaluator name``.
- Its run-level metrics become runs.csv columns after the existing ones, and the report lists them under the
  evaluation section.
- Role in the verdict: every metric is ``info`` unless it says otherwise, and info never changes the verdict. A judge
  whose paired difference should warn (like PVC's) marks that metric ``role="warn"`` (a paired interval, higher is
  better) and declares ``validation = Validation("judge_validation/<run>/RESULT.json", "<rule>")``: its
  agreement with VCReward-Bench's 3506 expert-labelled pairs, as the judge runs here. It warns only while that file
  shows the rule's 95 % interval above 0.561 (always picking the first image) with coverage of at least half; until
  then it counts as info. ``editpace evaluators`` shows each metric's role and why. Only EditScore's overall
  difference decides the verdict.
- Paired intervals use paired_interval: the mean difference against D0, bootstrap over photos (stats).
"""
