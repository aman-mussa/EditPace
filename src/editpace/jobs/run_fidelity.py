"""PSNR and LPIPS, or SSIM and DISTS, of runs against their reference run."""
from __future__ import annotations

import argparse
from pathlib import Path

from editpace.analysis.objective_metrics import LPIPSMetric, evaluate_run
from editpace.common import write_json


def write_report(output: Path, report: dict) -> None:
    write_json(output / "summary.json", report)
    structural = report.get("metric_set") == "structural"
    fields = ("ssim", "dists") if structural else ("psnr_db", "lpips")
    names = ("SSIM", "DISTS") if structural else ("PSNR (dB)", "LPIPS")
    lines = [f"# {' / '.join(names)} vs D0", "",
             "SSIM: original RGB, Gaussian 11x11 sigma 1.5; DISTS: PIQ 0.8.0 pretrained VGG16, internal short-side 256 resize." if structural else
             "Original-resolution RGB; LPIPS AlexNet v0.1. Higher PSNR and lower LPIPS mean closer to D0.",
             "These measure output fidelity, not editing success. Rows use their recorded D0 and sample set.",
             "Running rows contain provisional means from completed images only.", "",
             f"| Comparison | Valid / selected | Mean {names[0]} | Mean {names[1]} | Status |",
             "| --- | --- | --- | --- | --- |"]

    def fmt(value):
        return f"{value:.6f}" if isinstance(value, (float, int)) else str(value) if value is not None else "-"

    for item in report["comparisons"]:
        stats = item.get("summary", {})
        lines.append(f"| {item['label']} | {stats.get('passed', 0)} / {stats.get('selected', '?')} | "
                     f"{fmt(stats.get(fields[0], {}).get('mean'))} | "
                     f"{fmt(stats.get(fields[1], {}).get('mean'))} | {item['status']} |")
    for item in report["comparisons"]:
        if item.get("error"):
            lines.extend(["", f"{item['label']}: {item['error']}"])
    temporary = output / "SUMMARY.md.tmp"
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(output / "SUMMARY.md")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate output fidelity to D0 with PSNR and LPIPS")
    parser.add_argument("--d0-run", required=True)
    parser.add_argument("--candidate-run", action="append", required=True)
    parser.add_argument("--device", default="cpu", choices=("cpu", "cuda", "mps"))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--metrics", choices=("objective", "structural"), default="objective")
    parser.add_argument("--allow-sampling-change", action="append", default=[], choices=("true_cfg_scale", "max_sequence_length", "guidance_scale", "negative_prompt"),
                        help="Pair runs that differ in this sampling field by design (e.g. CFG-free distilled models)")
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    comparisons = [dict(label=path, d0_run=args.d0_run, candidate_run=path) for path in args.candidate_run]
    import torch

    torch.set_num_threads(args.threads)
    if args.metrics == "structural":
        from editpace.analysis.structural_metrics import StructuralMetrics
        metric = StructuralMetrics(args.device)
    else:
        metric = LPIPSMetric(args.device)
    output = Path(args.output_dir)
    report = {"comparisons": [dict(item, status="pending") for item in comparisons],
              "metric_set": args.metrics}
    write_report(output, report)
    failed = False
    for comparison, result in zip(comparisons, report["comparisons"]):
        print(f"Evaluating {comparison['label']}", flush=True)
        result["status"] = "running"
        write_report(output, report)

        def progress(snapshot):
            result["summary"] = snapshot
            write_report(output, report)

        try:
            summary = evaluate_run(Path(comparison["d0_run"]),
                                   Path(comparison["candidate_run"]),
                                   metric, resume=args.resume, progress=progress, structural=args.metrics == "structural",
                                   allowed_sampling_changes=frozenset(args.allow_sampling_change))
            result["summary"] = summary["overall"]
            result["status"] = "passed" if not summary["overall"]["failed"] else "partial"
        except (OSError, ValueError, KeyError) as exc:
            result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        failed |= result["status"] != "passed"
        write_report(output, report)
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
