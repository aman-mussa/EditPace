"""Export VCReward-Bench (GEditBench v2) to image files plus a labels JSONL.

VCReward-Bench holds 3,506 expert-annotated visual-consistency preference pairs:
a source image, an instruction, two edited images and the human winner. Images
are written with their original encoded bytes (no re-encoding), so the judges
see exactly what the annotators saw. Runs in an environment with pyarrow
(imgedit); the judges then read the exported files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

LABEL_COLUMNS = ["key", "instruction", "winner", "task"]


def suffix(data: bytes) -> str:
    if data.startswith(b"\x89PNG"):
        return ".png"
    if data.startswith(b"\xff\xd8"):
        return ".jpg"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return ".webp"
    return ".bin"


def write_image(cell: dict, path_stem: Path) -> str:
    data = cell["bytes"]
    if not data:
        raise ValueError(f"Image without embedded bytes: {cell.get('path')}")
    path = path_stem.with_suffix(suffix(data))
    if not path.exists():
        path.write_bytes(data)
    return str(path)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", required=True, help="VCReward-Bench download (contains data/*.parquet)")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--labels-only", action="store_true", help="only write labels.jsonl statistics")
    args = parser.parse_args()

    import pyarrow.parquet as pq

    out = Path(args.output_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    columns = LABEL_COLUMNS if args.labels_only else LABEL_COLUMNS + ["source_image", "edited_images"]
    rows = []
    for parquet in sorted(Path(args.bench).glob("data/*.parquet")):
        handle = pq.ParquetFile(parquet)
        for group in range(handle.num_row_groups):
            for item in handle.read_row_group(group, columns=columns).to_pylist():
                stem = hashlib.sha1(item["key"].encode()).hexdigest()[:16]
                row = {k: item[k] for k in LABEL_COLUMNS}
                if not args.labels_only:
                    row["source_image"] = write_image(item["source_image"], out / "images" / f"{stem}_src")
                    row["edited_images"] = [
                        write_image(image, out / "images" / f"{stem}_{index}")
                        for index, image in enumerate(item["edited_images"])
                    ]
                rows.append(row)
    keys = [row["key"] for row in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("Duplicate keys in VCReward-Bench")
    with (out / "labels.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    winners: dict[str, int] = {}
    for row in rows:
        winners[row["winner"]] = winners.get(row["winner"], 0) + 1
    print(f"{len(rows)} pairs, winners {winners}, tasks {len({row['task'] for row in rows})} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
