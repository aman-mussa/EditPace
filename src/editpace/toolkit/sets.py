"""Image sets of your own: run any method on your own photos and instructions, as a split.

Sources (one per import): a folder with ``instructions.jsonl``; one photo with its instruction; a benchmark's JSON or
JSONL file (``--json``, field names given with ``--*-field``); or a Hugging Face dataset saved on disk (``--hf``,
``datasets.load_from_disk``, column names with the same flags). ``set.json`` records the source, the fields used, an
optional ``--version`` label and the manifest's sha256; ``editpace sets`` lists them.

``editpace import-set`` copies the photos into ``<artifacts>/sets/<name>/images/`` and writes
``manifest.jsonl`` there, one row per (photo, instruction), in the dataset manifest's shape with two differences:
``image_path`` (relative to the manifest) instead of a GEdit-Bench ``dataset_index``, and ``splits: [<name>]``. The set
is then a split like screen or confirm: ``editpace all --method teacache --split <name>``.

- The runner reads a row with ``image_path`` from that file and checks it against ``input_sha256``; GEdit-Bench rows
  are read from the dataset as before. Nothing else changes: the configs, their hashes and the run record formats.
- A set's runs live under ``runs/<name>/``, named like the others plus ``-set`` and 6 hex digits of the manifest's
  sha256, so importing other photos under the same name starts new runs instead of resuming old ones.
- Each model's D0 is planned on the set too, since every score is a paired comparison with it, and speed is measured
  against that D0 run on the set (the fixed 80.23 s reference was timed on GEdit-Bench screen).
- Only the models that run in this project from the dataset images alone take a set (SET_MODELS): the FLUX.2 models
  run in the flux/ project, and FLUX.3 needs prompt-upsampler captions cached from GEdit-Bench.
- Seeds come from each row's key exactly as the dataset manifest derives them (sampling seed 2511), so a set is
  reproducible; sizes follow the dataset manifest's rule (about one megapixel, multiples of 32).
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..common import load_json, sha256_file, stable_image_sha256, stable_seed, write_json, write_jsonl
from ..manifest import target_dimensions
from .paths import artifacts_root

SETS_ROOT = artifacts_root() / "sets"
MANIFEST = "manifest.jsonl"
INSTRUCTIONS = "instructions.jsonl"
SAMPLING_SEED = 2511  # the dataset manifest's sampling seed
SET_MODELS = frozenset({"qwen", "qwen21"})
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".webp", ".bmp")
_NAME = re.compile(r"^[a-z][a-z0-9_-]{0,39}$")
_CJK = re.compile(r"[\u4e00-\u9fff]")


class SetError(ValueError):
    """An import-set input that cannot become a set; nothing is written."""


def custom_sets(root: Path | None = None) -> dict[str, Path]:
    """Every imported set under ``root`` (default SETS_ROOT): name -> its manifest."""
    root = Path(SETS_ROOT if root is None else root)
    if not root.is_dir():
        return {}
    return {path.parent.name: path for path in sorted(root.glob(f"*/{MANIFEST}")) if _NAME.match(path.parent.name)}


def check_name(name: str, taken: set[str] | frozenset[str]) -> None:
    """A set name: lower-case letters, digits, ``_`` and ``-`` (starting with a letter), not a built-in split."""
    if not _NAME.match(name or ""):
        raise SetError(f"set name {name!r}: use 1-40 lower-case letters, digits, _ or -, starting with a letter")
    if name in taken:
        raise SetError(f"set name {name!r} is a built-in split; choose another name")


def language(instruction: str) -> str:
    """``cn`` for an instruction with Chinese characters, else ``en`` (the dataset's two languages)."""
    return "cn" if _CJK.search(instruction) else "en"


FIELDS = {"image": "image", "instruction": "instruction", "id": "id", "task_type": "task_type"}  # default names


def read_entries(source: Path) -> list[dict[str, Any]]:
    """The rows of a folder's instructions.jsonl: ``{"image": "a.jpg", "instruction": "...", "id"?, "task_type"?}``,
    image paths relative to the folder."""
    path = Path(source) / INSTRUCTIONS
    if not path.is_file():
        raise SetError(f"{path} not found: put one JSON line per edit there, "
                       '{"image": "photo.jpg", "instruction": "make the sky purple"}')
    return read_table(path, image_root=Path(source))


def _field(record: Any, name: str | None) -> Any:
    """``record[name]``, following dots into nested objects (``meta.task``); None when absent."""
    if not name:
        return None
    for part in name.split("."):
        if not isinstance(record, dict) or part not in record:
            return None
        record = record[part]
    return record


def _entry(where: str, record: Any, fields: dict[str, str], image: Any) -> dict[str, Any]:
    instruction = _field(record, fields["instruction"])
    if not isinstance(instruction, str) or not instruction.strip():
        raise SetError(f"{where}: no instruction in field {fields['instruction']!r}")
    sample, task = _field(record, fields["id"]), _field(record, fields["task_type"])
    return {"image": image, "instruction": instruction, "id": None if sample is None else str(sample),
            "task_type": None if task is None else str(task)}


def read_table(path: Path, fields: dict[str, str] | None = None, image_root: Path | None = None,
               limit: int | None = None) -> list[dict[str, Any]]:
    """The edits of a benchmark's JSON file (a list of objects, or an object of objects whose keys are the ids) or JSONL
    file. ``fields`` names the image, instruction, id and task_type fields (FIELDS by default; dots reach into nested
    objects); image paths are taken from ``image_root`` (default: the file's folder). In an object of objects the key is
    the id unless ``fields`` names an id field: ImgEdit's records have an ``id`` that is the image path, which several
    edits of one photo share."""
    explicit_id = "id" in (fields or {})
    fields = {**FIELDS, **(fields or {})}
    path = Path(path).expanduser()
    root = Path(image_root).expanduser() if image_root else path.parent
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise SetError(f"{path}: cannot read ({exc})") from None
    try:
        if path.suffix == ".jsonl":
            records = [(f"{path}:{n}", json.loads(line), None) for n, line in enumerate(text.splitlines(), 1)
                       if line.strip()]
        else:
            data = json.loads(text)
            if isinstance(data, dict):
                records = [(f"{path}[{key!r}]", value, key) for key, value in data.items()]
            elif isinstance(data, list):
                records = [(f"{path}[{n}]", value, None) for n, value in enumerate(data)]
            else:
                raise SetError(f"{path}: a JSON list or object of edits")
    except json.JSONDecodeError as exc:
        raise SetError(f"{path}: not JSON ({exc.msg}, line {exc.lineno})") from None
    entries = []
    for where, record, key in records[:limit]:
        if not isinstance(record, dict):
            raise SetError(f"{where}: an edit is a JSON object")
        image = _field(record, fields["image"])
        if not isinstance(image, str) or not image:
            raise SetError(f"{where}: no image path in field {fields['image']!r}")
        entry = _entry(where, record, fields, str(root / image))
        if key is not None and (entry["id"] is None or not explicit_id):
            entry["id"] = str(key)
        entries.append(entry)
    if not entries:
        raise SetError(f"{path} has no edits")
    return entries


def read_hf(path: Path, fields: dict[str, str] | None = None, split: str | None = None,
            limit: int | None = None) -> list[dict[str, Any]]:
    """The edits of a Hugging Face dataset saved on disk (``datasets.load_from_disk``): ``fields`` names its image,
    instruction, id and task_type columns. Each photo is read from the dataset when it is hashed and again when it is
    copied, so a large dataset is never held in memory."""
    fields = {**FIELDS, **(fields or {})}
    try:
        from datasets import load_from_disk
    except ImportError as exc:
        raise SetError(f"--hf needs the datasets package here ({exc})") from None
    try:
        dataset = load_from_disk(str(Path(path).expanduser()))
    except (OSError, ValueError) as exc:
        raise SetError(f"{path}: not a dataset saved with save_to_disk ({exc})") from None
    if isinstance(dataset, dict):  # a DatasetDict: one of its splits
        splits = sorted(dataset.keys())
        if split not in splits:
            raise SetError(f"{path} has the splits {splits}: choose one with --hf-split")
        dataset = dataset[split]
    columns = set(getattr(dataset, "column_names", []) or [])
    missing = [fields[k] for k in ("image", "instruction") if columns and fields[k] not in columns]
    if missing:
        raise SetError(f"{path}: no column {missing} (columns: {sorted(columns)}); name them with --image-field / "
                       "--instruction-field")
    count = len(dataset) if limit is None else min(limit, len(dataset))
    entries = []
    for index in range(count):
        row = dataset[index]
        image = row.get(fields["image"]) if isinstance(row, dict) else None
        if not hasattr(image, "convert"):
            raise SetError(f"{path}[{index}]: column {fields['image']!r} is not an image")
        load: Callable[[], Any] = (lambda i=index: dataset[i][fields["image"]])
        entries.append(_entry(f"{path}[{index}]", row, fields, load))
    if not entries:
        raise SetError(f"{path} has no rows")
    return entries


def _sample_id(raw: str | None, number: int, ids: set[str]) -> str:
    """The row's id as a sample name: letters, digits, _ and - (other characters become _), unique; else its number."""
    if raw is None:
        sample = f"{number:03d}"
    else:
        sample = re.sub(r"[^A-Za-z0-9_-]", "_", raw.strip())[:64].strip("_-") or f"{number:03d}"
        if not sample[0].isalnum():
            sample = f"x{sample}"[:64]
    if sample in ids:
        raise SetError(f"edit {number}: id {sample!r} is used twice")
    return sample


def _open(image: Any) -> Any:
    """The RGB photo of an entry: a file path, or a function that returns a PIL image (read_hf)."""
    from PIL import Image

    if callable(image):
        return image().convert("RGB")
    with Image.open(image) as opened:
        return opened.convert("RGB")


def _rows(name: str, entries: list[dict[str, Any]]) -> list[tuple[dict[str, Any], Any, str]]:
    """(manifest row, the entry's image, file name in images/) for each entry; refuses anything it cannot use."""
    rows, ids = [], set()
    for number, entry in enumerate(entries, 1):
        image = entry["image"]
        if not callable(image):
            image = Path(image).expanduser()
            if image.suffix.lower() not in IMAGE_SUFFIXES or not image.is_file():
                raise SetError(f"edit {number}: {image} is not an image file ({', '.join(IMAGE_SUFFIXES)})")
        sample = _sample_id(entry.get("id"), number, ids)
        ids.add(sample)
        try:
            rgb = _open(image)
        except OSError as exc:
            raise SetError(f"edit {number}: {image} does not open as an image ({exc})") from None
        instruction = entry["instruction"].strip()
        image_sha = stable_image_sha256(rgb)
        key = hashlib.sha256(f"{image_sha}:{instruction}".encode()).hexdigest()[:32]
        width, height = target_dimensions(rgb.width, rgb.height)
        stored = f"{sample}.png" if callable(image) else f"{sample}{image.suffix.lower()}"
        rows.append(({
            "sample_id": f"{name}-{sample}", "dataset_index": None, "image_path": f"images/{stored}",
            "key": key, "instruction": instruction, "instruction_language": language(instruction),
            "prompt_sha256": hashlib.sha256(instruction.encode()).hexdigest(),
            "task_type": str(entry.get("task_type") or "custom"),
            "input_sha256": image_sha, "input_width": rgb.width, "input_height": rgb.height,
            "target_width": width, "target_height": height, "seed": stable_seed(key, SAMPLING_SEED),
            "splits": [name],
        }, image, stored))
    return rows


def import_set(name: str, entries: list[dict[str, Any]], *, taken: set[str] | frozenset[str] = frozenset(),
               root: Path | None = None, replace: bool = False, source: str = "", kind: str = "folder",
               fields: dict[str, str] | None = None, version: str | None = None) -> dict[str, Any]:
    """Write the set ``name`` from ``entries`` (read_entries' shape) and return its set.json. Every photo is opened
    and hashed before anything is written; an existing set is replaced only with ``replace``."""
    check_name(name, taken)
    rows = _rows(name, entries)
    root = Path(SETS_ROOT if root is None else root)
    target = root / name
    if target.exists() and not replace:
        raise SetError(f"set {name!r} already exists at {target}; pass --replace to import over it "
                       "(its old runs stay on disk, new runs start)")
    staging = root / f".{name}.importing"
    shutil.rmtree(staging, ignore_errors=True)
    (staging / "images").mkdir(parents=True)
    try:
        for row, image, stored in rows:
            if callable(image):  # a dataset row: saved as PNG, checked against the hash it was imported with
                rgb = _open(image)
                if stable_image_sha256(rgb) != row["input_sha256"]:
                    raise SetError(f"{row['sample_id']}: the dataset gave another image on the second read")
                rgb.save(staging / "images" / stored)
            else:
                shutil.copyfile(image, staging / "images" / stored)
        write_jsonl(staging / MANIFEST, [row for row, _, _ in rows])
        info = {"name": name, "edits": len(rows), "source": source, "kind": kind,
                "fields": {**FIELDS, **(fields or {})}, "version": version, "sampling_seed": SAMPLING_SEED,
                "manifest_sha256": sha256_file(staging / MANIFEST),
                "imported": datetime.now(timezone.utc).isoformat(timespec="seconds")}
        write_json(staging / "set.json", info)
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return info


def set_info(name: str, root: Path | None = None) -> dict[str, Any]:
    """A set's set.json, with its edit count and manifest sha256 read again from the manifest."""
    manifest = custom_sets(root)[name]
    info = load_json(manifest.parent / "set.json") if (manifest.parent / "set.json").exists() else {"name": name}
    edits = sum(1 for line in manifest.read_text(encoding="utf-8").splitlines() if line.strip())
    return {**info, "edits": edits, "manifest_sha256": sha256_file(manifest)}
