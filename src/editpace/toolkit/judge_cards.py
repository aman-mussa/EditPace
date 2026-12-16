"""Judge cards: a VLM judge described in one TOML file, so adding a judge needs no Python.

A card is ``judges/<name>.toml`` in this project, or a ``.toml`` file in a folder named by ``EDITPACE_JUDGE_CARDS``
(several folders separated by ``os.pathsep``), or a folder that an installed package exposes through the entry point
group ``editpace.judge_cards`` (the entry point loads to the folder's path). Each card becomes an evaluator
(``toolkit/scores/cards.py``), run with ``editpace evaluate --evaluator <name>``; ``editpace judge list | test |
validate`` show, try and validate cards. ``judges/README.md`` is the field reference.

This module uses the standard library only: the judge script (jobs/run_judge.py) imports it in the judge
environment.

A card says:

- which model judges (``model``: a folder under the judge models folder, or an absolute path) and how it decodes;
- what it is sent: a prompt (``text``, ``file`` or one template per edit type in ``by_type``) with the instruction put
  in place of ``instruction_placeholder``, then the images in ``images`` order (``source``, ``edited``);
- how scores are read from the reply: the score names (``names``, or ``names_from_prompt``: a regex with one group run
  over the template), a ``value`` regex per name in which ``{name}`` stands for the escaped name, the allowed ``range``,
  and how the scores ``combine`` into one number per image (mean, min, max, first or sum);
- what the evaluator writes (``metric_prefix``), and where its VCReward-Bench validation result is kept.
"""
from __future__ import annotations

import json
import os
import re
import statistics
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CARDS_DIR = Path(__file__).resolve().parents[1] / "judges"
CARDS_ENV = "EDITPACE_JUDGE_CARDS"
ENTRY_POINTS = "editpace.judge_cards"
COMBINE = {"mean": statistics.fmean, "min": min, "max": max, "sum": sum, "first": lambda values: values[0]}
IMAGES = ("source", "edited")
_NAME = re.compile(r"^[a-z][a-z0-9_]{1,39}$")


class CardError(ValueError):
    """A card that cannot be used, and why."""


@dataclass(frozen=True)
class JudgeCard:
    name: str
    version: str
    model: str
    path: Path  # the card file
    title: str = ""
    measures: str = ""
    how: str = ""
    metric_prefix: str = ""
    images: tuple[str, ...] = IMAGES
    prompt_text: str | None = None
    prompt_by_type: dict[str, str] | None = None
    instruction_placeholder: str = "{instruction}"
    type_map: dict[str, str] = field(default_factory=dict)
    default_type: str | None = None
    names: tuple[str, ...] = ()
    names_from_prompt: str | None = None
    value: str = r"{name}\s*:\s*\**\s*([0-9]+(?:\.[0-9]+)?)"
    score_range: tuple[float, float] | None = None
    combine: str = "mean"
    temperature: float = 0.0
    max_tokens: int = 256
    max_model_len: int = 8192
    max_pixels: int | None = None
    validation_result: str = ""
    validation_rule: str = ""
    prompt_files: tuple[Path, ...] = ()

    @property
    def prefix(self) -> str:
        return self.metric_prefix or self.name

    @property
    def tag(self) -> str:
        """The raw output file of a run: results/local_judge/<tag>.jsonl."""
        return self.name

    # ---------------------------------------------------------------------------------------------- prompts
    def prompt_type(self, task: str | None) -> str | None:
        """The template a task type uses (``type_map``, a type of its own, else ``default_type``); None: single prompt."""
        if self.prompt_by_type is None:
            return None
        task = task or ""
        if task in self.type_map:
            return self.type_map[task]
        return task if task in self.prompt_by_type else self.default_type

    def template(self, kind: str | None) -> str:
        if self.prompt_by_type is None:
            return self.prompt_text or ""
        return self.prompt_by_type[kind] if kind is not None else ""

    def score_names(self, template: str) -> tuple[str, ...]:
        if self.names:
            return self.names
        return tuple(re.findall(self.names_from_prompt, template, re.M)) if self.names_from_prompt else ()

    def request(self, task: str | None, instruction: str) -> tuple[str | None, str, tuple[str, ...]]:
        """(prompt type, the prompt with the instruction filled in, the score names) for one edit."""
        kind = self.prompt_type(task)
        template = self.template(kind)
        return kind, template.replace(self.instruction_placeholder, instruction), self.score_names(template)

    # ---------------------------------------------------------------------------------------------- replies
    def parse(self, raw: str | None, names: tuple[str, ...]) -> dict[str, float] | None:
        """Each named score of a reply, or None when one is missing or outside ``range``."""
        if not names:
            return None
        found: dict[str, float] = {}
        for name in names:
            match = re.search(self.value.replace("{name}", re.escape(name)), raw or "")
            if not match:
                return None
            value = float(match.group(1))
            if self.score_range and not self.score_range[0] <= value <= self.score_range[1]:
                return None
            found[name] = int(value) if value.is_integer() else value
        return found

    def row(self, raw: str | None, names: tuple[str, ...]) -> dict[str, Any]:
        """What the judge script stores for one reply: parse_ok, the scores, their combined score, the raw reply."""
        scores = self.parse(raw, names)
        score = COMBINE[self.combine](list(scores.values())) if scores else None
        return {"parse_ok": scores is not None, "scores": scores, "score": score, "raw": raw}


# ---------------------------------------------------------------------------------------------- loading
def _get(data: dict[str, Any], key: str, kind: type | tuple[type, ...], where: Path, default: Any = None) -> Any:
    value = data.get(key, default)
    if value is not None and not isinstance(value, kind):
        names = kind.__name__ if isinstance(kind, type) else " or ".join(k.__name__ for k in kind)
        raise CardError(f"{where}: {key} must be {names}")
    return value


def load_card(path: Path) -> JudgeCard:
    """Read and check one card; CardError says what to fix."""
    path = Path(path)
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise CardError(f"{path}: {exc}") from None
    name = _get(data, "name", str, path)
    if not name or not _NAME.match(name):
        raise CardError(f"{path}: name must be 2-40 lower-case letters, digits or _, starting with a letter")
    for key in ("version", "model"):
        if not _get(data, key, str, path):
            raise CardError(f"{path}: {key} is required")
    prompt = _get(data, "prompt", dict, path, {})
    scores = _get(data, "scores", dict, path, {})
    decoding = _get(data, "decoding", dict, path, {})
    engine = _get(data, "engine", dict, path, {})
    validation = _get(data, "validation", dict, path, {})
    images = tuple(_get(data, "images", list, path, list(IMAGES)))
    if not images or any(i not in IMAGES for i in images):
        raise CardError(f"{path}: images lists {IMAGES} in the order the judge sees them")

    sources = [k for k in ("text", "file", "by_type") if k in prompt]
    if len(sources) != 1:
        raise CardError(f"{path}: [prompt] needs exactly one of text, file or by_type")
    text, by_type, files = None, None, []
    if "text" in prompt:
        text = _get(prompt, "text", str, path)
    elif "file" in prompt:
        files.append(path.parent / _get(prompt, "file", str, path))
        text = _read(files[-1], path)
    else:
        files.append(path.parent / _get(prompt, "by_type", str, path))
        by_type = json.loads(_read(files[-1], path))
        if not isinstance(by_type, dict) or not all(isinstance(v, str) for v in by_type.values()):
            raise CardError(f"{path}: by_type must name a JSON object of type -> template")
    placeholder = _get(prompt, "instruction_placeholder", str, path, "{instruction}")
    type_map = _get(prompt, "type_map", dict, path, {})
    default_type = _get(prompt, "default_type", str, path)
    if by_type is not None:
        unknown = sorted({v for v in type_map.values() if v not in by_type} | ({default_type} - set(by_type) - {None}))
        if unknown:
            raise CardError(f"{path}: type_map / default_type name templates by_type does not have: {unknown}")
    templates = list(by_type.values()) if by_type is not None else [text or ""]
    if any(placeholder not in t for t in templates):
        raise CardError(f"{path}: every template must contain the instruction placeholder {placeholder!r}")

    names = tuple(_get(scores, "names", list, path, []))
    from_prompt = _get(scores, "names_from_prompt", str, path)
    if bool(names) == bool(from_prompt):
        raise CardError(f"{path}: [scores] needs names or names_from_prompt (one of them)")
    value = _get(scores, "value", str, path, JudgeCard.value)
    if "{name}" not in value:
        raise CardError(f"{path}: scores.value must contain {{name}}")
    try:
        groups = re.compile(value.replace("{name}", "x")).groups
        if from_prompt:
            re.compile(from_prompt)
    except re.error as exc:
        raise CardError(f"{path}: a regex in [scores] does not compile ({exc})") from None
    if groups != 1:
        raise CardError(f"{path}: scores.value needs exactly one capture group, the number")
    if from_prompt and any(not re.findall(from_prompt, t, re.M) for t in templates):
        raise CardError(f"{path}: names_from_prompt finds no score name in some template")
    score_range = _get(scores, "range", list, path)
    if score_range is not None and (len(score_range) != 2 or score_range[0] > score_range[1]):
        raise CardError(f"{path}: scores.range is [low, high]")
    combine = _get(scores, "combine", str, path, "mean")
    if combine not in COMBINE:
        raise CardError(f"{path}: scores.combine is one of {sorted(COMBINE)}")
    return JudgeCard(
        name=name, version=data["version"], model=data["model"], path=path,
        title=_get(data, "title", str, path, "") or name, measures=_get(data, "measures", str, path, ""),
        how=_get(data, "how", str, path, ""), metric_prefix=_get(data, "metric_prefix", str, path, ""),
        images=images, prompt_text=text, prompt_by_type=by_type, instruction_placeholder=placeholder,
        type_map=dict(type_map), default_type=default_type, names=names, names_from_prompt=from_prompt, value=value,
        score_range=tuple(score_range) if score_range else None, combine=combine,
        temperature=float(_get(decoding, "temperature", (int, float), path, 0.0)),
        max_tokens=int(_get(decoding, "max_tokens", int, path, 256)),
        max_model_len=int(_get(engine, "max_model_len", int, path, 8192)),
        max_pixels=_get(engine, "max_pixels", int, path),
        validation_result=_get(validation, "result", str, path, "") or f"artifacts/judge_validation/{name}/VCREWARD_RESULT.json",
        validation_rule=_get(validation, "rule", str, path, "") or f"{name} (higher score wins)",
        prompt_files=tuple(files),
    )


def _read(target: Path, card: Path) -> str:
    try:
        return target.read_text(encoding="utf-8")
    except OSError as exc:
        raise CardError(f"{card}: cannot read {target} ({exc})") from None


def card_dirs(environ: dict[str, str] | None = None) -> list[Path]:
    """Where cards are looked for: judges/ here, EDITPACE_JUDGE_CARDS, and installed packages' entry points."""
    dirs = [CARDS_DIR]
    value = (os.environ if environ is None else environ).get(CARDS_ENV, "")
    dirs += [Path(p).expanduser() for p in value.split(os.pathsep) if p]
    try:
        from importlib.metadata import entry_points

        for point in entry_points(group=ENTRY_POINTS):
            loaded = point.load()
            dirs.append(Path(loaded() if callable(loaded) else loaded))
    except Exception:  # noqa: BLE001 - a broken plugin package must not stop the toolkit
        pass
    return dirs


def find_cards(dirs: list[Path] | None = None) -> dict[str, JudgeCard]:
    """Every card in ``dirs`` (default card_dirs()) by name; CardError for a bad card or a name used twice."""
    found: dict[str, JudgeCard] = {}
    for folder in card_dirs() if dirs is None else dirs:
        for path in sorted(Path(folder).glob("*.toml")) if Path(folder).is_dir() else []:
            card = load_card(path)
            if card.name in found:
                raise CardError(f"judge card {card.name!r} is defined twice: {found[card.name].path} and {path}")
            found[card.name] = card
    return found
