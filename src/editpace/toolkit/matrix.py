"""``editpace matrix``: what the registry covers, as markdown on stdout.

(a) family x model, the state of one method on every model in one table: per cell the number of registered variants
    (how many of them are frozen, or ``frozen`` when all are: taxonomy.frozen_reason) and the categories they cover
    between them. The family is taxonomy.family (the method name without its model prefix), so steps, q21_steps and
    f3_steps share a row.
(b) per model, every combination of categories at least one variant has, with the variant names for three and four
    categories. Frozen variants are left out unless ``include_frozen``.

Categories and tags come from the built configs (toolkit/taxonomy.py), as in ``list``.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

from .method import all_methods, build_config
from .models import MODELS
from .taxonomy import CATEGORIES, family, frozen_reason, ordered, tags


@dataclass(frozen=True)
class Entry:
    """One registered variant and what its built config uses."""

    method: str
    variant: str
    model: str
    family: str
    tags: tuple[str, ...]

    @property
    def ref(self) -> str:
        return f"{self.method}:{self.variant}"

    @property
    def categories(self) -> tuple[str, ...]:
        return tuple(tag for tag in self.tags if tag in CATEGORIES)

    @property
    def frozen(self) -> bool:
        return frozen_reason(self.model, self.tags) is not None


def registry() -> list[Entry]:
    return [Entry(name, variant.name, method.model, family(name), tags(build_config(method, variant), method.model))
            for name, method in all_methods().items() for variant in method.variants]


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(header) + " |", "|" + "---|" * len(header),
            *("| " + " | ".join(row) + " |" for row in rows)]


def _joined(names: set[str] | tuple[str, ...]) -> str:
    return "+".join(ordered(set(names))) or "-"


def _count(found: list[Entry]) -> str:
    """``5``, ``5 (2 frozen)``, or ``5 frozen`` when every one is."""
    cold = sum(entry.frozen for entry in found)
    return f"{len(found)}" + ("" if not cold else " frozen" if cold == len(found) else f" ({cold} frozen)")


def family_table(entries: list[Entry]) -> list[str]:
    """Family x model: variants (frozen ones counted) · categories they cover."""
    cells: dict[tuple[str, str], list[Entry]] = defaultdict(list)
    for entry in entries:
        cells[(entry.family, entry.model)].append(entry)
    rows = []
    for name in sorted({entry.family for entry in entries}):
        row = [name]
        for model in MODELS:
            found = cells.get((name, model), [])
            row.append(f"{_count(found)} · {_joined({c for e in found for c in e.categories})}" if found else "")
        rows.append(row)
    return _table(["family", *MODELS], rows)


def combination_tables(entries: list[Entry], include_frozen: bool = False) -> list[str]:
    """Per model, each combination of categories, its number of variants, and their names for three or more
    categories."""
    lines: list[str] = []
    for model, profile in MODELS.items():
        chosen = [e for e in entries if e.model == model and (include_frozen or not e.frozen)]
        combos: dict[tuple[str, ...], list[str]] = defaultdict(list)
        for entry in chosen:
            combos[entry.categories].append(entry.ref)
        order = sorted(combos, key=lambda combo: (-len(combo), [CATEGORIES.index(tag) for tag in combo]))
        rows = [[_joined(combo), str(len(combos[combo])), ", ".join(sorted(combos[combo])) if len(combo) >= 3 else ""]
                for combo in order]
        lines += ["", f"### {model} · {profile.title}", ""]
        empty = "(no variants: the model is frozen)" if profile.frozen and not include_frozen else "(no variants)"
        lines += _table(["categories", "variants", "names (3 and 4 categories)"], rows) if rows else [empty]
    return lines


def render(include_frozen: bool = False) -> str:
    entries = registry()
    lines = ["# EditPace matrix", "",
             f"{len({e.method for e in entries})} methods, {len(entries)} variants, built from the registry now.", "",
             "## (a) Families × models", "",
             "Each cell: registered variants (how many are frozen) · the categories they cover between them.", "",
             *family_table(entries), "",
             "## (b) Category combinations per model", "",
             ("Every variant." if include_frozen else
              "Frozen variants (a frozen model, or other weights) are left out; `--include-frozen` keeps them."),
             *combination_tables(entries, include_frozen)]
    return "\n".join(lines) + "\n"
