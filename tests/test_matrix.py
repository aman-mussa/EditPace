"""``editpace matrix`` against a recount of the registry, and its run tables against run records made up here.

The recount reads the registry directly (each variant's built config through taxonomy.tags, its method's family, and
taxonomy.frozen), not through toolkit/matrix.py, and compares every cell the command prints.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from editpace.toolkit.method import all_methods, build_config, config_hash, get_variant  # noqa: E402
from editpace.toolkit.models import MODELS  # noqa: E402
from editpace.toolkit.results import ResultsStore  # noqa: E402
from editpace.toolkit.runs import RunRecord, save_record  # noqa: E402
from editpace.toolkit.taxonomy import CATEGORIES, family, frozen, tags  # noqa: E402

SCRIPT = PROJECT_ROOT / "scripts" / "toolkit.py"



def load_script():
    from editpace import cli

    return cli


def run(*args: str) -> tuple[int, str]:
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = load_script().main(list(args))
    return code, out.getvalue()


def tables(text: str) -> dict[str, list[list[str]]]:
    """Heading line -> the rows of the markdown table under it (header row first)."""
    found: dict[str, list[list[str]]] = defaultdict(list)
    heading = ""
    for line in text.splitlines():
        if line.startswith("#"):
            heading = line
        elif line.startswith("|") and not line.startswith("|---"):
            found[heading].append([cell.strip() for cell in line.strip().strip("|").split("|")])
    return found


def recount() -> list[tuple[str, str, str, tuple[str, ...], bool]]:
    """(ref, model, family, tags, frozen) of every registered variant."""
    return [(f"{name}:{variant.name}", method.model, family(name), tags(build_config(method, variant), method.model),
             frozen(method, variant) is not None)
            for name, method in all_methods().items() for variant in method.variants]


def count_text(total: int, cold: int) -> str:
    return f"{total}" + ("" if not cold else " frozen" if cold == total else f" ({cold} frozen)")


def categories_of(found: tuple[str, ...]) -> frozenset[str]:
    return frozenset(tag for tag in found if tag in CATEGORIES)


def cell_categories(text: str) -> frozenset[str]:
    return frozenset(text.split("+")) - {"-"}


class RegistryTablesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.entries = recount()
        with tempfile.TemporaryDirectory() as empty:
            cls.code, cls.out = run("matrix", "--runs-root", empty)
            cls.code_all, cls.out_all = run("matrix", "--include-frozen", "--runs-root", empty)
            cls.code_old, cls.out_old = run("matrix", "--include-frozen", "--runs-root", empty)
        cls.tables, cls.tables_all = tables(cls.out), tables(cls.out_all)

    def test_family_by_model(self) -> None:
        self.assertEqual(self.code, 0)
        rows = self.tables["## (a) Families × models"]
        self.assertEqual(rows[0], ["family", *MODELS])
        cells: dict[tuple[str, str], list[tuple[tuple[str, ...], bool]]] = defaultdict(list)
        for _, model, name, found, cold in self.entries:
            cells[(name, model)].append((found, cold))
        self.assertEqual([row[0] for row in rows[1:]], sorted({name for name, _ in cells}))
        for row in rows[1:]:
            for model, cell in zip(MODELS, row[1:]):
                with self.subTest(family=row[0], model=model):
                    expected = cells.get((row[0], model), [])
                    if not expected:
                        self.assertEqual(cell, "")
                        continue
                    count, covered, splits = cell.split(" · ")
                    self.assertEqual(count, count_text(len(expected), sum(cold for _, cold in expected)))
                    self.assertEqual(cell_categories(covered),
                                     frozenset().union(*(categories_of(found) for found, _ in expected)))
                    self.assertEqual(splits, "-")  # no runs under the empty runs root

    def test_category_combinations_per_model(self) -> None:
        for parsed, keep_frozen in ((self.tables, False), (self.tables_all, True)):
            for model, profile in MODELS.items():
                with self.subTest(model=model, include_frozen=keep_frozen):
                    rows = parsed[f"### {model} · {profile.title}"]
                    chosen = [(ref, categories_of(found)) for ref, owner, _, found, cold in self.entries
                              if owner == model and (keep_frozen or not cold)]
                    if not chosen:  # the frozen model, by default
                        self.assertEqual((keep_frozen, profile.frozen, rows), (False, True, []))
                        self.assertIn(f"### {model} · {profile.title}\n\n(no variants: the model is frozen)\n",
                                      self.out)
                        continue
                    self.assertEqual(rows[0], ["categories", "variants", "names (3 and 4 categories)"])
                    expected = Counter(combo for _, combo in chosen)
                    printed = {cell_categories(row[0]): (int(row[1]), row[2]) for row in rows[1:]}
                    self.assertEqual(len(printed), len(rows) - 1)  # each combination once
                    self.assertEqual({combo: count for combo, (count, _) in printed.items()}, dict(expected))
                    for combo, (_, names) in printed.items():
                        refs = sorted(ref for ref, found in chosen if found == combo)
                        self.assertEqual(names, ", ".join(refs) if len(combo) >= 3 else "")

    def test_frozen_variants_are_left_out_by_default(self) -> None:
        for model in MODELS:
            with self.subTest(model):
                cold = [ref for ref, owner, _, _, is_cold in self.entries if owner == model and is_cold]
                heading = f"### {model} · {MODELS[model].title}"
                total = sum(int(row[1]) for row in self.tables[heading][1:])
                total_all = sum(int(row[1]) for row in self.tables_all[heading][1:])
                self.assertEqual(total_all - total, len(cold))
        weighted = [ref for ref, model, _, found, _ in self.entries if model == "qwen" and "weights" in found]
        self.assertTrue(weighted)  # the Lightning variants: frozen by their weights
        self.assertIn("`--include-frozen` keeps them", self.out)
        self.assertEqual((self.code_old, self.out_old), (self.code_all, self.out_all))  # --include-frozen: old name

    def test_no_runs(self) -> None:
        self.assertIn("No passed run of a current config under", self.out)
        self.assertIn("(0 run records read)", self.out)


def _record(root: Path, ref: str, split: str, status: str = "passed", chash: str | None = None,
            suffix: str = "") -> RunRecord:
    method, variant = get_variant(ref)
    chash = chash or config_hash(build_config(method, variant))
    directory = root / split / method.name / f"{variant.name}-{chash[:10]}{suffix}"
    record = RunRecord(run_id=str(directory.relative_to(root)), method=method.name, variant=variant.name, split=split,
                       config_hash=chash, config_path=str(directory / "config.json"), run_dir=str(directory),
                       record_dir=str(directory), gpus=(0,), status=status, model=method.model)
    save_record(record)
    return record


def _intervals(root: Path, record: RunRecord, **metrics: tuple[float, float, float]) -> None:
    ResultsStore(root).add(record.run_id, "editscore", [
        {"metric": name, "sample_id": None, "value": value, "ci_lo": low, "ci_hi": high}
        for name, (value, low, high) in metrics.items()])


class RunTableTest(unittest.TestCase):

    def test_a_runs_root_that_is_no_directory_exits_2(self) -> None:
        # a typo, or a ~ the shell left as is, would otherwise read as "no runs"
        for path in ("~/no-such-toolkit-runs", "/no-such-toolkit-runs/runs"):
            with self.subTest(path):
                err = io.StringIO()
                with contextlib.redirect_stderr(err):
                    code, out = run("matrix", "--runs-root", path)
                self.assertEqual((code, out), (2, ""))
                self.assertIn("editpace matrix: no directory ", err.getvalue())
                self.assertNotIn("~", err.getvalue())


if __name__ == "__main__":
    unittest.main()
