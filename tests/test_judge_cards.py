"""Judge cards: loading and checking a card, prompts and score reading, the card evaluators, validation, the commands."""
from __future__ import annotations

import io
import json
import shutil
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest import mock

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(PROJECT_ROOT / "tests"))

from editpace.common import write_jsonl  # noqa: E402
from editpace.toolkit import evaluators as ev  # noqa: E402
from editpace.toolkit import judge_cards as jc  # noqa: E402
from editpace.toolkit import judge_validation as jv  # noqa: E402
from editpace.toolkit.scores import cards  # noqa: E402
from editpace.toolkit.stats import paired_bootstrap_ci  # noqa: E402
from test_evaluators import make_run  # noqa: E402

IMGEDIT = PROJECT_ROOT / "src" / "editpace" / "judges" / "imgedit_judge.toml"
SIMPLE = '''
name = "tk_simple"
version = "tk-simple-v1"
model = "/weights/simple"
[prompt]
text = "Rate the edit: {instruction}. Answer Quality: N and Faithfulness: N."
[scores]
names = ["Quality", "Faithfulness"]
range = [0, 10]
combine = "min"
'''


def write_card(folder: Path, text: str, name: str = "card.toml") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text(text, encoding="utf-8")
    return folder / name


class TempCase(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp, ignore_errors=True)


class LoadCardTest(TempCase):
    def test_the_imgedit_card_loads_with_one_template_per_type(self) -> None:
        card = jc.load_card(IMGEDIT)
        self.assertEqual((card.name, card.prefix, card.version), ("imgedit_judge", "imgedit", "imgedit-judge-v1"))
        self.assertEqual(sorted(card.prompt_by_type), ["action", "add", "adjust", "background", "compose", "extract",
                                                       "remove", "replace", "style"])
        for kind, template in card.prompt_by_type.items():
            with self.subTest(kind):
                self.assertEqual(len(card.score_names(template)), 3)

    def test_a_bad_card_is_refused_with_what_to_fix(self) -> None:
        bad = {
            "no version": SIMPLE.replace('version = "tk-simple-v1"\n', ""),
            "bad name": SIMPLE.replace('"tk_simple"', '"Simple Judge"'),
            "two prompts": SIMPLE.replace("[scores]", 'file = "x.txt"\n[scores]'),
            "no placeholder": SIMPLE.replace("{instruction}", "the edit"),
            "value without name": SIMPLE.replace("combine", 'value = "([0-9]+)"\ncombine'),
            "two groups": SIMPLE.replace("combine", "value = '{name}: ([0-9]+)/([0-9]+)'\ncombine"),
            "unknown combine": SIMPLE.replace('"min"', '"median"'),
            "names twice": SIMPLE.replace("range", "names_from_prompt = 'x'\nrange"),
            "not toml": "name = ",
        }
        for label, text in bad.items():
            with self.subTest(label), self.assertRaises(jc.CardError):
                jc.load_card(write_card(self.tmp, text))
        mapped = IMGEDIT.read_text(encoding="utf-8").replace('subject-add = "add"', 'subject-add = "insert"')
        write_card(self.tmp, mapped, "imgedit.toml")
        shutil.copytree(PROJECT_ROOT / "src" / "editpace" / "judges" / "prompts", self.tmp / "prompts")
        with self.assertRaisesRegex(jc.CardError, "insert"):
            jc.load_card(self.tmp / "imgedit.toml")

    def test_cards_come_from_judges_the_env_folders_and_a_name_is_used_once(self) -> None:
        extra = self.tmp / "mine"
        write_card(extra, SIMPLE)
        found = jc.find_cards(jc.card_dirs({jc.CARDS_ENV: str(extra)}))
        self.assertEqual(sorted(found), ["imgedit_judge", "tk_simple"])
        write_card(self.tmp / "other", SIMPLE)
        with self.assertRaisesRegex(jc.CardError, "defined twice"):
            jc.find_cards([extra, self.tmp / "other"])


class PromptAndScoreTest(TempCase):
    def test_tasks_pick_templates_and_the_instruction_is_filled_in(self) -> None:
        card = jc.load_card(IMGEDIT)
        self.assertEqual(card.request("background_change", "x")[0], "background")
        self.assertEqual(card.request("remove", "x")[0], "remove")  # a type of its own
        self.assertEqual(card.request("never_seen", "x")[0], "adjust")  # default_type
        kind, prompt, names = card.request("subject-add", "add a dog")
        self.assertIn("add a dog", prompt)
        self.assertNotIn("<edit_prompt>", prompt)
        self.assertEqual(names[0], "Prompt Compliance")

    def test_replies_are_read_by_name_within_range(self) -> None:
        card = jc.load_card(IMGEDIT)
        _, _, names = card.request("color_alter", "x")
        good = "Brief reasoning: fine.\nPrompt Compliance: 5\nVisual Seamlessness: **4**\nPhysical & Detail Fidelity: 3"
        self.assertEqual(card.row(good, names)["score"], 4.0)
        self.assertEqual(card.row(good, names)["scores"]["Visual Seamlessness"], 4)
        for bad in ("Score 1: 3 (Acceptable)\nScore 2: 3", good.replace(": 3", ": 6"), "", None):
            self.assertEqual(card.row(bad, names)["parse_ok"], False)

    def test_a_single_prompt_card_combines_with_min(self) -> None:
        card = jc.load_card(write_card(self.tmp, SIMPLE))
        kind, prompt, names = card.request("anything", "make it red")
        self.assertEqual((kind, names), (None, ("Quality", "Faithfulness")))
        self.assertIn("make it red", prompt)
        self.assertEqual(card.row("Quality: 8.5, Faithfulness: 6", names)["score"], 6)


class CardEvaluatorTest(TempCase):
    def setUp(self) -> None:
        super().setUp()
        self.card = jc.load_card(write_card(self.tmp, SIMPLE))
        self.cls = cards.card_evaluator(self.card)
        self.ref, self.run = (make_run(self.tmp, name, samples=("s1", "s2", "s3")) for name in ("d0", "fast"))

    def write(self, record, scores: dict, key: str = "score") -> None:
        write_jsonl(Path(record.run_dir) / "results" / "local_judge" / f"{self.card.tag}.jsonl",
                    [{"sample_id": s, "parse_ok": v is not None, key: v} for s, v in scores.items()])

    def test_the_imgedit_card_is_registered_off_by_default_and_info_until_validated(self) -> None:
        judge = ev.EVALUATORS["imgedit_judge"]
        self.assertFalse(judge.default)
        self.assertEqual([m.name for m in judge.metrics], ["imgedit_mean", "imgedit_delta", "imgedit_parse_failures"])
        self.assertEqual({m.name: m.role for m in judge.metrics}["imgedit_delta"], "warn")

    def test_collect_gives_mean_paired_interval_and_failures_and_reads_old_rows(self) -> None:
        self.write(self.ref, {"s1": 8.0, "s2": 6.0, "s3": 9.0}, key="mean")  # a row written before cards
        self.write(self.run, {"s1": 7.0, "s2": 6.0, "s3": None})
        with mock.patch("editpace.toolkit.evaluators.photo_ids", return_value={}):
            rows = {r["metric"]: r for r in self.cls().collect(self.run, self.ref)}
        self.assertEqual(rows["tk_simple_mean"]["value"], 6.5)
        self.assertAlmostEqual(rows["tk_simple_parse_failures"]["value"], 1 / 3)
        self.assertEqual([rows["tk_simple_delta"][k] for k in ("value", "ci_lo", "ci_hi")],
                         list(paired_bootstrap_ci([-1.0, 0.0], clusters=["s1", "s2"])))
        self.assertEqual(ev.undeclared_metrics(self.cls(), list(rows.values())), [])

    def test_the_command_runs_the_card_script_with_its_model(self) -> None:
        with mock.patch.object(cards, "split_manifest", return_value=(Path("m.jsonl"), "screen")):
            argv = self.cls().commands([self.ref, self.run], self.ref, 0)[0]
        self.assertEqual(tuple(argv[1:3]), cards.SCRIPT)
        self.assertEqual((argv[argv.index("--card") + 1], argv[argv.index("--model") + 1]),
                         (str(self.card.path), "/weights/simple"))
        self.assertEqual([argv[i + 1] for i, a in enumerate(argv) if a == "--run"], [self.ref.run_dir, self.run.run_dir])
        with mock.patch.object(cards, "judge_models", return_value=Path("/models")):
            self.assertEqual(cards.model_path(jc.load_card(IMGEDIT)), Path("/models/ImgEdit-Judge"))


class ValidationTest(TempCase):
    def make(self, right_every: int) -> tuple[jc.JudgeCard, Path]:
        """A card whose rows pick the expert's side except on every right_every-th pair (0: always right)."""
        result = self.tmp / "val" / "RESULT.json"
        card = jc.load_card(write_card(self.tmp / "cards", SIMPLE + f'[validation]\nresult = "{result}"\nrule = "simple"\n'))
        export = self.tmp / "export"
        labels = [{"key": f"k{i}", "task": "t", "winner": "Image A" if i % 3 else "Image B"} for i in range(40)]
        write_jsonl(export / "labels.jsonl", labels)
        rows = []
        for i, label in enumerate(labels):
            right = label["winner"][-1]
            wrong = bool(right_every) and i % right_every == 0
            for image in "AB":
                better = (image == right) != wrong
                rows.append({"key": label["key"], "image": image, "parse_ok": True, "score": 7 if better else 5})
        write_jsonl(jv.raw_dir(card) / f"card_{card.name}_shard0of2.jsonl", rows[:40])
        write_jsonl(jv.raw_dir(card) / f"card_{card.name}_shard1of2.jsonl", rows[40:])
        return card, export

    def test_the_summary_counts_picks_and_the_gate_reads_it(self) -> None:
        card, export = self.make(right_every=4)
        summary = jv.summarize(card, export, jv.raw_dir(card))
        self.assertAlmostEqual(summary["accuracy"], 30 / 40)
        self.assertEqual((summary["coverage"], summary["parse_failures"], summary["replies"]), (1.0, 0, 80))
        target = jv.write_result(card, export, summary)
        data = json.loads(target.read_text(encoding="utf-8"))
        self.assertEqual(data["rules"]["simple"]["n"], 40)
        cls = cards.card_evaluator(card)
        self.assertEqual(ev.validation_status(cls())[0], summary["accuracy_ci95"][0] > ev.VCREWARD_BASELINE)

    def test_validate_from_raw_writes_the_result_and_reports_the_gate(self) -> None:
        from editpace import cli as toolkit

        card, export = self.make(right_every=0)
        cls = cards.card_evaluator(card)
        ev.register_evaluator(cls)
        self.addCleanup(ev.unregister_evaluator, card.name)
        with mock.patch.dict(cards.CARDS, {card.name: card}), redirect_stdout(io.StringIO()) as out:
            code = toolkit.main(["judge", "validate", card.name, "--export-dir", str(export), "--from-raw"])
        self.assertEqual(code, 0, out.getvalue())
        self.assertIn("gate: passed", out.getvalue())
        self.assertTrue(Path(card.validation_result).exists())


class SpreadTest(unittest.TestCase):
    def test_a_limit_takes_pairs_across_the_whole_sorted_set(self) -> None:
        import importlib.util  # by path: scripts/run_judge.py (the API judges) has the same module name

        spec = importlib.util.spec_from_file_location("card_run_judge",
                                                      PROJECT_ROOT / "src" / "editpace" / "jobs" / "run_judge.py")
        run_judge = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(run_judge)

        pairs = [{"task": t} for t in "aaaabbbbcccc"]
        self.assertEqual([p["task"] for p in run_judge.spread(pairs, 3)], ["a", "b", "c"])
        self.assertEqual(run_judge.spread(pairs, 50), pairs)


class CommandTest(unittest.TestCase):
    def test_list_and_test_with_a_reply(self) -> None:
        from editpace import cli as toolkit

        with redirect_stdout(io.StringIO()) as out:
            self.assertEqual(toolkit.main(["judge", "list"]), 0)
        self.assertIn("imgedit_judge", out.getvalue())
        reply = "Score 1: 3 (Acceptable)\nScore 2: 3\nObjects match: False"  # what ImgEdit-Judge answers to background
        with redirect_stdout(io.StringIO()) as out:
            code = toolkit.main(["judge", "test", "imgedit_judge", "--task", "background_change", "--reply", reply])
        self.assertEqual(code, 1)
        self.assertIn('"parse_ok": false', out.getvalue())
        with redirect_stderr(io.StringIO()) as err:
            self.assertEqual(toolkit.main(["judge", "test", "imgedt", "--reply", "x"]), 2)
        self.assertIn("did you mean imgedit_judge", err.getvalue())


if __name__ == "__main__":
    unittest.main()
