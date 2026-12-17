"""EditScore scores combined as in the official package: PQ = min(naturalness, artifacts)."""
from __future__ import annotations

import json
import math
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from editpace.toolkit.editscore_official import answer_scores, official_scores  # noqa: E402


def row(sc: str, pq: str, **stored: float) -> dict:
    """A stored judge row as run_editscore.py wrote it (stored values from before 2026-11-18)."""
    return {"sample_id": "s", "seed": 42, "parse_ok": True, "sc_raw": sc, "pq_raw": pq, **stored}


SC = '<think>\n\n</think>\n\n{\n"reasoning" : "fine",\n"score" : [25, 23]\n}'


class AnswerScoresTest(unittest.TestCase):
    def test_numbers_of_the_score_list_on_a_ten_point_scale(self) -> None:
        self.assertEqual(answer_scores('{"reasoning" : "ok", "score" : [19, 21]}'), [7.6, 8.4])
        self.assertEqual(answer_scores('{"score": [10]}'), [4.0])

    def test_unparseable_or_out_of_range_answers_give_none(self) -> None:
        self.assertIsNone(answer_scores("no score here"))
        self.assertIsNone(answer_scores('{"score" : []}'))
        self.assertIsNone(answer_scores('{"score" : [30, 20]}'))


class OfficialScoresTest(unittest.TestCase):
    def test_perceptual_quality_is_the_smaller_of_naturalness_and_artifacts(self) -> None:
        scores = official_scores(row(SC, '{"score" : [21, 15]}', prompt_following=10.0, consistency=9.2,
                                     perceptual_quality=8.4))
        self.assertAlmostEqual(scores["perceptual_quality"], 6.0)
        self.assertAlmostEqual(scores["overall"], math.sqrt(9.2 * 6.0))
        self.assertEqual((scores["prompt_following"], scores["consistency"]), (10.0, 9.2))

    def test_same_result_when_naturalness_is_already_the_smaller_score(self) -> None:
        scores = official_scores(row(SC, '{"score" : [19, 21]}', prompt_following=10.0, consistency=9.2,
                                     perceptual_quality=7.6, overall=math.sqrt(9.2 * 7.6)))
        self.assertAlmostEqual(scores["perceptual_quality"], 7.6)
        self.assertAlmostEqual(scores["overall"], math.sqrt(9.2 * 7.6))

    def test_a_stored_value_that_the_raw_answer_does_not_reproduce_is_an_error(self) -> None:
        with self.assertRaisesRegex(ValueError, "prompt_following"):
            official_scores(row(SC, '{"score" : [19, 21]}', prompt_following=9.6, consistency=9.2,
                                perceptual_quality=7.6))
        with self.assertRaisesRegex(ValueError, "naturalness"):
            official_scores(row(SC, '{"score" : [19, 21]}', prompt_following=10.0, consistency=9.2,
                                perceptual_quality=8.0))

    def test_rows_without_raw_answers_keep_their_stored_scores(self) -> None:
        stored = {"overall": 7.0, "prompt_following": 8.0, "consistency": 7.5, "perceptual_quality": 6.5}
        self.assertEqual(official_scores({"parse_ok": True, **stored}), stored)

    def test_rows_without_a_usable_answer_give_none(self) -> None:
        self.assertIsNone(official_scores({"parse_ok": False, "sc_raw": SC, "pq_raw": ""}))
        self.assertIsNone(official_scores(row('{"score" : [25]}', '{"score" : [19, 21]}')))


class RunEditScoreTest(unittest.TestCase):
    def test_new_rows_store_the_official_perceptual_quality(self) -> None:
        sys.path.insert(0, str(PROJECT_ROOT / "scripts" / "local_judges"))
        from editpace.jobs.run_editscore import combine

        scores = combine([10.0, 9.2], [8.4, 6.0])
        self.assertEqual(scores, {"prompt_following": 10.0, "consistency": 9.2, "perceptual_quality": 6.0,
                                  "overall": math.sqrt(9.2 * 6.0)})
        self.assertEqual(official_scores(row(SC, '{"score" : [21, 15]}', **scores))["overall"], scores["overall"])


class ToolkitEvaluatorTest(unittest.TestCase):
    def test_editscore_evaluator_averages_the_official_scores_over_seeds(self) -> None:
        from editpace.toolkit.evaluators import EditScore

        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            judge = run / "results" / "local_judge"
            judge.mkdir(parents=True)
            for seed, pq in ((42, "[21, 15]"), (1042, "[19, 21]")):
                stored = {"prompt_following": 10.0, "consistency": 9.2,
                          "perceptual_quality": json.loads(pq)[0] / 2.5}
                stored["overall"] = math.sqrt(9.2 * stored["perceptual_quality"])
                line = json.dumps({**row(SC, '{"score" : ' + pq + "}", **stored), "seed": seed})
                (judge / f"editscore_qwen3vl8b_seed{seed}.jsonl").write_text(line + "\n", encoding="utf-8")

            class Record:
                run_dir = str(run)

            scores = EditScore.scores(Record())["s"]
        self.assertAlmostEqual(scores["perceptual_quality"], (6.0 + 7.6) / 2)
        self.assertAlmostEqual(scores["overall"], (math.sqrt(9.2 * 6.0) + math.sqrt(9.2 * 7.6)) / 2)


if __name__ == "__main__":
    unittest.main()
