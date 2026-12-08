"""CPU tests with the upstream synthetic fixture and small in-memory examples."""

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.models.extractor.baselines import lead_k_scores, textrank_scores
from src.models.extractor.evidence import build_evidence_bundle
from src.models.extractor.records import load_document, validate_document
from src.models.extractor.selection import select_sentences

FIXTURE = Path(__file__).parent / "fixtures" / "document_record_v1.json"


class DocumentTests(unittest.TestCase):
    def setUp(self):
        self.record = load_document(FIXTURE)

    def test_original_fixture_is_synthetic_and_compatible(self):
        self.assertEqual(
            hashlib.sha256(FIXTURE.read_bytes()).hexdigest(),
            "6875a57b801ae3e66bf84cd3a56528f8510e4b86fba2269e602bfc8f7e506dc6",
        )
        self.assertTrue(self.record["metadata"]["synthetic"])
        self.assertEqual(self.record["annotation_status"], "unlabeled")
        self.assertEqual(len(self.record["sentences"]), 5)
        self.assertEqual(len(self.record["facts"]), 3)

    def test_empty_lists_are_valid(self):
        self.record.update(pages=[], sentences=[], facts=[])
        self.assertEqual(validate_document(self.record)["sentences"], [])

    def test_rejects_wrong_schema_version(self):
        self.record["schema_version"] = "2"
        with self.assertRaisesRegex(ValueError, "schema_version"):
            validate_document(self.record)

    def test_rejects_duplicate_sentence_id(self):
        self.record["sentences"][1]["sentence_id"] = "p1-s1"
        with self.assertRaisesRegex(ValueError, "sentence_id"):
            validate_document(self.record)

    def test_rejects_cross_document_sentence(self):
        self.record["sentences"][0]["document_id"] = "other"
        with self.assertRaisesRegex(ValueError, "another document"):
            validate_document(self.record)

    def test_rejects_missing_sentence_page(self):
        self.record["sentences"][0]["page"] = 3
        with self.assertRaisesRegex(ValueError, "unknown page"):
            validate_document(self.record)

    def test_rejects_inconsistent_span(self):
        self.record["sentences"][0]["source_span"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "source_span"):
            validate_document(self.record)

    def test_checks_supplied_span_without_coordinate_marker(self):
        sentence = self.record["sentences"][0]
        del sentence["span_coordinate"]
        sentence["source_span"] = [0, 1]
        with self.assertRaisesRegex(ValueError, "source_span"):
            validate_document(self.record)

    def test_rejects_duplicate_order(self):
        self.record["sentences"][1]["source_order"] = 0
        with self.assertRaisesRegex(ValueError, "source_order"):
            validate_document(self.record)


class RankingTests(unittest.TestCase):
    def setUp(self):
        self.sentences = [
            {"sentence_id": "s2", "text": "doanh thu lợi nhuận", "source_order": 1},
            {"sentence_id": "s1", "text": "doanh thu", "source_order": 0},
            {"sentence_id": "s3", "text": "lợi nhuận", "source_order": 2},
            {"sentence_id": "s4", "text": "độc lập", "source_order": 3},
        ]

    def test_lead_scores_follow_source_order(self):
        scores = lead_k_scores(self.sentences)
        self.assertEqual(scores, {"s1": 1.0, "s2": 0.5, "s3": 1 / 3, "s4": 0.25})

    def test_textrank_promotes_connected_sentence(self):
        scores = textrank_scores(self.sentences)
        self.assertIsNotNone(scores)
        assert scores is not None
        self.assertEqual(max(scores, key=lambda sentence_id: scores[sentence_id]), "s2")
        self.assertLess(scores["s4"], scores["s2"])
        self.assertAlmostEqual(sum(scores.values()), 1.0)
        self.assertEqual(scores, textrank_scores(list(reversed(self.sentences))))

    def test_blank_sentence_does_not_change_either_ranker(self):
        blank = {"sentence_id": "blank", "text": "  ", "source_order": 0}
        shifted = [
            {**sentence, "source_order": sentence["source_order"] + 1}
            for sentence in self.sentences
        ]
        for rank in (lead_k_scores, textrank_scores):
            with self.subTest(rank=rank.__name__):
                self.assertEqual(rank(self.sentences), rank([blank, *shifted]))

    def test_textrank_reaches_stationary_scores_on_bipartite_graph(self):
        # Two leaves point to the center and one sentence is isolated.
        scores = textrank_scores(self.sentences)
        assert scores is not None
        damping = 0.85
        isolated = (1 - damping) / (4 - damping)
        base = isolated
        center = base * (1 + 2 * damping) / (1 - damping**2)
        leaf = base + damping * center / 2
        for name, expected in {"s1": leaf, "s2": center, "s3": leaf, "s4": isolated}.items():
            self.assertAlmostEqual(scores[name], expected, places=7)

    def test_textrank_matches_weighted_cosine_transition(self):
        texts = ["thu", "thu thu lãi", "thu lãi"]
        sentences = [
            {"sentence_id": str(i), "text": text, "source_order": i} for i, text in enumerate(texts)
        ]
        scores = textrank_scores(sentences)
        assert scores is not None

        # Manual TF-IDF vectors are (1, 0), (2, idf), and (1, idf).
        idf = 1 + math.log(4 / 3)
        norm_b = math.hypot(2, idf)
        norm_c = math.hypot(1, idf)
        ab, ac, bc = 2 / norm_b, 1 / norm_c, (2 + idf**2) / (norm_b * norm_c)
        base = (1 - 0.85) / 3
        a, b, c = [scores[str(i)] for i in range(3)]
        self.assertAlmostEqual(a, base + 0.85 * (b * ab / (ab + bc) + c * ac / (ac + bc)))
        self.assertAlmostEqual(b, base + 0.85 * (a * ab / (ab + ac) + c * bc / (ac + bc)))
        self.assertAlmostEqual(c, base + 0.85 * (a * ac / (ab + ac) + b * bc / (ab + bc)))

    def test_textrank_without_edges_signals_fallback(self):
        for sentences in ([], self.sentences[1:]):
            with self.subTest(sentences=sentences):
                self.assertIsNone(textrank_scores(sentences))

    def test_top_k_and_output_order(self):
        scores = {"s1": 0.3, "s2": 0.9, "s3": 0.1, "s4": 1.0}
        selected, used = select_sentences(self.sentences, scores, top_k=2, token_budget=8)
        self.assertEqual([item["sentence_id"] for item in selected], ["s2", "s4"])
        self.assertEqual([item["salience_score"] for item in selected], [0.9, 1.0])
        self.assertEqual(used, 6)
        self.assertNotIn("salience_score", self.sentences[0])

    def test_tie_prefers_earlier_sentence(self):
        scores = dict.fromkeys(("s1", "s2"), 0.5)
        selected, _ = select_sentences(self.sentences, scores, top_k=1, token_budget=8)
        self.assertEqual([item["sentence_id"] for item in selected], ["s1"])

    def test_skips_too_long_sentence_and_fills_remaining_budget(self):
        scores = {"s1": 0.8, "s2": 1.0, "s3": 0.7}
        selected, used = select_sentences(self.sentences, scores, top_k=3, token_budget=4)
        self.assertEqual([item["sentence_id"] for item in selected], ["s2"])
        self.assertEqual(used, 4)
        selected, used = select_sentences(self.sentences, scores, top_k=3, token_budget=2)
        self.assertEqual([item["sentence_id"] for item in selected], ["s1"])
        self.assertEqual(used, 2)

    def test_replaceable_budget_counter_sees_source_order(self):
        seen = []

        def count(text):
            seen.append(text)
            return len(text.split()) + 1

        scores = {"s1": 0.5, "s3": 0.9}
        selected, used = select_sentences(
            self.sentences, scores, top_k=2, token_budget=5, count_tokens=count
        )
        self.assertEqual(seen, ["lợi nhuận", "doanh thu\nlợi nhuận"])
        self.assertEqual([item["sentence_id"] for item in selected], ["s1", "s3"])
        self.assertEqual(used, 5)

    def test_empty_blank_small_budget_or_below_threshold_select_nothing(self):
        blank = {"sentence_id": "blank", "text": "  \n", "source_order": 0}
        cases = [
            ([], {"s1": 0.7}, 2, 6, 0.0),
            ([blank], {"blank": 1.0}, 2, 6, 0.0),
            (self.sentences, {"s1": 0.7}, 0, 6, 0.0),
            (self.sentences, {"s1": 0.7}, 2, 0, 0.0),
            (self.sentences, {"s1": 0.7}, 2, 1, 0.0),
            (self.sentences, {"s1": 0.7}, 2, 6, 0.8),
        ]
        for sentences, scores, top_k, budget, minimum in cases:
            with self.subTest(top_k=top_k, budget=budget, minimum=minimum):
                self.assertEqual(
                    select_sentences(
                        sentences, scores, top_k=top_k, token_budget=budget, min_salience=minimum
                    ),
                    ([], 0),
                )

    def test_rejects_bad_limits_and_nonfinite_scores(self):
        for top_k, budget, minimum, score in [
            (-1, 5, 0.0, 0.5),
            (1, -1, 0.0, 0.5),
            (1, 5, float("nan"), 0.5),
            (1, 5, 0.0, float("inf")),
        ]:
            with self.subTest(top_k=top_k, budget=budget, minimum=minimum, score=score):
                with self.assertRaises(ValueError):
                    select_sentences(
                        self.sentences,
                        {"s1": score},
                        top_k=top_k,
                        token_budget=budget,
                        min_salience=minimum,
                    )


class BundleTests(unittest.TestCase):
    def setUp(self):
        self.record = load_document(FIXTURE)
        self.selected = [{**self.record["sentences"][0], "salience_score": 1.0}]

    def test_keeps_source_fields_and_omits_cell_only_facts(self):
        bundle = build_evidence_bundle(self.record, self.selected, method="lead-k", tokens_used=12)
        self.assertEqual(bundle["status"], "OK")
        self.assertEqual(bundle["contract_status"], "proposal_tv2")
        self.assertEqual(bundle["document_id"], self.record["document_id"])
        self.assertEqual(
            bundle["sentences"],
            [{**self.selected[0], "page_provenance": "synthetic_fixture"}],
        )
        self.assertEqual(bundle["facts"], [])
        self.assertEqual(len(self.record["facts"]), 3)

    def test_copies_fact_only_when_all_references_were_selected(self):
        # Synthetic edges solely for this test, never human-reviewed gold.
        direct = {"fact_id": "synthetic-direct", "evidence_ids": ["p1-s1"], "value": "1.00"}
        mixed = {"fact_id": "synthetic-mixed", "evidence_ids": ["p1-s1", "p1-t1-r1-c1"]}
        self.record["facts"].extend([direct, mixed])
        bundle = build_evidence_bundle(self.record, self.selected, method="lead-k", tokens_used=12)
        self.assertEqual(bundle["facts"], [direct])


class CliTests(unittest.TestCase):
    def run_baseline(self, *args, path=FIXTURE):
        return subprocess.run(
            [sys.executable, "-m", "src.models.extractor", "baseline", str(path), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )

    def test_both_methods_work_on_original_fixture(self):
        for method in ("lead-k", "textrank"):
            with self.subTest(method=method):
                result = self.run_baseline(
                    "--method", method, "--top-k", "2", "--token-budget", "25"
                )
                self.assertEqual(result.returncode, 0, result.stderr)
                bundle = json.loads(result.stdout)
                self.assertEqual(bundle["method"], method)
                self.assertEqual(bundle["status"], "OK")
                self.assertEqual(len(bundle["sentences"]), 2)
                self.assertLessEqual(bundle["tokens_used"], 25)
                order = [sentence["source_order"] for sentence in bundle["sentences"]]
                self.assertEqual(order, sorted(order))
                self.assertEqual(bundle["facts"], [])

    def test_stdout_is_utf8_with_cp1252_stdio(self):
        result = subprocess.run(
            [sys.executable, "-m", "src.models.extractor", "baseline", str(FIXTURE)],
            env={**os.environ, "PYTHONIOENCODING": "cp1252:strict", "PYTHONUTF8": "0"},
            capture_output=True,
            check=False,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        output = result.stdout.decode("utf-8")
        expected = "Lợi nhuận tăng 12,5%."
        self.assertIn(expected, output)
        bundle = json.loads(output)
        self.assertEqual(bundle["status"], "OK")
        self.assertEqual(bundle["sentences"][1]["text"], expected)

    def test_textrank_fallback_emits_lead_k_sentence(self):
        record = load_document(FIXTURE)
        record["sentences"] = record["sentences"][:1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "one_sentence.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = self.run_baseline("--method", "textrank", path=path)
        self.assertEqual(result.returncode, 0, result.stderr)
        bundle = json.loads(result.stdout)
        self.assertEqual(bundle["method"], "lead-k")
        self.assertEqual(bundle["sentences"][0]["sentence_id"], "p1-s1")
        self.assertEqual(bundle["sentences"][0]["salience_score"], 1.0)

    def test_budget_without_evidence_exits_nonzero_with_status(self):
        result = self.run_baseline("--token-budget", "1")
        self.assertEqual(result.returncode, 3, result.stderr)
        bundle = json.loads(result.stdout)
        self.assertEqual(bundle["status"], "NO_EVIDENCE")
        self.assertEqual(bundle["sentences"], [])
        self.assertEqual(bundle["tokens_used"], 0)

    def test_empty_document_returns_no_evidence_and_reports_fallback(self):
        record = load_document(FIXTURE)
        record.update(pages=[], sentences=[], facts=[])
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "empty.json"
            path.write_text(json.dumps(record), encoding="utf-8")
            result = self.run_baseline("--method", "textrank", path=path)
        self.assertEqual(result.returncode, 3, result.stderr)
        bundle = json.loads(result.stdout)
        self.assertEqual(bundle["method"], "lead-k")
        self.assertEqual(bundle["status"], "NO_EVIDENCE")

    def test_invalid_json_reports_input_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "malformed.json"
            path.write_text("{", encoding="utf-8")
            result = self.run_baseline(path=path)
        self.assertEqual(result.returncode, 2)
        self.assertIn("error:", result.stderr)
        self.assertEqual(result.stdout, "")
