from __future__ import annotations

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


REPRODUCE = load("arm_ebm_reproduce", ROOT / "repro/src/reproduce.py")
VERIFY = load("arm_ebm_verify", ROOT / "repro/src/independent_verify.py")
GATE = load("arm_ebm_gate", ROOT / "repro/src/prepublish_gate.py")


class ReproductionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.result = json.loads((ROOT / "outputs/full_results.json").read_text())

    def test_live_contract_has_five_exact_claims(self):
        contract = json.loads((ROOT / "repro/configs/jury_claims.json").read_text())
        self.assertEqual(contract["paper"], "997oprE4sh")
        self.assertEqual(len(contract["claims"]), 5)
        self.assertIn("Proposition 3.2", contract["claims"][0])
        self.assertIn("Proposition 4.1", contract["claims"][2])
        self.assertIn("2T", contract["claims"][3])
        self.assertIn("O(V^T)", contract["claims"][4])

    def test_exact_full_grids_and_all_claims_pass(self):
        structural = VERIFY.validate_result(self.result)
        self.assertTrue(all((structural["counts_pass"], structural["unique_bijection_grid"], structural["unique_kl_grid"], structural["raw_thresholds_pass"], structural["horizon_control_pass"], structural["cost_scope_disclosed"])))
        self.assertTrue(self.result["all_claims_passed"])
        self.assertEqual(self.result["summary"]["claim_1"]["sequence_probability_cells"], 49560)

    def test_independent_direct_enumerator_passes(self):
        independent = VERIFY.verify_independent_examples()
        self.assertTrue(independent["passed"])
        self.assertEqual(independent["examples"], 12)

    def test_missing_or_duplicate_grid_cell_is_rejected(self):
        altered = dict(self.result)
        altered["bijection_rows"] = self.result["bijection_rows"][:-1]
        self.assertFalse(VERIFY.validate_result(altered)["counts_pass"])
        altered = dict(self.result)
        altered["kl_rows"] = self.result["kl_rows"][:-1] + [self.result["kl_rows"][0]]
        self.assertFalse(VERIFY.validate_result(altered)["unique_kl_grid"])

    def test_destructive_controls_are_detected_everywhere(self):
        summary = self.result["summary"]["controls"]
        self.assertEqual(summary["omit_lookahead_detected"], 300)
        self.assertEqual(summary["wrong_inverse_sign_detected"], 300)
        horizon = self.result["horizon_factor_control"]
        self.assertTrue(horizon["incorrect_bound_rejected"])
        self.assertTrue(horizon["correct_bound_passed"])

    def test_cost_claim_is_scoped_and_exact(self):
        rows = self.result["conversion_cost_rows"]
        self.assertEqual(len(rows), 35)
        boundary = next(row for row in rows if row["V"] == 8 and row["T"] == 8)
        self.assertEqual(boundary["ebm_to_arm_full_tree_operations"], 16777216)
        self.assertEqual(boundary["arm_to_ebm_sequence_query_operations"], 64)
        self.assertEqual(boundary["ratio"], 262144)
        self.assertIn("state merging", self.result["conversion_cost_scope"]["fixed_context_lattice_control"])

    def test_target_construction_reproduces_distribution(self):
        tree = REPRODUCE.ResponseTree(2, 4)
        sequences = tuple(tree.sequences())
        target = [index / sum(range(1, len(sequences) + 1)) for index in range(1, len(sequences) + 1)]
        logits = tree.logits_for_target(target)
        rewards = tree.logits_to_reward(logits)
        _, ebm_log, arm_log = tree.distributions(rewards, logits)
        for expected, left, right in zip(target, ebm_log, arm_log):
            self.assertAlmostEqual(expected, float(__import__("math").exp(left)), places=13)
            self.assertAlmostEqual(expected, float(__import__("math").exp(right)), places=13)

    def test_bundle_roundtrip_and_source_mutation_rejection(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "source.json"
            bundle = Path(directory) / "bundle.jsonl"
            source.write_text('{"value":1}\n')
            record = {"path": str(source), "sha256": GATE.sha256(source), "size": source.stat().st_size, "encoding": "json", "payload": {"value": 1}}
            bundle.write_text(json.dumps(record) + "\n")
            source.write_text('{"value":2}\n')
            with self.assertRaises(RuntimeError):
                GATE.validate_artifact_bundle(bundle, (source,))

    def test_publisher_is_github_first_then_atomic_queue(self):
        script = (ROOT / "repro/src/publish_after_gate.sh").read_text()
        push = script.index('gh repo create "$gh_repo"')
        enqueue = script.index("enqueue_backlog.py")
        direct_publish = "trackio logbook publish" in script or "hf repo create" in script
        self.assertLess(push, enqueue)
        self.assertFalse(direct_publish)


if __name__ == "__main__":
    unittest.main()
