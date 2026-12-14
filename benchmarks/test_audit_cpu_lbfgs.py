"""Tests for the CPU workshop benchmark's iteration and quality gates."""

import json
import unittest

from audit_cpu_lbfgs import assess_pair, audit_trial
from compare_cpu_lbfgs import PLAN


def trial(final_loss=0.02, final_l2=0.03, *, accepted=150, cold=4.0):
    initial = {"iterations": 0, "accepted_iterations": 0, "optimizer_value_gradient_calls": 0,
               "field_relative_l2": 1., "common_loss": 4., "elapsed_s": 0.5, "target_met": False}
    check = {"iterations": 10, "accepted_iterations": 10, "optimizer_value_gradient_calls": 14,
             "field_relative_l2": 0.1, "common_loss": 0.5, "elapsed_s": 1.2, "target_met": False}
    final = {"iterations": 150, "accepted_iterations": accepted, "optimizer_value_gradient_calls": 190,
             "field_relative_l2": final_l2, "common_loss": final_loss, "elapsed_s": cold - .2,
             "target_met": final_loss <= .03 and final_l2 <= .05}
    return {"status": "ok", "case": "poisson2d", "seed": 80317, "method": "nexde",
            "validation": [initial, check, final], "final_loss": final_loss, "final_l2": final_l2,
            "time_to_target": final if final["target_met"] else None,
            "attempted_iterations": 150, "accepted_iterations": accepted, "optimizer_value_gradient_calls": 190,
            "audit_value_gradient_calls": 4, "elapsed_to_final_s": cold - .1,
            "first_block_s": .25, "warm_s": .65, "training_blocks_s": [.25, .65],
            "process_wall_s": cold, "host_peak_rss_bytes": 1024}


class ScoreTest(unittest.TestCase):
    plan = json.loads(PLAN.read_text())
    matching = {"loss_relative_difference": 0, "gradient_relative_l2": 0}

    def test_measures_valid_endpoint(self):
        a, b = trial(), trial(cold=8)
        audit_trial(a, self.plan)
        report = assess_pair(a, b, [self.matching], self.plan)
        self.assertEqual(report["fixed_ratios"]["process_wall_s"], .5)
        self.assertLess(report["target_ratio"], 1)

    def test_accuracy_and_same_iteration_budget_are_independent(self):
        fast = trial(0.029, 0.041, accepted=149, cold=2.)
        report = assess_pair(fast, trial(), [self.matching], self.plan)
        self.assertEqual(report["fixed_issues"],
                         ["accepted iteration budget", "paired held-out field error", "paired final loss"])
        self.assertIn("target_ratio", report)
        self.assertNotIn("fixed_ratios", report)

    def test_mismatched_initial_gradient_disqualifies_both_clocks(self):
        report = assess_pair(trial(), trial(), [{**self.matching, "gradient_relative_l2": 1e-4}], self.plan)
        self.assertIn("initial objective or gradient mismatch", report["target_issues"])
        self.assertNotIn("target_ratio", report)

    def test_quality_target_requires_loss_and_field(self):
        report = assess_pair(trial(final_loss=0.031), trial(), [self.matching], self.plan)
        self.assertIn("endpoint target", report["fixed_issues"])
        self.assertIn("no common target hit", report["target_issues"])

    def test_audit_catches_false_accepted_count_and_warm_clock(self):
        with self.assertRaisesRegex(ValueError, "endpoint differs"):
            audit_trial({**trial(), "accepted_iterations": 149}, self.plan)
        with self.assertRaisesRegex(ValueError, "Invalid timing"):
            audit_trial({**trial(), "warm_s": 0.25}, self.plan)


if __name__ == "__main__":
    unittest.main()
