from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agap_sat import (
    MaxSATModel,
    compute_bound_report,
    compute_karsu_remote_optimum,
    load_instance,
)
from agap_sat.bounds import _maximum_interval_selection
from agap_sat.bounds import compute_karsu_terminal_remote_optima
from agap_sat.generator import generate_k21_replica
from agap_sat.instance import Flight


ROOT = Path(__file__).resolve().parents[1]


class BoundTest(unittest.TestCase):
    def test_interval_flow_prefers_three_short_turnarounds(self) -> None:
        flights = [
            Flight("long", 0, 5, ("G",), 0, 0),
            Flight("a", 0, 2, ("G",), 0, 0),
            Flight("b", 2, 3, ("G",), 0, 0),
            Flight("c", 3, 5, ("G",), 0, 0),
        ]
        self.assertEqual(_maximum_interval_selection(flights, gate_count=1), 3)

    def test_karsu_remote_optimum_is_computed_when_omitted(self) -> None:
        source = json.loads(
            (ROOT / "examples" / "toy_karsu2021.json").read_text(encoding="utf-8")
        )
        source.pop("remote_limit", None)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "auto-r-star.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            instance = load_instance(path)

        self.assertEqual(instance.remote_limit, 2)
        self.assertEqual(compute_karsu_remote_optimum(instance), 2)

    def test_wrong_declared_karsu_remote_optimum_is_rejected(self) -> None:
        source = json.loads(
            (ROOT / "examples" / "toy_karsu2021.json").read_text(encoding="utf-8")
        )
        source["remote_limit"] = 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "wrong-r-star.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "network-flow optimum"):
                load_instance(path)

    def test_walking_bounds_do_not_exceed_optimum(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        report = compute_bound_report(instance)
        optimum = MaxSATModel(instance).solve().objective.total

        self.assertEqual(report.walking_independent_lb, 31_500)
        self.assertEqual(report.walking_time_slice_lb, 41_500)
        self.assertLessEqual(report.walking_independent_lb, report.walking_lb)
        self.assertLessEqual(report.walking_lb, optimum)

        solution = MaxSATModel(instance).solve()
        self.assertEqual(solution.lower_bound, optimum)
        self.assertEqual(solution.upper_bound, optimum)
        self.assertIn("RC2 internal", solution.bound_source)

    def test_karsu_report_separates_local_and_exact_remote_bounds(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        report = compute_bound_report(instance)
        optimum = MaxSATModel(instance).solve().objective.total

        self.assertEqual(report.remote_matching_lb, 1)
        self.assertEqual(report.remote_exact_karsu, 2)
        terminal = compute_karsu_terminal_remote_optima(instance)
        self.assertEqual(sum(terminal.values()), report.remote_exact_karsu)
        self.assertIsNotNone(report.walking_terminal_quota_lb)
        self.assertLessEqual(report.walking_terminal_quota_lb, optimum)
        self.assertIsNotNone(report.walking_karsu_root_lb)
        self.assertLessEqual(report.walking_karsu_root_lb, optimum)
        self.assertGreaterEqual(
            report.walking_lb, report.walking_terminal_quota_lb
        )

    def test_karsu_root_transfer_capacity_bound_is_safe_on_replicas(self) -> None:
        for load_set in (1, 2):
            for seed in (1, 2, 3):
                source = generate_k21_replica(
                    flights=6, fixed_gates=4, load_set=load_set, seed=seed
                )
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "replica.json"
                    path.write_text(json.dumps(source), encoding="utf-8")
                    instance = load_instance(path)
                report = compute_bound_report(instance)
                optimum = MaxSATModel(instance).solve().objective.total
                self.assertLessEqual(report.walking_karsu_root_lb, optimum)


if __name__ == "__main__":
    unittest.main()
