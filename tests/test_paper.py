from __future__ import annotations

import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from agap_sat.generator import generate_k21_replica
from agap_sat.instance import load_instance
from agap_sat.lagrangian import (
    solve_karsu23_rfh,
    solve_lr_exact_mip,
    solve_routed_rfh_mip,
)
from agap_sat.model import MaxSATModel
from agap_sat.paper import (
    PILOT_CONFIGS,
    _manifest,
    _paired_bootstrap_ratio,
    _pilot_entries,
    _summary,
    _validate_claim_records,
    proposed_grid,
)


class PaperProtocolTest(unittest.TestCase):
    def test_policy_grid_and_pilot_are_frozen(self) -> None:
        policies = proposed_grid()
        self.assertEqual(len(policies), 48)
        self.assertEqual(len({row.id for row in policies}), 48)
        self.assertEqual(len({row.digest for row in policies}), 48)
        self.assertEqual(len(PILOT_CONFIGS), 14)
        pilot = _pilot_entries(_manifest(Path(__file__).parent / "fixtures" / "pilot.json"))
        self.assertEqual(
            [(row["flights"], row["load_set"], row["generator_seed"]) for row in pilot],
            [(50, 2, 6), (100, 1, 6), (150, 2, 6)],
        )

    def test_paired_bootstrap_and_airport_summary_are_deterministic(self) -> None:
        rows = []
        for seed, candidate_time, baseline_time in ((1, 5.0, 10.0), (2, 6.0, 12.0)):
            common = {
                "instance_checksum": f"i{seed}", "seed": seed,
                "timeout": 60.0, "status": "OPTIMUM", "gap": 0.0,
                "airport": "ESB", "flights": 50, "load_set": 1,
            }
            rows.append({**common, "config_id": "candidate", "total_time": candidate_time})
            rows.append({**common, "config_id": "baseline", "total_time": baseline_time})
        pairs = [(rows[0], rows[1]), (rows[2], rows[3])]
        point, lower, upper = _paired_bootstrap_ratio(pairs, repetitions=100)
        self.assertEqual((point, lower, upper), (0.5, 0.5, 0.5))
        summary = _summary(rows)
        self.assertTrue(any(
            row["airport"] == "ESB" and row["flights"] == "ALL"
            for row in summary
        ))
        self.assertTrue(any(
            row["airport"] == "ALL" and row["flights"] == "ALL"
            for row in summary
        ))

    def test_generalized_profile_preserves_zero_duration_icn_flight(self) -> None:
        source = {
            "name": "zero-duration", "profile": "generalized", "buffer": 0,
            "gates": [{"id": "G1"}],
            "flights": [{
                "id": "F1", "arrival": 0, "departure": 0,
                "eligible_gates": ["G1"], "departing_passengers": 1,
                "arriving_passengers": 1,
            }],
            "distances": {
                "terminal_to_gate": {"G1": 1},
                "gate_to_terminal": {"G1": 1},
                "gate_to_gate": {"G1": {"G1": 0}},
            },
            "remote_gates": [], "remote_limit": None,
            "transfer_passengers": [], "forbidden_assignment_pairs": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instance.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            self.assertEqual(load_instance(path).flights[0].departure, 0)

    def test_claim_audit_rejects_end_to_end_timeout_overrun(self) -> None:
        rows = [{
            "config_id": "candidate", "instance_checksum": "instance",
            "seed": seed, "timeout": 60.0,
            "total_time": 60.01 if seed == 1 else 59.0,
            "status": "TIME_LIMIT", "LB_W": 1, "UB_W": 2,
            "git_commit": "abc", "git_dirty": False,
        } for seed in (1, 2, 3)]
        with self.assertRaisesRegex(ValueError, "end-to-end timeout"):
            _validate_claim_records(rows, {"candidate"})


@unittest.skipUnless(find_spec("gurobipy"), "requires the optional Gurobi dependency")
class PaperMethodTest(unittest.TestCase):
    def _instance(self):
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "replica.json"
        path.write_text(json.dumps(generate_k21_replica(6, 4, 1, 8)), encoding="utf-8")
        return directory, load_instance(path)

    def test_rfh_is_feasible_and_respects_remote_optimum(self) -> None:
        directory, instance = self._instance()
        self.addCleanup(directory.cleanup)
        result = solve_karsu23_rfh(instance, timeout=2, threads=1, seed=1)
        self.assertIn(result.status, {"FEASIBLE", "OPTIMUM"})
        self.assertEqual(
            sum(gate in instance.remote_gates for gate in result.assignments.values()),
            instance.remote_limit,
        )
        self.assertEqual(result.objective.total, MaxSATModel(instance).evaluate(result.assignments).total)

    def test_static_proposed_route_is_exact_on_small_instance(self) -> None:
        directory, instance = self._instance()
        self.addCleanup(directory.cleanup)
        expected = MaxSATModel(instance).solve().objective.total
        result = solve_lr_exact_mip(
            instance, timeout=5, threads=1, seed=1,
            heuristic_ratio=0.05, lr_ratio=0.10,
            direct_okur25_columns=100000,
        )
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, expected)
        self.assertEqual(result.selected_route, "static-okur25-mip")

    def test_static_fc_band_route_is_exact_on_small_instance(self) -> None:
        directory, instance = self._instance()
        self.addCleanup(directory.cleanup)
        expected = MaxSATModel(instance).solve().objective.total
        result = solve_lr_exact_mip(
            instance, timeout=5, threads=1, seed=1,
            heuristic_ratio=0.05, lr_ratio=0.10,
            hybrid_min_columns=100000,
        )
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, expected)
        self.assertEqual(result.selected_route, "static-karsu23-fc")

    def test_routed_rfh_uses_only_static_size_feature(self) -> None:
        directory, instance = self._instance()
        self.addCleanup(directory.cleanup)
        expected = MaxSATModel(instance).solve().objective.total
        result = solve_routed_rfh_mip(
            instance, timeout=5, threads=1, seed=1,
            hybrid_min_columns=100000, hybrid_max_columns=200000,
        )
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, expected)
        self.assertEqual(result.selected_route, "static-karsu23-fc")


if __name__ == "__main__":
    unittest.main()
