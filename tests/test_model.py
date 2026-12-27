from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from agap_sat import MaxSATModel, load_instance
from agap_sat.objective import normalize_objective
from agap_sat.bounds import compute_karsu_terminal_remote_optima


ROOT = Path(__file__).resolve().parents[1]


class MaxSATModelTest(unittest.TestCase):
    def test_sparse_normalized_objective_reconstructs_formula_12(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        model = MaxSATModel(instance)
        normalized = normalize_objective(instance)
        assignments = (
            {"A": "G1", "B": "G2", "C": "G1"},
            {"A": "APRON", "B": "G1", "C": "G2"},
        )
        for assignment in assignments:
            residual = sum(
                cost for flight, gate, cost in normalized.flight_residuals
                if assignment[flight] == gate
            )
            residual += sum(
                cost
                for transfer in normalized.transfers
                for gate_1, gate_2, cost in transfer.residuals
                if assignment[transfer.origin] == gate_1
                and assignment[transfer.destination] == gate_2
            )
            self.assertEqual(
                normalized.offset + residual,
                model.evaluate(assignment).total,
            )
        self.assertTrue(all(
            cost > 0 for _, _, cost in normalized.flight_residuals
        ))
        self.assertTrue(all(
            cost > 0
            for transfer in normalized.transfers
            for _, _, cost in transfer.residuals
        ))

    def test_toy_instance_and_formula_12_breakdown(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        solution = MaxSATModel(instance).solve()

        self.assertEqual(solution.status, "OPTIMUM")
        self.assertEqual(solution.assignments, {"A": "G1", "B": "G2", "C": "G1"})
        self.assertEqual(solution.objective.transfer, 12_000)
        self.assertEqual(solution.objective.departure, 25_000)
        self.assertEqual(solution.objective.arrival, 16_500)
        self.assertEqual(solution.objective.total, 53_500)

    def test_rc2_matches_complete_enumeration(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        # Remove R=0 here so the exhaustive comparison also covers the apron.
        instance = instance.__class__(
            **{**instance.__dict__, "remote_limit": None}
        )
        model = MaxSATModel(instance)
        solution = model.solve()

        candidates = [flight.eligible_gates for flight in instance.flights]
        unlimited = {gate.id for gate in instance.gates if gate.unlimited}
        best = None
        for chosen in itertools.product(*candidates):
            assignment = dict(zip(instance.flight_ids, chosen))
            feasible = True
            for i, first in enumerate(instance.flights):
                for second in instance.flights[i + 1 :]:
                    if (
                        model._overlap(first, second, instance.buffer)
                        and assignment[first.id] == assignment[second.id]
                        and assignment[first.id] not in unlimited
                    ):
                        feasible = False
            if feasible:
                value = model.evaluate(assignment).total
                best = value if best is None else min(best, value)

        self.assertEqual(solution.objective.total, best)

    def test_transfer_soft_clause_is_violated_only_when_both_assignments_hold(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        model = MaxSATModel(instance)
        model.build()
        clause = tuple(sorted([-model.x("A", "G1"), -model.x("B", "G2")]))
        self.assertEqual(
            model._soft_weights[clause], (40 * 300) // model._objective_gcd
        )

    def test_apron_lower_bound_counts_every_remote_gate(self) -> None:
        source = {
            "name": "two-remote-gates",
            "profile": "generalized",
            "buffer": 0,
            "gates": [
                {"id": "G"},
                {"id": "A1", "unlimited": True},
                {"id": "A2", "unlimited": True},
            ],
            "remote_gates": ["A1", "A2"],
            "remote_limit": 1,
            "flights": [
                {
                    "id": "F1", "arrival": 0, "departure": 10,
                    "eligible_gates": ["G", "A1", "A2"],
                    "departing_passengers": 1, "arriving_passengers": 0,
                },
                {
                    "id": "F2", "arrival": 0, "departure": 10,
                    "eligible_gates": ["G", "A1", "A2"],
                    "departing_passengers": 1, "arriving_passengers": 0,
                },
            ],
            "distances": {
                "terminal_to_gate": {"G": 0, "A1": 100, "A2": 1},
                "gate_to_terminal": {"G": 0, "A1": 100, "A2": 1},
                "gate_to_gate": {
                    "G": {"G": 0, "A1": 0, "A2": 0},
                    "A1": {"G": 0, "A1": 0, "A2": 0},
                    "A2": {"G": 0, "A1": 0, "A2": 0},
                },
            },
            "transfer_passengers": [],
            "forbidden_assignment_pairs": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "two-remote.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            instance = load_instance(path)
        baseline = MaxSATModel(instance, use_apron_lb=False).solve()
        strengthened = MaxSATModel(instance, use_apron_lb=True).solve()
        self.assertEqual(baseline.objective.total, 1)
        self.assertEqual(strengthened.objective.total, baseline.objective.total)
        self.assertIn("A2", strengthened.assignments.values())

    def test_export_uses_classic_wcnf_header(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        model = MaxSATModel(instance)
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "toy.wcnf"
            model.export_wcnf(output)
            lines = output.read_text(encoding="ascii").splitlines()
        self.assertTrue(lines[0].startswith("c AGAP"))
        self.assertTrue(lines[1].startswith("p wcnf "))
        self.assertNotIn("h ", "\n".join(lines))

    def test_karsu_profile_fixes_exact_remote_count(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        solution = MaxSATModel(instance).solve()

        self.assertEqual(instance.profile, "karsu2021")
        self.assertEqual(solution.status, "OPTIMUM")
        self.assertEqual(
            sum(gate == "APRON" for gate in solution.assignments.values()),
            instance.remote_limit,
        )
        remote = set(instance.remote_gates)
        counts = {}
        for flight in instance.flights:
            terminal = str(flight.terminal)
            counts.setdefault(terminal, 0)
            counts[terminal] += solution.assignments[flight.id] in remote
        self.assertEqual(counts, compute_karsu_terminal_remote_optima(instance))

    def test_karsu_profile_rejects_generalized_constraints(self) -> None:
        source = json.loads(
            (ROOT / "examples" / "toy_karsu2021.json").read_text(encoding="utf-8")
        )
        source["buffer"] = 10
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "buffer=0"):
                load_instance(path)

    def test_json_profile_is_explicit(self) -> None:
        source = json.loads(
            (ROOT / "examples" / "toy_formula12.json").read_text(encoding="utf-8")
        )
        del source["profile"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "profile is required"):
                load_instance(path)

    def test_karsu_profile_rejects_double_counted_transfer_pair(self) -> None:
        source = json.loads(
            (ROOT / "examples" / "toy_karsu2021.json").read_text(encoding="utf-8")
        )
        source["transfer_passengers"].append(
            {"from": "I-A", "to": "D-A", "passengers": 4}
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "invalid.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unordered flight pair"):
                load_instance(path)


if __name__ == "__main__":
    unittest.main()
