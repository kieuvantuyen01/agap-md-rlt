from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from agap_sat.dual_gap import (
    DualGapMaxSATModel,
    DualGapSATModel,
    assignment_vector,
    build_walking_lp,
    estimate_walking_lp_columns,
    evaluate_dual_gap,
    solve_dual_gap_certificate,
    solve_flow_gap_sat_mip,
)
from agap_sat.generator import generate_k21_replica
from agap_sat.heuristics import _is_feasible, _terminal_remote_counts
from agap_sat.instance import load_instance
from agap_sat.model import MaxSATModel


ROOT = Path(__file__).resolve().parents[1]


def replica(flights: int = 6, seed: int = 1):
    source = generate_k21_replica(flights, 4, 1, seed)
    directory = tempfile.TemporaryDirectory()
    path = Path(directory.name) / "instance.json"
    path.write_text(json.dumps(source), encoding="utf-8")
    return directory, load_instance(path)


class IntegerDualCertificateTest(unittest.TestCase):
    def test_column_estimate_matches_materialized_lp(self) -> None:
        directory, instance = replica(seed=3)
        self.addCleanup(directory.cleanup)
        self.assertEqual(
            estimate_walking_lp_columns(instance),
            len(build_walking_lp(instance).variables),
        )

    def test_exact_gap_identity_for_every_feasible_small_assignment(self) -> None:
        directory, instance = replica(flights=5, seed=4)
        self.addCleanup(directory.cleanup)
        lp, certificate = solve_dual_gap_certificate(instance)
        evaluator = MaxSATModel(instance)
        from agap_sat.bounds import compute_karsu_terminal_remote_optima

        terminal_quota = compute_karsu_terminal_remote_optima(instance)
        checked = 0
        choices = [flight.eligible_gates for flight in instance.flights]
        for selected in itertools.product(*choices):
            assignment = {
                flight.id: gate
                for flight, gate in zip(instance.flights, selected)
            }
            if not _is_feasible(instance, assignment):
                continue
            if _terminal_remote_counts(instance, assignment) != terminal_quota:
                continue
            vector = assignment_vector(instance, lp, assignment)
            objective = evaluator.evaluate(assignment).total
            self.assertEqual(
                sum(cost * value for cost, value in zip(lp.costs, vector)),
                objective,
            )
            self.assertEqual(
                evaluate_dual_gap(lp, certificate, vector),
                objective - certificate.integer_bound,
            )
            checked += 1
        self.assertGreater(checked, 0)

    def test_polishing_preserves_validity_and_never_weakens_bound(self) -> None:
        directory, instance = replica(seed=2)
        self.addCleanup(directory.cleanup)
        _, rounded = solve_dual_gap_certificate(instance, mode="rounded")
        _, polished = solve_dual_gap_certificate(
            instance, mode="polished", polish_seconds=0.2
        )
        optimum = MaxSATModel(instance).solve().objective.total
        self.assertTrue(rounded.valid)
        self.assertTrue(polished.valid)
        self.assertLessEqual(rounded.integer_bound, optimum)
        self.assertLessEqual(polished.integer_bound, optimum)
        self.assertGreaterEqual(polished.integer_bound, rounded.integer_bound)


class DualGapSolverTest(unittest.TestCase):
    def test_sat_encodings_and_channeling_match_exact_optimum(self) -> None:
        directory, instance = replica(seed=1)
        self.addCleanup(directory.cleanup)
        optimum = MaxSATModel(instance).solve().objective.total
        for channeling, encoder in (
            ("levels", "pb-amo-adder"),
            ("transportation", "pb-amo-adder"),
            ("and", "pb-amo-adder"),
            ("transportation", "bdd"),
        ):
            with self.subTest(channeling=channeling, encoder=encoder):
                result = DualGapSATModel(
                    instance, channeling=channeling
                ).solve(encoder=encoder, search="linear", timeout=5)
                self.assertEqual(result.status, "OPTIMUM")
                self.assertEqual(result.objective.total, optimum)
                self.assertEqual(result.lower_bound, optimum)
                self.assertTrue(result.dual_certificate_valid)

    def test_gap_maxsat_matches_exact_optimum(self) -> None:
        directory, instance = replica(seed=1)
        self.addCleanup(directory.cleanup)
        optimum = MaxSATModel(instance).solve().objective.total
        result = DualGapMaxSATModel(instance).solve(timeout=5)
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, optimum)
        self.assertEqual(result.lower_bound, optimum)

    def test_generalized_profile_is_rejected(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        with self.assertRaisesRegex(ValueError, "K21"):
            DualGapSATModel(instance)

    def test_flow_gap_hybrid_matches_exact_optimum_with_gurobi(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        optimum = MaxSATModel(instance).solve().objective.total
        try:
            result = solve_flow_gap_sat_mip(
                instance,
                timeout=5,
                sat_ratio=0.25,
                solver="g3",
                encoder="pb-amo-adder",
            )
        except Exception as error:
            if "Gurobi" in str(error) or "gurobipy" in str(error):
                self.skipTest("gurobipy or its license is unavailable")
            raise
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, optimum)
        self.assertEqual(result.lower_bound, optimum)


if __name__ == "__main__":
    unittest.main()
