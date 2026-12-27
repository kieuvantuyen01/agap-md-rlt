from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from agap_sat.generator import generate_k21_replica
from agap_sat.instance import load_instance
from agap_sat.lagrangian import solve_okur25_lagrangian, solve_rfh_cutoff_mip
from agap_sat.mip import (
    GurobiMIPModel,
    Karsu23MIPModel,
    MIPUnavailable,
    Okur25MIPModel,
    maximal_gate_cliques,
)
from agap_sat.model import MaxSATModel


ROOT = Path(__file__).resolve().parents[1]


def _gurobi_available() -> bool:
    try:
        GurobiMIPModel(load_instance(ROOT / "examples" / "toy_karsu2021.json")).solve(
            timeout=0.1, threads=1, flow_fixed=True
        )
        return True
    except MIPUnavailable:
        return False


@unittest.skipUnless(_gurobi_available(), "Gurobi is unavailable")
class ExactMIPTest(unittest.TestCase):
    def _replica(self, seed: int = 3):
        source = generate_k21_replica(6, 4, 1, seed)
        directory = tempfile.TemporaryDirectory()
        path = Path(directory.name) / "instance.json"
        path.write_text(json.dumps(source), encoding="utf-8")
        return directory, load_instance(path)

    def test_pairwise_clique_and_three_formulations_have_same_optimum(self) -> None:
        directory, instance = self._replica()
        self.addCleanup(directory.cleanup)
        expected = MaxSATModel(instance).solve().objective.total
        cases = (
            ("transportation", "pairwise", 0.10),
            ("transportation", "clique", 0.10),
            ("passenger-flow", "clique", 0.10),
            ("selective-flow", "clique", 0.05),
            ("selective-flow", "clique", 0.50),
            ("okur25", "clique", 0.10),
        )
        for formulation, conflict, ratio in cases:
            with self.subTest(formulation=formulation, conflict=conflict):
                result = GurobiMIPModel(instance).solve(
                    timeout=10,
                    threads=1,
                    flow_fixed=True,
                    formulation=formulation,
                    conflict_form=conflict,
                    disaggregate_ratio=ratio,
                )
                self.assertEqual(result.status, "OPTIMUM")
                self.assertEqual(result.objective.total, expected)
                if formulation == "selective-flow":
                    self.assertGreater(result.disaggregated_origins, 0)

    def test_lagrangian_bound_and_fixings_are_safe(self) -> None:
        directory, instance = self._replica(seed=4)
        self.addCleanup(directory.cleanup)
        optimum = MaxSATModel(instance).solve().objective.total
        run = solve_okur25_lagrangian(instance, timeout=3, threads=1)
        self.assertLessEqual(run.solution.lower_bound, optimum)
        self.assertEqual(run.solution.upper_bound, run.solution.objective.total)
        fixed = GurobiMIPModel(instance).solve(
            timeout=10,
            threads=1,
            flow_fixed=True,
            formulation="passenger-flow",
            conflict_form="clique",
            fixed_zero=set(run.fixed_zero),
        )
        self.assertEqual(fixed.status, "OPTIMUM")
        self.assertEqual(fixed.objective.total, optimum)

    def test_strict_cutoff_infeasibility_certifies_incumbent(self) -> None:
        directory, instance = self._replica(seed=5)
        self.addCleanup(directory.cleanup)
        exact = MaxSATModel(instance).solve()
        result = GurobiMIPModel(instance).solve(
            timeout=10,
            threads=1,
            flow_fixed=True,
            warm_start=exact.assignments,
            formulation="passenger-flow",
            conflict_form="clique",
            strict_incumbent_cutoff=True,
        )
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, exact.objective.total)
        self.assertEqual(result.lower_bound, result.upper_bound)
        self.assertEqual(result.termination_reason, "STRICT_CUTOFF_PROOF")

    def test_rfh_cutoff_pipeline_matches_exact_optimum(self) -> None:
        directory, instance = self._replica(seed=6)
        self.addCleanup(directory.cleanup)
        optimum = MaxSATModel(instance).solve().objective.total
        result = solve_rfh_cutoff_mip(instance, timeout=5, threads=1, seed=1)
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, optimum)
        self.assertEqual(result.selected_route, "rfh-strict-cutoff-karsu23-mip")

    def test_named_model_classes_select_their_formulation(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        karsu = Karsu23MIPModel(instance).solve(
            timeout=3, threads=1, flow_fixed=True
        )
        okur = Okur25MIPModel(instance).solve(
            timeout=3, threads=1, flow_fixed=True
        )
        self.assertEqual(karsu.mip_formulation, "passenger-flow")
        self.assertEqual(okur.mip_formulation, "okur25")
        self.assertEqual(karsu.objective.total, okur.objective.total)

    def test_bundle_produces_a_valid_certificate(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        optimum = MaxSATModel(instance).solve().objective.total
        run = solve_okur25_lagrangian(
            instance, timeout=3, threads=1, update="bundle"
        )
        self.assertLessEqual(run.solution.lower_bound, optimum)
        self.assertIsNotNone(run.solution.bound_certificate_hash)
        self.assertTrue(run.solution.lagrangian_certificate_valid)
        self.assertGreater(run.solution.lagrangian_iterations, 0)


class CliqueConstructionTest(unittest.TestCase):
    def test_only_maximal_interval_cliques_are_kept(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        self.assertEqual(maximal_gate_cliques(instance, "D1"), (("D-A", "D-B"),))
        self.assertEqual(maximal_gate_cliques(instance, "I1"), (("I-A", "I-B"),))


if __name__ == "__main__":
    unittest.main()
