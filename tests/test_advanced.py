from __future__ import annotations

import itertools
import json
import tempfile
import unittest
from pathlib import Path

from pysat.formula import IDPool
from pysat.solvers import Solver

from agap_sat import (
    GurobiMIPModel,
    IncrementalSATModel,
    MIPUnavailable,
    MaxSATModel,
    NonIncrementalSATModel,
    SATLNSModel,
    load_instance,
    walking_lp_relaxation_bound,
)
from agap_sat.mip import solve_flow_sat_mip
from agap_sat.evaluation import compare, make_split
from agap_sat.benchmark import _completed_runs, _configuration
from agap_sat.generator import generate_k21_replica
from agap_sat.heuristics import (
    _is_feasible,
    _terminal_remote_counts,
    karsu_upper_bound,
)
from agap_sat.bounds import compute_karsu_terminal_remote_optima
from agap_sat.incremental import (
    _ReusableBinaryAdderEncoder,
    _ReusableMDDEncoder,
    _ReusableTotalizerEncoder,
    _solve_limited,
)


ROOT = Path(__file__).resolve().parents[1]


class ReusableTotalizerTest(unittest.TestCase):
    def test_cadical_limited_solve_uses_supported_budget_interface(self) -> None:
        with Solver(name="cadical195", bootstrap_with=[[1]]) as solver:
            self.assertTrue(_solve_limited(solver, [], 0.1))

    def test_mdd_all_bounds_match_grouped_weighted_sum(self) -> None:
        pool = IDPool()
        x1, x2, y1, y2 = [pool.id(name) for name in ("x1", "x2", "y1", "y2")]
        groups = [[(x1, 2), (x2, 7)], [(y1, 3), (y2, 5)]]
        network = _ReusableMDDEncoder(pool, groups, cap=11, tag="mdd-test")
        base = [*network.clauses, [-x1, -x2], [-y1, -y2]]
        choices = [(None, 0), (x1, 2), (x2, 7)]
        other = [(None, 0), (y1, 3), (y2, 5)]
        with Solver(name="g3", bootstrap_with=base) as solver:
            for bound in range(12):
                threshold = network.assumptions_for(bound)
                for (left, left_cost), (right, right_cost) in itertools.product(
                    choices, other
                ):
                    assignment = [-x1, -x2, -y1, -y2]
                    for literal in (left, right):
                        if literal is not None:
                            assignment[literal - 1] = literal
                    self.assertEqual(
                        solver.solve(assumptions=[*threshold, *assignment]),
                        left_cost + right_cost <= bound,
                    )

    def test_binary_adder_all_bounds_match_weighted_sum(self) -> None:
        pool = IDPool()
        weights = [2, 3, 5, 7]
        literals = [pool.id(f"a{index}") for index in range(len(weights))]
        network = _ReusableBinaryAdderEncoder(
            pool,
            [[(literal, weight)] for literal, weight in zip(literals, weights)],
            tag="adder-test",
        )
        with Solver(name="g3", bootstrap_with=network.clauses) as solver:
            for bound in range(sum(weights) + 1):
                threshold = network.assumptions_for(bound)
                for values in itertools.product((False, True), repeat=len(weights)):
                    assumptions = [
                        literal if value else -literal
                        for literal, value in zip(literals, values)
                    ]
                    expected = sum(
                        weight for weight, value in zip(weights, values) if value
                    ) <= bound
                    self.assertEqual(
                        solver.solve(assumptions=[*threshold, *assumptions]),
                        expected,
                    )

    def test_all_bounds_match_weighted_sum(self) -> None:
        pool = IDPool()
        weights = [2, 3, 5]
        literals = [pool.id(f"x{index}") for index in range(len(weights))]
        network = _ReusableTotalizerEncoder(
            pool,
            [[(literal, weight)] for literal, weight in zip(literals, weights)],
            cap=sum(weights) - 1,
            tag="test",
        )
        with Solver(name="g3", bootstrap_with=network.clauses) as solver:
            for bound in range(sum(weights)):
                threshold = network.assumption_for(bound)
                self.assertIsNotNone(threshold)
                for values in itertools.product((False, True), repeat=len(weights)):
                    assumptions = [
                        literal if value else -literal
                        for literal, value in zip(literals, values)
                    ]
                    expected = sum(
                        weight for weight, value in zip(weights, values) if value
                    ) <= bound
                    self.assertEqual(
                        solver.solve(assumptions=[threshold, *assumptions]),
                        expected,
                    )

    def test_grouped_leaf_uses_amo_structure(self) -> None:
        pool = IDPool()
        x1, x2, y1, y2 = [pool.id(name) for name in ("x1", "x2", "y1", "y2")]
        network = _ReusableTotalizerEncoder(
            pool,
            [[(x1, 2), (x2, 7)], [(y1, 3), (y2, 5)]],
            cap=11,
            tag="grouped",
        )
        base = [*network.clauses, [-x1, -x2], [-y1, -y2]]
        choices = [(None, 0), (x1, 2), (x2, 7)]
        other = [(None, 0), (y1, 3), (y2, 5)]
        with Solver(name="g3", bootstrap_with=base) as solver:
            for bound in range(12):
                threshold = network.assumption_for(bound)
                for (left, left_cost), (right, right_cost) in itertools.product(choices, other):
                    assignment = [-x1, -x2, -y1, -y2]
                    for literal in (left, right):
                        if literal is not None:
                            assignment[literal - 1] = literal
                    expected = left_cost + right_cost <= bound
                    self.assertEqual(
                        solver.solve(assumptions=[threshold, *assignment]), expected
                    )


class AdvancedSolverTest(unittest.TestCase):
    def setUp(self) -> None:
        self.instance = load_instance(ROOT / "examples" / "toy_formula12.json")
        self.optimum = MaxSATModel(self.instance).solve().objective.total

    def test_all_sat_encoders_reach_same_optimum(self) -> None:
        for encoder in ("gte", "pb-amo-mdd", "pb-amo-adder"):
            result = IncrementalSATModel(self.instance).solve(encoder=encoder)
            self.assertEqual(result.objective.total, self.optimum)
        for encoder in ("bdd", "gte", "pb-amo-mdd", "pb-amo-adder"):
            result = NonIncrementalSATModel(self.instance).solve(encoder=encoder)
            self.assertEqual(result.objective.total, self.optimum)

    def test_sat_lns_can_prove_toy_optimum(self) -> None:
        result = SATLNSModel(self.instance, seed=7).solve(timeout=1.0)
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.objective.total, self.optimum)

    def test_lns_local_objective_equals_formula_12(self) -> None:
        lns = SATLNSModel(self.instance, seed=7)
        lns.build_sat_objective()
        assignment = {"A": "G1", "B": "G2", "C": "G1"}
        assumptions = [
            lns.x(flight, gate) for flight, gate in assignment.items()
        ]
        with Solver(name="g3", bootstrap_with=lns._base_clauses) as solver:
            self.assertTrue(solver.solve(assumptions=assumptions))
            positive = {literal for literal in solver.get_model() if literal > 0}
        for free in ({"B"}, {"A", "B"}, set(assignment)):
            offset, common, groups = lns._local_objective_groups(
                free, assignment
            )
            encoded = offset + common * sum(
                weight
                for group in groups
                for literal, weight in group
                if literal in positive
            )
            self.assertEqual(encoded, self.optimum)

    def test_lp_bound_is_valid_and_exact_on_toy(self) -> None:
        bound = walking_lp_relaxation_bound(self.instance)
        self.assertIsNotNone(bound)
        self.assertLessEqual(bound, self.optimum)
        self.assertEqual(bound, self.optimum)

    def test_stratified_maxsat_matches_rc2(self) -> None:
        result = MaxSATModel(self.instance).solve(engine="stratified")
        self.assertEqual(result.objective.total, self.optimum)

    def test_maxsat_timeout_keeps_k21_incumbent_and_bounds(self) -> None:
        source = generate_k21_replica(12, 4, 1, 9)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "maxsat-timeout.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            instance = load_instance(path)
        result = MaxSATModel(instance).solve(
            solver="g4", engine="stratified", timeout=0.001
        )
        self.assertEqual(result.status, "TIME_LIMIT")
        self.assertIsNotNone(result.objective)
        self.assertIsNotNone(result.lower_bound)
        self.assertEqual(result.upper_bound, result.objective.total)

    def test_safe_symmetry_preserves_optimum(self) -> None:
        source = {
            "name": "symmetric", "profile": "generalized", "buffer": 0,
            "gates": [{"id": "G1"}, {"id": "G2"},
                      {"id": "A", "unlimited": True}],
            "remote_gates": ["A"], "remote_limit": 0,
            "flights": [
                {"id": "F1", "arrival": 0, "departure": 1,
                 "eligible_gates": ["G1", "G2", "A"],
                 "departing_passengers": 1, "arriving_passengers": 0},
                {"id": "F2", "arrival": 2, "departure": 3,
                 "eligible_gates": ["G1", "G2", "A"],
                 "departing_passengers": 1, "arriving_passengers": 0},
            ],
            "distances": {
                "terminal_to_gate": {"G1": 1, "G2": 1, "A": 100},
                "gate_to_terminal": {"G1": 1, "G2": 1, "A": 100},
                "gate_to_gate": {
                    "G1": {"G1": 0, "G2": 2, "A": 100},
                    "G2": {"G1": 2, "G2": 0, "A": 100},
                    "A": {"G1": 100, "G2": 100, "A": 0},
                },
            },
            "transfer_passengers": [], "forbidden_assignment_pairs": [],
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "symmetric.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            instance = load_instance(path)
        plain = MaxSATModel(instance).solve()
        symmetric = MaxSATModel(instance, use_symmetry=True).solve()
        self.assertEqual(plain.objective.total, symmetric.objective.total)
        self.assertTrue(
            MaxSATModel(instance, use_symmetry=True)._equivalent_fixed_gate_classes()
        )

    def test_missing_gurobi_has_actionable_error(self) -> None:
        try:
            import gurobipy  # noqa: F401
        except ImportError:
            with self.assertRaisesRegex(MIPUnavailable, "gurobipy"):
                GurobiMIPModel(self.instance).solve(timeout=0.1)

    def test_mip_and_hybrid_match_maxsat_when_gurobi_is_available(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        expected = MaxSATModel(instance).solve().objective.total
        try:
            flow_mip = GurobiMIPModel(instance).solve(
                timeout=5, threads=1, seed=1, flow_fixed=True
            )
        except MIPUnavailable:
            self.skipTest("gurobipy is not installed")
        direct = GurobiMIPModel(instance).solve(
            timeout=5, threads=1, seed=1, flow_fixed=False
        )
        hybrid = solve_flow_sat_mip(
            instance, timeout=5, sat_ratio=0.25, seed=1, threads=1
        )
        self.assertEqual(flow_mip.status, "OPTIMUM")
        self.assertEqual(direct.status, "OPTIMUM")
        self.assertEqual(hybrid.status, "OPTIMUM")
        self.assertEqual(flow_mip.objective.total, expected)
        self.assertEqual(direct.objective.total, expected)
        self.assertEqual(hybrid.objective.total, expected)

    def test_gurobi_uses_zero_gap_for_exact_status(self) -> None:
        source = generate_k21_replica(6, 4, 1, 1)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gap-regression.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            instance = load_instance(path)
        try:
            result = GurobiMIPModel(instance).solve(
                timeout=5, threads=1, seed=1, flow_fixed=True
            )
        except MIPUnavailable:
            self.skipTest("gurobipy is not installed")
        self.assertEqual(result.status, "OPTIMUM")
        self.assertEqual(result.lower_bound, result.upper_bound)
        self.assertEqual(
            result.objective.total,
            SATLNSModel(instance, seed=1).solve(timeout=2).objective.total,
        )

    def test_transportation_variables_are_continuous_but_exact(self) -> None:
        instance = load_instance(ROOT / "examples" / "toy_karsu2021.json")
        mip = GurobiMIPModel(instance)
        try:
            gp, GRB, model, x, _ = mip._build(1, 1)
        except MIPUnavailable:
            self.skipTest("gurobipy is not installed")
        mip._walking_objective(gp, GRB, model, x)
        model.update()
        z_variables = [
            variable for variable in model.getVars()
            if variable.VarName.startswith("z[")
        ]
        self.assertTrue(z_variables)
        self.assertTrue(
            all(variable.VType == GRB.CONTINUOUS for variable in z_variables)
        )
        model.dispose()


class EvaluationTest(unittest.TestCase):
    def test_benchmark_resume_rejects_mixed_configuration(self) -> None:
        configuration = _configuration(
            "pb-amo-adder", "adaptive", 0.25, "rc2", True, False, False
        )
        row = {
            "instance_checksum": "abc", "method": "incremental",
            "timeout": 60.0, "seed": 1, "status": "OPTIMUM",
            **configuration,
        }
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "runs.jsonl"
            output.write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual(
                _completed_runs(output, configuration),
                {("abc", "incremental", 60.0, 1)},
            )
            changed = {**configuration, "encoder": "gte"}
            with self.assertRaisesRegex(ValueError, "separate output file"):
                _completed_runs(output, changed)

    def test_replica_generator_is_valid_and_reproducible(self) -> None:
        first = generate_k21_replica(15, 8, 1, 11)
        second = generate_k21_replica(15, 8, 1, 11)
        self.assertEqual(first, second)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replica.json"
            path.write_text(json.dumps(first), encoding="utf-8")
            instance = load_instance(path)
        self.assertEqual(instance.profile, "karsu2021")
        self.assertIsNotNone(instance.remote_limit)

    def test_karsu_upper_bound_is_feasible_and_respects_terminal_quotas(self) -> None:
        source = generate_k21_replica(30, 18, 2, 7)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replica.json"
            path.write_text(json.dumps(source), encoding="utf-8")
            instance = load_instance(path)
        result = karsu_upper_bound(instance)
        self.assertIsNotNone(result)
        assert result is not None
        self.assertTrue(_is_feasible(instance, result.assignments))
        self.assertEqual(
            _terminal_remote_counts(instance, result.assignments),
            compute_karsu_terminal_remote_optima(instance),
        )
        self.assertEqual(
            result.objective.total,
            MaxSATModel(instance).evaluate(result.assignments).total,
        )

    def test_split_and_win_gate(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            manifest = make_split(
                [ROOT / "examples" / "toy_formula12.json",
                 ROOT / "examples" / "toy_karsu2021.json"],
                0.5,
                3,
            )
            self.assertEqual(len(manifest["tuning"]) + len(manifest["test"]), 2)
            baseline = root / "baseline.jsonl"
            candidate = root / "candidate.jsonl"
            base_rows = []
            cand_rows = []
            for index in range(30):
                common = {
                    "instance_checksum": str(index), "seed": 1,
                    "timeout": 60.0, "status": "OPTIMUM", "gap": 0.0,
                }
                base_rows.append({**common, "total_time": 10.0})
                cand_rows.append({**common, "total_time": 5.0})
            baseline.write_text("".join(json.dumps(x) + "\n" for x in base_rows))
            candidate.write_text("".join(json.dumps(x) + "\n" for x in cand_rows))
            report = compare(candidate, baseline)
            self.assertTrue(report["win_gate"])
            self.assertTrue(report["criteria"]["optimal_count"])
            self.assertTrue(report["criteria"]["gap"])
            self.assertFalse(report["coverage_win"])
            self.assertEqual(
                report["budgets"][0]["candidate_instances_optimal"], 30
            )

    def test_fewer_proved_optima_loses_even_when_faster(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline.jsonl"
            candidate = root / "candidate.jsonl"
            base_rows = []
            cand_rows = []
            for index in range(30):
                common = {
                    "instance_checksum": str(index), "seed": 1,
                    "timeout": 60.0, "gap": 0.0,
                }
                base_rows.append({
                    **common, "status": "OPTIMUM", "total_time": 10.0,
                })
                if index == 0:
                    cand_rows.append({
                        **common, "status": "TIME_LIMIT", "gap": 0.01,
                        "total_time": 1.0,
                    })
                else:
                    cand_rows.append({
                        **common, "status": "OPTIMUM", "total_time": 1.0,
                    })
            baseline.write_text(
                "".join(json.dumps(x) + "\n" for x in base_rows),
                encoding="utf-8",
            )
            candidate.write_text(
                "".join(json.dumps(x) + "\n" for x in cand_rows),
                encoding="utf-8",
            )
            report = compare(candidate, baseline)
            self.assertFalse(report["criteria"]["optimal_count"])
            self.assertFalse(report["win_gate"])

    def test_coverage_win_requires_a_strict_instance_gain(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline.jsonl"
            candidate = root / "candidate.jsonl"
            base_rows = []
            cand_rows = []
            for index in range(10):
                for seed in (1, 2, 3):
                    common = {
                        "instance_checksum": str(index), "seed": seed,
                        "timeout": 60.0,
                    }
                    baseline_status = "TIME_LIMIT" if index < 6 else "OPTIMUM"
                    base_rows.append({
                        **common, "status": baseline_status,
                        "gap": 0.01 if baseline_status == "TIME_LIMIT" else 0.0,
                        "total_time": 60.0 if baseline_status == "TIME_LIMIT" else 5.0,
                    })
                    cand_rows.append({
                        **common, "status": "OPTIMUM", "gap": 0.0,
                        "total_time": 4.0,
                    })
            baseline.write_text(
                "".join(json.dumps(x) + "\n" for x in base_rows),
                encoding="utf-8",
            )
            candidate.write_text(
                "".join(json.dumps(x) + "\n" for x in cand_rows),
                encoding="utf-8",
            )
            report = compare(candidate, baseline)
            self.assertTrue(report["coverage_win"])
            self.assertEqual(
                report["budgets"][0]["candidate_instances_optimal"], 10
            )
            self.assertEqual(
                report["budgets"][0]["baseline_instances_optimal"], 4
            )
            self.assertLess(report["budgets"][0]["mcnemar_p_value"], 0.05)

    def test_compare_rejects_missing_paired_runs(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            baseline = root / "baseline.jsonl"
            candidate = root / "candidate.jsonl"
            rows = [
                {
                    "instance_checksum": str(index), "seed": 1,
                    "timeout": 60.0, "status": "OPTIMUM",
                    "gap": 0.0, "total_time": 1.0,
                }
                for index in range(2)
            ]
            baseline.write_text(
                "".join(json.dumps(row) + "\n" for row in rows),
                encoding="utf-8",
            )
            candidate.write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly the same paired runs"):
                compare(candidate, baseline)

    def test_compare_rejects_timeout_without_gap(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            row = {
                "instance_checksum": "same", "seed": 1, "timeout": 60.0,
                "status": "TIME_LIMIT", "gap": None, "total_time": 60.0,
            }
            baseline = root / "baseline.jsonl"
            candidate = root / "candidate.jsonl"
            baseline.write_text(json.dumps(row) + "\n", encoding="utf-8")
            candidate.write_text(json.dumps(row) + "\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "incumbent, LB, UB, and gap"):
                compare(candidate, baseline)


if __name__ == "__main__":
    unittest.main()
