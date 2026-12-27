from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from math import ceil, isfinite
import os
from pathlib import Path
from time import perf_counter
from typing import Any

from .bounds import compute_bound_report
from .instance import AGAPInstance
from .model import MaxSATModel, ObjectiveBreakdown
from .objective import normalize_objective


class MIPUnavailable(RuntimeError):
    pass


@dataclass(frozen=True)
class MIPSolution:
    status: str
    objective: ObjectiveBreakdown | None
    assignments: dict[str, str]
    lower_bound: int | None
    upper_bound: int | None
    variables: int
    constraints: int
    time_to_best: float | None
    time_to_proof: float | None
    gurobi_time: float
    remote_optimum: int | None
    mip_gap: float | None
    remote_lower_bound: int | None
    remote_upper_bound: int | None
    sat_time: float = 0.0
    heuristic_method: str | None = None
    heuristic_time: float = 0.0
    preprocess_time: float = 0.0
    bound_components: dict | None = None
    mip_formulation: str = "transportation"
    conflict_form: str = "pairwise"
    clique_count: int = 0
    model_build_time: float = 0.0
    root_relaxation_time: float | None = None
    lagrangian_bound: int | None = None
    lagrangian_iterations: int = 0
    lagrangian_time: float = 0.0
    lagrangian_update: str | None = None
    lagrangian_certificate_valid: bool | None = None
    bound_certificate_hash: str | None = None
    fixing_count: int = 0
    selected_route: str | None = None
    primal_integral: float | None = None
    dual_integral: float | None = None
    termination_reason: str | None = None
    disaggregated_origins: int = 0
    raw_obj_bound: float | None = None
    fixing_breakdown: dict[str, int] | None = None
    bound_trace: list[tuple[float, float, float]] | None = None
    terminal_residual_quotas: dict[str, dict[str, int]] | None = None
    model_fingerprint: str | None = None
    first_lp_bound_time: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def compute_model_fingerprint(model: Any) -> str:
    """Return a deterministic SHA-256 fingerprint sensitive to variable and constraint ordering."""
    model.update()
    digest = hashlib.sha256()
    digest.update(
        f"{model.NumVars}:{model.NumConstrs}:{model.NumNZs}:{model.Fingerprint}\n".encode("utf-8")
    )
    constrs = model.getConstrs()
    digest.update("|".join(c.ConstrName for c in constrs).encode("utf-8"))
    return digest.hexdigest()[:16]


def _gurobi() -> tuple[Any, Any]:
    workspace_license = Path(__file__).resolve().parents[3] / "gurobi.lic"
    if "GRB_LICENSE_FILE" not in os.environ and workspace_license.is_file():
        os.environ["GRB_LICENSE_FILE"] = str(workspace_license)
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as error:
        raise MIPUnavailable(
            "Gurobi methods require the optional 'gurobipy' package and a valid "
            "license. Install with: pip install 'agap-sat[mip]'"
        ) from error
    return gp, GRB


def maximal_gate_cliques(
    instance: AGAPInstance, gate: str
) -> tuple[tuple[str, ...], ...]:
    """Return maximal interval cliques among flights eligible for ``gate``.

    For interval graphs every maximal clique is present immediately after an
    interval starts.  Filtering strict subsets removes the redundant
    time-slice constraints used by the former pairwise formulation.
    """

    candidates: set[frozenset[str]] = set()
    eligible = [flight for flight in instance.flights if gate in flight.eligible_gates]
    for time in sorted({flight.arrival for flight in eligible}):
        active = frozenset(
            flight.id
            for flight in eligible
            if flight.arrival <= time < flight.departure + instance.buffer
        )
        if len(active) > 1:
            candidates.add(active)
    maximal = [
        clique for clique in candidates
        if not any(clique < other for other in candidates)
    ]
    return tuple(sorted((tuple(sorted(item)) for item in maximal), key=lambda x: (len(x), x)))


class GurobiMIPModel:
    """Exact lexicographic MIP and flow-fixed K21 MIP baseline."""

    def __init__(self, instance: AGAPInstance):
        self.instance = instance
        self.evaluator = MaxSATModel(instance)

    def _build(
        self,
        threads: int,
        seed: int,
        fixed_zero: set[tuple[str, str]] | None = None,
        mip_focus: int = 0,
        conflict_form: str = "pairwise",
        branch_priorities: dict[tuple[str, str], int] | None = None,
        eligible_override: dict[str, tuple[str, ...]] | None = None,
    ):
        if conflict_form not in {"pairwise", "clique"}:
            raise ValueError("conflict_form must be 'pairwise' or 'clique'")
        gp, GRB = _gurobi()
        environment = gp.Env(empty=True)
        environment.setParam("OutputFlag", 0)
        environment.start()
        model = gp.Model(f"agap::{self.instance.name}", env=environment)
        model.Params.OutputFlag = 0
        model.Params.Threads = threads
        model.Params.Seed = seed
        model.Params.MIPFocus = mip_focus
        # Research comparisons require a proof of the exact integer optimum;
        # Gurobi's default relative gap may otherwise stop a few cost units early.
        model.Params.MIPGap = 0.0
        model.Params.MIPGapAbs = 0.0
        domains = {
            flight.id: (
                eligible_override.get(flight.id, flight.eligible_gates)
                if eligible_override else flight.eligible_gates
            )
            for flight in self.instance.flights
        }
        x = {
            (flight.id, gate): model.addVar(
                vtype=GRB.BINARY,
                ub=(0.0 if fixed_zero and (flight.id, gate) in fixed_zero else 1.0),
                name=f"x[{flight.id},{gate}]",
            )
            for flight in self.instance.flights
            for gate in domains[flight.id]
        }
        if branch_priorities:
            for key, priority in branch_priorities.items():
                if key in x:
                    x[key].BranchPriority = max(0, int(priority))
        model.update()
        for flight in self.instance.flights:
            model.addConstr(
                gp.quicksum(x[flight.id, gate] for gate in domains[flight.id]) == 1,
                name=f"assign[{flight.id}]",
            )
        unlimited = {gate.id for gate in self.instance.gates if gate.unlimited}
        clique_count = 0
        if conflict_form == "clique":
            for gate in sorted(set(self.instance.gate_ids) - unlimited):
                for index, clique in enumerate(maximal_gate_cliques(self.instance, gate)):
                    clique = tuple(flight for flight in clique if (flight, gate) in x)
                    if len(clique) <= 1:
                        continue
                    model.addConstr(
                        gp.quicksum(x[flight, gate] for flight in clique) <= 1,
                        name=f"clique[{gate},{index}]",
                    )
                    clique_count += 1
        else:
            for index, first in enumerate(self.instance.flights):
                for second in self.instance.flights[index + 1:]:
                    if not self.evaluator._overlap(first, second, self.instance.buffer):
                        continue
                    for gate in sorted(set(domains[first.id]) & set(domains[second.id]) - unlimited):
                        model.addConstr(
                            x[first.id, gate] + x[second.id, gate] <= 1,
                            name=f"conflict[{first.id},{second.id},{gate}]",
                        )
        for index, pair in enumerate(self.instance.forbidden_pairs):
            if (pair.flight_1, pair.gate_1) in x and (pair.flight_2, pair.gate_2) in x:
                model.addConstr(
                    x[pair.flight_1, pair.gate_1] + x[pair.flight_2, pair.gate_2] <= 1,
                    name=f"forbidden[{index}]",
                )
        remote = gp.quicksum(
            x[flight.id, gate]
            for flight in self.instance.flights
            for gate in domains[flight.id]
            if gate in self.instance.remote_gates
        )
        self._last_clique_count = clique_count
        return gp, GRB, model, x, remote

    def _walking_objective(self, gp, GRB, model, x):
        """Return a normalized transportation objective and its offset/GCD.

        A transfer uses one variable for every locally feasible gate pair.
        Marginal equalities channel those variables to the two assignment
        vectors.  This is exact and gives a much tighter LP relaxation than
        three independent McCormick rows for every positive-cost pair.
        Zero-residual pairs remain in the transportation polytope but do not
        occur in the objective.
        """

        normalized = normalize_objective(self.instance)
        flights = {flight.id: flight for flight in self.instance.flights}
        expression = gp.LinExpr()
        for flight, gate, residual in normalized.flight_residuals:
            expression += (
                residual // normalized.coefficient_gcd
            ) * x[flight, gate]
        for transfer in normalized.transfers:
            records = []
            for gate_1, gate_2, residual in transfer.all_residuals:
                variable = model.addVar(
                    # With one-hot x vectors and both transportation
                    # marginals fixed to x, the selected row/column
                    # intersection is forced to one.  Continuous z in [0, 1]
                    # is therefore exact and avoids branching on every gate
                    # pair.
                    vtype=GRB.CONTINUOUS,
                    lb=0.0,
                    ub=1.0,
                    name=f"z[{transfer.index},{gate_1},{gate_2}]",
                )
                records.append((gate_1, gate_2, residual, variable))
                if residual > 0:
                    expression += (
                        residual // normalized.coefficient_gcd
                    ) * variable
            for gate in flights[transfer.origin].eligible_gates:
                model.addConstr(
                    gp.quicksum(
                        variable for left, _, _, variable in records
                        if left == gate
                    ) == x[transfer.origin, gate],
                    name=f"transfer_origin[{transfer.index},{gate}]",
                )
            for gate in flights[transfer.destination].eligible_gates:
                model.addConstr(
                    gp.quicksum(
                        variable for _, right, _, variable in records
                        if right == gate
                    ) == x[transfer.destination, gate],
                    name=f"transfer_destination[{transfer.index},{gate}]",
                )
        return expression, normalized.offset, normalized.coefficient_gcd

    def _passenger_flow_objective(self, gp, GRB, model, x):
        """Karsu--Solyalı (2023) three-index passenger-flow formulation.

        Commodity ``i`` aggregates all passengers leaving flight ``i``.
        Its supply is placed at the gate selected for ``i`` and its demand at
        the gates selected for the destination flights.  Since transport cost
        depends only on the two gates, this aggregation is exact and uses
        O(n m^2) continuous variables rather than O(|P| m^2).
        """

        expression = gp.LinExpr()
        by_id = {flight.id: flight for flight in self.instance.flights}
        for flight in self.instance.flights:
            for gate in flight.eligible_gates:
                if (flight.id, gate) not in x:
                    continue
                cost = (
                    flight.departing_passengers * self.instance.terminal_to_gate[gate]
                    + flight.arriving_passengers * self.instance.gate_to_terminal[gate]
                )
                if cost:
                    expression += cost * x[flight.id, gate]

        outgoing: dict[str, list[tuple[str, int]]] = {}
        for transfer in self.instance.transfers:
            outgoing.setdefault(transfer.origin, []).append(
                (transfer.destination, transfer.passengers)
            )
        for origin, destinations in outgoing.items():
            source = by_id[origin]
            total = sum(passengers for _, passengers in destinations)
            destination_gates = sorted({
                gate
                for destination, _ in destinations
                for gate in by_id[destination].eligible_gates
                if (destination, gate) in x
            })
            flow = {}
            source_gates = [gate for gate in source.eligible_gates if (origin, gate) in x]
            for left in source_gates:
                for right in destination_gates:
                    variable = model.addVar(
                        vtype=GRB.CONTINUOUS,
                        lb=0.0,
                        ub=float(total),
                        name=f"w[{origin},{left},{right}]",
                    )
                    flow[left, right] = variable
                    distance = self.instance.gate_to_gate[left][right]
                    if distance:
                        expression += distance * variable
            for left in source_gates:
                model.addConstr(
                    gp.quicksum(flow[left, right] for right in destination_gates)
                    == total * x[origin, left],
                    name=f"flow_supply[{origin},{left}]",
                )
            for right in destination_gates:
                demand = gp.quicksum(
                    passengers * x[destination, right]
                    for destination, passengers in destinations
                    if (destination, right) in x
                )
                model.addConstr(
                    gp.quicksum(flow[left, right] for left in source_gates)
                    == demand,
                    name=f"flow_demand[{origin},{right}]",
                )
        return expression, 0, 1

    def _selective_flow_objective(
        self, gp, GRB, model, x, disaggregate_ratio: float
    ):
        """Passenger flow strengthened by selected per-transfer commodities.

        The compact formulation aggregates destinations for each origin.  For
        the origins with the largest static distance-weighted transfer range,
        this formulation restores one transportation polytope per transfer.
        Integer solutions and their objective are unchanged; the additional
        rows only strengthen fractional assignments in the root relaxation.
        """

        if not 0 < disaggregate_ratio <= 1:
            raise ValueError("disaggregate_ratio must be in (0, 1]")
        expression = gp.LinExpr()
        by_id = {flight.id: flight for flight in self.instance.flights}
        for flight in self.instance.flights:
            for gate in flight.eligible_gates:
                if (flight.id, gate) not in x:
                    continue
                cost = (
                    flight.departing_passengers * self.instance.terminal_to_gate[gate]
                    + flight.arriving_passengers * self.instance.gate_to_terminal[gate]
                )
                if cost:
                    expression += cost * x[flight.id, gate]

        outgoing: dict[str, list] = {}
        for transfer in self.instance.transfers:
            outgoing.setdefault(transfer.origin, []).append(transfer)
        scored = []
        for origin, transfers in outgoing.items():
            score = 0
            for transfer in transfers:
                distances = [
                    self.instance.gate_to_gate[left][right]
                    for left in by_id[origin].eligible_gates
                    if (origin, left) in x
                    for right in by_id[transfer.destination].eligible_gates
                    if (transfer.destination, right) in x
                ]
                if distances:
                    score += transfer.passengers * (max(distances) - min(distances))
            scored.append((score, origin))
        selected_count = min(
            len(scored), max(1, ceil(disaggregate_ratio * len(scored)))
        ) if scored else 0
        selected = {
            origin for _, origin in sorted(scored, key=lambda item: (-item[0], item[1]))[
                :selected_count
            ]
        }
        self._last_disaggregated_origins = len(selected)

        for origin, transfers in outgoing.items():
            source_gates = [
                gate for gate in by_id[origin].eligible_gates if (origin, gate) in x
            ]
            if origin in selected:
                for index, transfer in enumerate(transfers):
                    destination = transfer.destination
                    destination_gates = [
                        gate for gate in by_id[destination].eligible_gates
                        if (destination, gate) in x
                    ]
                    flow = {}
                    for left in source_gates:
                        for right in destination_gates:
                            variable = model.addVar(
                                vtype=GRB.CONTINUOUS, lb=0.0, ub=1.0,
                                name=f"sd[{origin},{index},{left},{right}]",
                            )
                            flow[left, right] = variable
                            cost = (
                                transfer.passengers
                                * self.instance.gate_to_gate[left][right]
                            )
                            if cost:
                                expression += cost * variable
                    for left in source_gates:
                        model.addConstr(
                            gp.quicksum(flow[left, right] for right in destination_gates)
                            == x[origin, left],
                            name=f"sd_supply[{origin},{index},{left}]",
                        )
                    for right in destination_gates:
                        model.addConstr(
                            gp.quicksum(flow[left, right] for left in source_gates)
                            == x[destination, right],
                            name=f"sd_demand[{origin},{index},{right}]",
                        )
                continue

            destinations = [
                (transfer.destination, transfer.passengers) for transfer in transfers
            ]
            total = sum(passengers for _, passengers in destinations)
            destination_gates = sorted({
                gate
                for destination, _ in destinations
                for gate in by_id[destination].eligible_gates
                if (destination, gate) in x
            })
            flow = {}
            for left in source_gates:
                for right in destination_gates:
                    variable = model.addVar(
                        vtype=GRB.CONTINUOUS, lb=0.0, ub=float(total),
                        name=f"sw[{origin},{left},{right}]",
                    )
                    flow[left, right] = variable
                    distance = self.instance.gate_to_gate[left][right]
                    if distance:
                        expression += distance * variable
            for left in source_gates:
                model.addConstr(
                    gp.quicksum(flow[left, right] for right in destination_gates)
                    == total * x[origin, left],
                    name=f"sw_supply[{origin},{left}]",
                )
            for right in destination_gates:
                demand = gp.quicksum(
                    passengers * x[destination, right]
                    for destination, passengers in destinations
                    if (destination, right) in x
                )
                model.addConstr(
                    gp.quicksum(flow[left, right] for left in source_gates) == demand,
                    name=f"sw_demand[{origin},{right}]",
                )
        return expression, 0, 1

    def _okur25_objective(self, gp, GRB, model, x):
        """Four-index formulation (3.1)--(3.9) of Okur et al. (2025).

        This baseline deliberately keeps every gate pair from the paper.
        ``transportation`` is the strengthened implementation that additionally
        removes locally impossible pairs and normalizes the coefficients.
        """

        expression = gp.LinExpr()
        by_id = {flight.id: flight for flight in self.instance.flights}
        for flight in self.instance.flights:
            for gate in flight.eligible_gates:
                if (flight.id, gate) not in x:
                    continue
                cost = (
                    flight.departing_passengers * self.instance.terminal_to_gate[gate]
                    + flight.arriving_passengers * self.instance.gate_to_terminal[gate]
                )
                if cost:
                    expression += cost * x[flight.id, gate]
        for index, transfer in enumerate(self.instance.transfers):
            origin_gates = [
                gate for gate in by_id[transfer.origin].eligible_gates
                if (transfer.origin, gate) in x
            ]
            destination_gates = [
                gate for gate in by_id[transfer.destination].eligible_gates
                if (transfer.destination, gate) in x
            ]
            variables = {}
            for left in origin_gates:
                for right in destination_gates:
                    variable = model.addVar(
                        vtype=GRB.CONTINUOUS,
                        lb=0.0,
                        ub=1.0,
                        name=f"w4[{index},{left},{right}]",
                    )
                    variables[left, right] = variable
                    cost = transfer.passengers * self.instance.gate_to_gate[left][right]
                    if cost:
                        expression += cost * variable
            for left in origin_gates:
                model.addConstr(
                    gp.quicksum(variables[left, right] for right in destination_gates)
                    == x[transfer.origin, left],
                    name=f"okur25_origin[{index},{left}]",
                )
            for right in destination_gates:
                model.addConstr(
                    gp.quicksum(variables[left, right] for left in origin_gates)
                    == x[transfer.destination, right],
                    name=f"okur25_destination[{index},{right}]",
                )
        return expression, 0, 1

    def solve(
        self,
        timeout: float = 60.0,
        threads: int = 1,
        seed: int = 1,
        flow_fixed: bool = False,
        warm_start: dict[str, str] | None = None,
        fixed_zero: set[tuple[str, str]] | None = None,
        mip_focus: int = 0,
        walking_lower_bound: int | None = None,
        formulation: str = "transportation",
        conflict_form: str = "pairwise",
        branch_priorities: dict[tuple[str, str], int] | None = None,
        eligible_override: dict[str, tuple[str, ...]] | None = None,
        disaggregate_ratio: float = 0.10,
        strict_incumbent_cutoff: bool = False,
        hard_deadline_override: float | None = None,
    ) -> MIPSolution:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if mip_focus not in {0, 1, 2, 3}:
            raise ValueError("mip_focus must be 0, 1, 2, or 3")
        if formulation not in {
            "transportation", "okur25", "passenger-flow", "selective-flow"
        }:
            raise ValueError(
                "formulation must be transportation, okur25, passenger-flow, "
                "or selective-flow"
            )
        started = perf_counter()
        hard_deadline = (
            hard_deadline_override
            if hard_deadline_override is not None
            else started + max(0.05, timeout - min(1.5, 0.05 * timeout))
        )
        bound_time = 0.0
        if walking_lower_bound is None:
            from .bounds import compute_bound_report

            bound_started = perf_counter()
            walking_lower_bound = compute_bound_report(self.instance).walking_lb
            bound_time = perf_counter() - bound_started
        heuristic_method = None
        heuristic_time = 0.0
        if warm_start is None and self.instance.profile == "karsu2021":
            from .heuristics import karsu_upper_bound

            heuristic = karsu_upper_bound(self.instance)
            if heuristic is not None:
                warm_start = heuristic.assignments
                heuristic_method = heuristic.method
                heuristic_time = heuristic.elapsed
        gp, GRB = _gurobi()
        try:
            build_started = perf_counter()
            gp, GRB, model, x, remote = self._build(
                threads, seed, fixed_zero=fixed_zero, mip_focus=mip_focus,
                conflict_form=conflict_form, branch_priorities=branch_priorities,
                eligible_override=eligible_override,
            )
            clique_count = getattr(self, "_last_clique_count", 0)
            model_build_time = perf_counter() - build_started
        except gp.GurobiError as error:
            raise MIPUnavailable(f"Gurobi could not build the model: {error}") from error
        remote_optimum: int | None = None
        remote_lower_bound: int | None = None
        remote_upper_bound: int | None = None
        gurobi_time = 0.0
        phase_r_assignment: dict[str, str] | None = None

        def optimize_with_timing() -> tuple[
            float | None, float | None, list[tuple[float, float, float]]
        ]:
            best = {"objective": float("inf"), "runtime": None}
            root = {"runtime": None}
            progress: list[tuple[float, float, float]] = []

            def callback(callback_model, where):
                if perf_counter() >= hard_deadline:
                    callback_model.terminate()
                    return
                if where == GRB.Callback.MIP:
                    runtime = callback_model.cbGet(GRB.Callback.RUNTIME)
                    incumbent = callback_model.cbGet(GRB.Callback.MIP_OBJBST)
                    bound = callback_model.cbGet(GRB.Callback.MIP_OBJBND)
                    if not progress or (
                        incumbent != progress[-1][1] or bound != progress[-1][2]
                    ):
                        progress.append((runtime, incumbent, bound))
                elif where == GRB.Callback.MIPNODE and root["runtime"] is None:
                    node_count = callback_model.cbGet(GRB.Callback.MIPNODE_NODCNT)
                    if node_count <= 0.5:
                        root["runtime"] = callback_model.cbGet(GRB.Callback.RUNTIME)
                elif where == GRB.Callback.MIPSOL:
                    value = callback_model.cbGet(GRB.Callback.MIPSOL_OBJ)
                    runtime = callback_model.cbGet(GRB.Callback.RUNTIME)
                    bound = callback_model.cbGet(GRB.Callback.MIPSOL_OBJBND)
                    if value < best["objective"] - 1e-9:
                        best["objective"] = value
                        best["runtime"] = runtime
                        progress.append((runtime, value, bound))

            model.optimize(callback)
            return best["runtime"], root["runtime"], progress

        def progress_integrals(
            progress: list[tuple[float, float, float]],
            runtime: float,
            final_upper: float,
            final_lower: float,
        ) -> tuple[float, float]:
            """Areas of primal and dual error curves in solver-objective units."""

            samples = [(0.0, float("inf"), -float("inf")), *progress]
            samples.append((runtime, final_upper, final_lower))
            primal = dual = 0.0
            for left, right in zip(samples, samples[1:]):
                duration = max(0.0, right[0] - left[0])
                incumbent, bound = left[1], left[2]
                primal_error = (
                    1.0 if not isfinite(incumbent)
                    else max(0.0, (incumbent - final_lower) / max(1.0, abs(incumbent)))
                )
                dual_error = (
                    1.0 if not isfinite(bound)
                    else max(0.0, (final_upper - bound) / max(1.0, abs(final_upper)))
                )
                primal += duration * min(1.0, primal_error)
                dual += duration * min(1.0, dual_error)
            return primal, dual

        def decode_current() -> dict[str, str]:
            assignments: dict[str, str] = {}
            for flight in self.instance.flights:
                selected = [
                    gate for gate in flight.eligible_gates
                    if (flight.id, gate) in x and x[flight.id, gate].X > 0.5
                ]
                if len(selected) != 1:
                    raise RuntimeError(
                        f"invalid Gurobi solution for {flight.id}: {selected}"
                    )
                assignments[flight.id] = selected[0]
            return assignments

        if flow_fixed:
            if self.instance.profile != "karsu2021" or self.instance.remote_limit is None:
                raise ValueError("flow-mip is defined only for the karsu2021 profile")
            remote_optimum = self.instance.remote_limit
            remote_lower_bound = remote_optimum
            remote_upper_bound = remote_optimum
        elif not self.instance.remote_gates:
            remote_optimum = 0
            remote_lower_bound = 0
            remote_upper_bound = 0
        else:
            model.setObjective(remote, GRB.MINIMIZE)
            model.Params.TimeLimit = timeout
            try:
                phase_r_best_time, _, _ = optimize_with_timing()
            except gp.GurobiError as error:
                raise MIPUnavailable(f"Gurobi could not solve the R phase: {error}") from error
            gurobi_time += model.Runtime
            remote_lower_bound = (
                max(0, ceil(model.ObjBound - 1e-6))
                if isfinite(model.ObjBound) else None
            )
            if model.SolCount == 0:
                return MIPSolution(
                    status=(
                        "UNSAT" if model.Status == GRB.INFEASIBLE else "TIME_LIMIT"
                    ),
                    objective=None,
                    assignments={},
                    lower_bound=None,
                    upper_bound=None,
                    variables=model.NumVars,
                    constraints=model.NumConstrs,
                    time_to_best=None,
                    time_to_proof=None,
                    gurobi_time=gurobi_time,
                    remote_optimum=None,
                    mip_gap=None,
                    remote_lower_bound=remote_lower_bound,
                    remote_upper_bound=None,
                )
            remote_upper_bound = int(round(model.ObjVal))
            phase_r_assignment = decode_current()
            if model.Status != GRB.OPTIMAL:
                objective = self.evaluator.evaluate(phase_r_assignment)
                return MIPSolution(
                    status="TIME_LIMIT",
                    objective=objective,
                    assignments=phase_r_assignment,
                    lower_bound=None,
                    upper_bound=objective.total,
                    variables=model.NumVars,
                    constraints=model.NumConstrs,
                    time_to_best=phase_r_best_time,
                    time_to_proof=None,
                    gurobi_time=gurobi_time,
                    remote_optimum=None,
                    mip_gap=float(model.MIPGap),
                    remote_lower_bound=remote_lower_bound,
                    remote_upper_bound=remote_upper_bound,
                )
            remote_optimum = remote_upper_bound
            remote_lower_bound = remote_optimum

        if self.instance.remote_gates:
            model.addConstr(remote == remote_optimum, name="fix_remote_optimum")
        if self.instance.profile == "karsu2021":
            from .bounds import compute_karsu_terminal_remote_optima

            terminal_limits = compute_karsu_terminal_remote_optima(self.instance)
            for terminal in sorted(terminal_limits):
                limit = terminal_limits[terminal]
                model.addConstr(
                    gp.quicksum(
                        x[flight.id, gate]
                        for flight in self.instance.flights
                        if str(flight.terminal) == terminal
                        for gate in flight.eligible_gates
                        if gate in self.instance.remote_gates and (flight.id, gate) in x
                    ) == limit,
                    name=f"fix_remote[{terminal}]",
                )
            if formulation == "passenger-flow":
                remote_set = set(self.instance.remote_gates)
                for terminal in sorted(terminal_limits):
                    fixed_gates = [
                        gate.id for gate in self.instance.gates
                        if gate.id not in remote_set and str(gate.terminal) == terminal
                    ]
                    terminal_flights = [
                        flight for flight in self.instance.flights
                        if str(flight.terminal) == terminal
                    ]
                    candidates: set[frozenset[str]] = set()
                    for time in sorted({flight.arrival for flight in terminal_flights}):
                        active = frozenset(
                            flight.id for flight in terminal_flights
                            if flight.arrival <= time < flight.departure + self.instance.buffer
                        )
                        if len(active) > len(fixed_gates):
                            candidates.add(active)
                    maximal = sorted(
                        (
                            tuple(sorted(clique))
                            for clique in candidates
                            if not any(clique < other for other in candidates)
                        ),
                        key=lambda item: (len(item), item),
                    )
                    for index, clique in enumerate(maximal):
                        model.addConstr(
                            gp.quicksum(
                                x[flight, gate]
                                for flight in clique
                                for gate in self.instance.remote_gates
                                if (flight, gate) in x
                            ) >= len(clique) - len(fixed_gates),
                            name=f"karsu23_apron_clique[{terminal},{index}]",
                        )
        walking_build_started = perf_counter()
        objective_builder = {
            "passenger-flow": self._passenger_flow_objective,
            "okur25": self._okur25_objective,
            "transportation": self._walking_objective,
            "selective-flow": lambda gp, GRB, model, x: self._selective_flow_objective(
                gp, GRB, model, x, disaggregate_ratio
            ),
        }[formulation]
        walking, walking_offset, walking_gcd = objective_builder(gp, GRB, model, x)
        scaled_walking_lb = max(
            0,
            (
                walking_lower_bound - walking_offset + walking_gcd - 1
            ) // walking_gcd,
        )
        model.addConstr(
            walking >= scaled_walking_lb, name="walking_analytical_lower_bound"
        )
        walking_build_time = perf_counter() - walking_build_started
        model.setObjective(walking, GRB.MINIMIZE)
        incumbent_objective = None
        strict_scaled_cutoff = None
        if warm_start:
            for (flight, gate), variable in x.items():
                variable.Start = 1.0 if warm_start.get(flight) == gate else 0.0
            if strict_incumbent_cutoff:
                incumbent_objective = self.evaluator.evaluate(warm_start)
                strict_scaled_cutoff = (
                    incumbent_objective.total - 1 - walking_offset
                ) // walking_gcd
                # Integer scaled objectives <= this value are exactly the
                # solutions that improve the incumbent.  A half-unit Cutoff
                # keeps the original LP unchanged while excluding U itself.
                model.Params.Cutoff = strict_scaled_cutoff + 0.5
        remaining = max(0.001, hard_deadline - perf_counter())
        model.Params.TimeLimit = remaining
        model_fp = compute_model_fingerprint(model)
        phase_w_offset = perf_counter() - started
        if perf_counter() >= hard_deadline:
            phase_w_best_time, root_relaxation_time, progress = None, None, []
        else:
            try:
                phase_w_best_time, root_relaxation_time, progress = optimize_with_timing()
            except gp.GurobiError as error:
                raise MIPUnavailable(f"Gurobi could not solve the W phase: {error}") from error
        gurobi_time += model.Runtime
        elapsed = perf_counter() - started
        first_lp_bound_time: float | None = None
        for rt, _, bnd_v in progress:
            if isfinite(bnd_v):
                cand_lb = walking_offset + walking_gcd * float(bnd_v)
                if cand_lb > walking_lower_bound + 1e-6:
                    first_lp_bound_time = round(phase_w_offset + max(0.0, float(rt)), 4)
                    break
        def _safe_obj_bound(m_obj) -> float:
            try:
                val = float(m_obj.ObjBound)
                return val if isfinite(val) else float("-inf")
            except Exception:
                return float("-inf")

        if model.SolCount == 0:
            fallback = warm_start or phase_r_assignment
            objective = self.evaluator.evaluate(fallback) if fallback else None
            cutoff_proof = (
                strict_incumbent_cutoff
                and incumbent_objective is not None
                and model.Status in {GRB.INFEASIBLE, GRB.CUTOFF}
            )
            obj_bnd_val = _safe_obj_bound(model)
            raw_bnd = (
                walking_offset + walking_gcd * obj_bnd_val
                if isfinite(obj_bnd_val) else float(walking_lower_bound)
            )
            solver_lower = (
                walking_offset + walking_gcd * ceil(obj_bnd_val - 1e-6)
                if isfinite(obj_bnd_val) else walking_lower_bound
            )
            upper = None if objective is None else objective.total
            lower = (
                upper if cutoff_proof else min(
                    upper if upper is not None else walking_lower_bound,
                    max(walking_lower_bound, solver_lower),
                )
            )
            trace_empty: list[tuple[float, float, float]] = []
            if upper is not None:
                trace_empty.append((round(elapsed, 3), float(lower), float(upper)))
            return MIPSolution(
                status="OPTIMUM" if cutoff_proof else (
                    "UNSAT" if model.Status == GRB.INFEASIBLE else "TIME_LIMIT"
                ),
                objective=objective,
                assignments=fallback or {},
                lower_bound=lower,
                upper_bound=upper,
                variables=model.NumVars,
                constraints=model.NumConstrs,
                time_to_best=None,
                time_to_proof=elapsed if cutoff_proof else None,
                gurobi_time=gurobi_time,
                remote_optimum=remote_optimum,
                mip_gap=None,
                remote_lower_bound=remote_lower_bound,
                remote_upper_bound=remote_upper_bound,
                heuristic_method=heuristic_method,
                heuristic_time=heuristic_time,
                preprocess_time=(
                    bound_time + model_build_time + walking_build_time + heuristic_time
                ),
                mip_formulation=formulation,
                conflict_form=conflict_form,
                clique_count=clique_count,
                model_build_time=model_build_time + walking_build_time,
                root_relaxation_time=root_relaxation_time,
                termination_reason=(
                    "STRICT_CUTOFF_PROOF" if cutoff_proof else
                    "INFEASIBLE" if model.Status == GRB.INFEASIBLE else
                    "CUTOFF" if model.Status == GRB.CUTOFF else "TIME_LIMIT"
                ),
                raw_obj_bound=raw_bnd,
                bound_trace=trace_empty,
                model_fingerprint=model_fp,
                first_lp_bound_time=first_lp_bound_time,
            )
        assignments = decode_current()
        objective = self.evaluator.evaluate(assignments)
        upper = objective.total
        # A very short time limit can expire after a MIP start is accepted but
        # before Gurobi establishes a finite root bound.  The normalization
        # offset is still a valid lower bound in that case.
        obj_bnd_val = _safe_obj_bound(model)
        raw_bnd = (
            walking_offset + walking_gcd * obj_bnd_val
            if isfinite(obj_bnd_val)
            else float(walking_offset)
        )
        solver_lower = (
            walking_offset + walking_gcd * ceil(obj_bnd_val - 1e-6)
            if isfinite(obj_bnd_val)
            else walking_offset
        )
        lower = min(
            upper, max(walking_offset, solver_lower, walking_lower_bound)
        )
        status = (
            "OPTIMUM"
            if model.Status == GRB.OPTIMAL or lower >= upper
            else "TIME_LIMIT"
        )
        primal_integral, dual_integral = progress_integrals(
            progress,
            model.Runtime,
            float(model.ObjVal),
            float(model.ObjBound) if isfinite(model.ObjBound) else float(scaled_walking_lb),
        )
        raw_trace: list[tuple[float, float, float, bool]] = []
        cur_lb_t = float(walking_lower_bound)
        cur_ub_t = float("inf")
        for rt, inc_v, bnd_v in progress:
            lb_c = False
            ub_imp = False
            if isfinite(bnd_v):
                cand_lb = walking_offset + walking_gcd * float(bnd_v)
                if cand_lb > cur_lb_t + 1e-6:
                    cur_lb_t = cand_lb
                    lb_c = True
            if isfinite(inc_v):
                cand_ub = walking_offset + walking_gcd * float(inc_v)
                if cand_ub < cur_ub_t - 1e-6:
                    cur_ub_t = cand_ub
                    ub_imp = True
            if isfinite(cur_ub_t) and (lb_c or ub_imp or not raw_trace):
                raw_trace.append(
                    (round(phase_w_offset + max(0.0, float(rt)), 3), round(cur_lb_t, 2), round(cur_ub_t, 2), ub_imp)
                )
        if len(raw_trace) <= 80:
            trace = [(t, l, u) for t, l, u, _ in raw_trace]
        else:
            keep = {0, len(raw_trace) - 1} | {idx for idx, it in enumerate(raw_trace) if it[3]}
            rem = max(0, 80 - len(keep))
            oth = [idx for idx in range(len(raw_trace)) if idx not in keep]
            if rem > 0 and oth:
                step = max(1, len(oth) // rem)
                keep.update(oth[::step][:rem])
            trace = [(raw_trace[idx][0], raw_trace[idx][1], raw_trace[idx][2]) for idx in sorted(keep)]
        end_pt = (round(elapsed, 3), float(lower), float(upper))
        if not trace or trace[-1] != end_pt:
            trace.append(end_pt)
        status_name = {
            GRB.OPTIMAL: "OPTIMAL",
            GRB.TIME_LIMIT: "TIME_LIMIT",
            GRB.INFEASIBLE: "INFEASIBLE",
            GRB.INTERRUPTED: "INTERRUPTED",
        }.get(model.Status, f"GUROBI_STATUS_{model.Status}")
        return MIPSolution(
            status=status,
            objective=objective,
            assignments=assignments,
            lower_bound=lower,
            upper_bound=upper,
            variables=model.NumVars,
            constraints=model.NumConstrs,
            time_to_best=(
                phase_w_offset + phase_w_best_time
                if phase_w_best_time is not None else elapsed
            ),
            time_to_proof=elapsed if status == "OPTIMUM" else None,
            gurobi_time=gurobi_time,
            remote_optimum=remote_optimum,
            mip_gap=float(model.MIPGap) if model.SolCount else None,
            remote_lower_bound=remote_lower_bound,
            remote_upper_bound=remote_upper_bound,
            heuristic_method=heuristic_method,
            heuristic_time=heuristic_time,
            preprocess_time=(
                bound_time + model_build_time + walking_build_time + heuristic_time
            ),
            mip_formulation=formulation,
            conflict_form=conflict_form,
            clique_count=clique_count,
            model_build_time=model_build_time + walking_build_time,
            root_relaxation_time=root_relaxation_time,
            primal_integral=primal_integral,
            dual_integral=dual_integral,
            termination_reason=status_name,
            disaggregated_origins=getattr(self, "_last_disaggregated_origins", 0),
            raw_obj_bound=raw_bnd,
            bound_trace=trace,
            model_fingerprint=model_fp,
            first_lp_bound_time=first_lp_bound_time,
        )


class TransportMIPModel(GurobiMIPModel):
    """Strengthened transportation baseline."""

    def solve(self, *args, **kwargs) -> MIPSolution:
        kwargs.setdefault("formulation", "transportation")
        return super().solve(*args, **kwargs)


class Karsu23MIPModel(GurobiMIPModel):
    """Karsu--Solyalı (2023) FC formulation."""

    def solve(self, *args, **kwargs) -> MIPSolution:
        kwargs.setdefault("formulation", "passenger-flow")
        return super().solve(*args, **kwargs)


class Okur25MIPModel(GurobiMIPModel):
    """Okur--Karsu--Solyalı (2025) four-index formulation."""

    def solve(self, *args, **kwargs) -> MIPSolution:
        kwargs.setdefault("formulation", "okur25")
        return super().solve(*args, **kwargs)


def solve_flow_sat_mip(
    instance: AGAPInstance,
    timeout: float,
    sat_ratio: float,
    solver: str = "g3",
    encoder: str = "pb-amo-adder",
    seed: int = 1,
    threads: int = 1,
    include_lp_bound: bool = False,
    use_symmetry: bool = False,
    use_preprocess: bool = True,
    hybrid_policy: str = "fixed",
) -> MIPSolution | Any:
    """Spend a fixed fraction on SAT-LNS, then pass its incumbent to Gurobi."""

    hybrid_started = perf_counter()
    if sat_ratio not in {0.0, 0.10, 0.25, 0.50}:
        raise ValueError("sat_ratio must be one of 0, 0.10, 0.25, 0.50")
    if hybrid_policy not in {"fixed", "adaptive"}:
        raise ValueError("hybrid_policy must be 'fixed' or 'adaptive'")
    warm_start = None
    sat_solution = None
    sat_model = None
    sat_elapsed = 0.0
    if sat_ratio > 0:
        from .lns import SATLNSModel

        sat_started = perf_counter()
        sat_budget = max(0.001, timeout * sat_ratio)
        sat_model = SATLNSModel(
            instance,
            seed=seed,
            include_lp_bound=include_lp_bound,
            use_symmetry=use_symmetry,
            use_preprocess=use_preprocess,
        )
        sat_solution = sat_model.solve(
            solver=solver,
            timeout=sat_budget,
            encoder=encoder,
            early_stop_after=(
                None if hybrid_policy == "fixed"
                else max(1.0, min(sat_budget, timeout * 0.10))
            ),
        )
        sat_elapsed = perf_counter() - sat_started
        warm_start = sat_solution.assignments or None
        if sat_solution.status == "OPTIMUM":
            return sat_solution
    result = GurobiMIPModel(instance).solve(
        timeout=max(0.001, timeout - sat_elapsed),
        threads=threads,
        seed=seed,
        flow_fixed=True,
        warm_start=warm_start,
        fixed_zero=(None if sat_model is None else sat_model.lp_fixed_zero),
    )
    sat_is_better = (
        warm_start is not None
        and sat_solution.objective is not None
        and result.objective is not None
        and result.objective.total > sat_solution.objective.total
    )
    if sat_is_better:
        time_to_best = sat_solution.time_to_best
        objective = sat_solution.objective
        assignments = sat_solution.assignments
        upper_bound = sat_solution.objective.total
    else:
        time_to_best = (
            None if result.time_to_best is None else sat_elapsed + result.time_to_best
        )
        objective = result.objective
        assignments = result.assignments
        upper_bound = result.upper_bound
    lower_candidates = [
        value for value in (
            result.lower_bound,
            None if sat_solution is None else sat_solution.lower_bound,
        ) if value is not None
    ]
    combined_lower = max(lower_candidates) if lower_candidates else None
    combined_optimal = (
        upper_bound is not None
        and combined_lower is not None
        and combined_lower >= upper_bound
    )
    status = "OPTIMUM" if combined_optimal else result.status
    time_to_proof = (
        perf_counter() - hybrid_started
        if combined_optimal and result.status != "OPTIMUM"
        else (
            None if result.time_to_proof is None
            else sat_elapsed + result.time_to_proof
        )
    )
    return MIPSolution(
        status=status,
        objective=objective,
        assignments=assignments,
        lower_bound=combined_lower,
        upper_bound=upper_bound,
        variables=result.variables,
        constraints=result.constraints,
        time_to_best=time_to_best,
        time_to_proof=time_to_proof,
        gurobi_time=result.gurobi_time,
        remote_optimum=result.remote_optimum,
        mip_gap=result.mip_gap,
        remote_lower_bound=result.remote_lower_bound,
        remote_upper_bound=result.remote_upper_bound,
        sat_time=sat_elapsed,
        heuristic_method=(
            None if sat_solution is None else sat_solution.heuristic_method
        ),
        heuristic_time=(
            0.0 if sat_solution is None else sat_solution.heuristic_time
        ),
        preprocess_time=(
            result.preprocess_time
            + (0.0 if sat_solution is None else sat_solution.preprocess_time)
        ),
        bound_components=(
            None if sat_solution is None else sat_solution.bound_components
        ),
    )
