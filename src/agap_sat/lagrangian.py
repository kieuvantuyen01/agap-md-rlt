from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import json
from math import inf, sqrt
from time import perf_counter

from .bounds import compute_bound_report, compute_karsu_terminal_remote_optima
from .heuristics import HeuristicResult, karsu_upper_bound
from .instance import AGAPInstance
from .mip import GurobiMIPModel, MIPSolution, _gurobi
from .model import MaxSATModel


MultiplierKey = tuple[str, int, str]


def _ceil_div(value: int, divisor: int) -> int:
    return -((-value) // divisor)


@dataclass(frozen=True)
class LagrangianRun:
    solution: MIPSolution
    fixed_zero: frozenset[tuple[str, str]]
    branch_priorities: dict[tuple[str, str], int]
    multipliers: dict[MultiplierKey, int]


def _add_k21_remote_equalities(gp, model, x, instance: AGAPInstance) -> None:
    if instance.profile != "karsu2021" or instance.remote_limit is None:
        raise ValueError("the K21 exact methods require profile karsu2021")
    remote = set(instance.remote_gates)
    model.addConstr(
        gp.quicksum(
            variable for (flight, gate), variable in x.items() if gate in remote
        ) == instance.remote_limit,
        name="fix_remote_optimum",
    )
    for terminal, limit in compute_karsu_terminal_remote_optima(instance).items():
        model.addConstr(
            gp.quicksum(
                x[flight.id, gate]
                for flight in instance.flights
                if str(flight.terminal) == terminal
                for gate in instance.remote_gates
                if (flight.id, gate) in x
            ) == limit,
            name=f"fix_remote[{terminal}]",
        )


def _decode(instance: AGAPInstance, x) -> dict[str, str]:
    result: dict[str, str] = {}
    for flight in instance.flights:
        selected = [
            gate for gate in flight.eligible_gates
            if (flight.id, gate) in x and x[flight.id, gate].X > 0.5
        ]
        if len(selected) != 1:
            raise RuntimeError(f"invalid MIP assignment for {flight.id}: {selected}")
        result[flight.id] = selected[0]
    return result


def _ifs_assignment(
    instance: AGAPInstance,
    timeout: float,
    threads: int,
    seed: int,
    conflict_form: str,
    use_ifs_prime: bool = False,
) -> tuple[dict[str, str] | None, float, int, int]:
    """Solve formulation (15) (IFS) or Section 4.3 IFS' of Karsu--Solyalı (2023)."""

    started = perf_counter()
    gp, GRB = _gurobi()
    base = GurobiMIPModel(instance)
    gp, GRB, model, x, _ = base._build(
        threads, seed, conflict_form=conflict_form
    )
    clique_count = getattr(base, "_last_clique_count", 0)
    if instance.profile == "karsu2021":
        _add_k21_remote_equalities(gp, model, x, instance)
    elif instance.remote_gates:
        raise ValueError("RFH generalized mode supports ICN instances without apron")
    expression = gp.LinExpr()
    if use_ifs_prime:
        for flight in instance.flights:
            for gate in flight.eligible_gates:
                coefficient = (
                    instance.terminal_to_gate[gate] * flight.departing_passengers
                    + instance.gate_to_terminal[gate] * flight.arriving_passengers
                )
                if coefficient:
                    expression += coefficient * x[flight.id, gate]
    else:
        incoming = {flight.id: 0 for flight in instance.flights}
        outgoing = {flight.id: 0 for flight in instance.flights}
        for transfer in instance.transfers:
            outgoing[transfer.origin] += transfer.passengers
            incoming[transfer.destination] += transfer.passengers
        gates = instance.gate_ids
        average_to = {
            gate: sum(instance.gate_to_gate[other][gate] for other in gates) / len(gates)
            for gate in gates
        }
        average_from = {
            gate: sum(instance.gate_to_gate[gate][other] for other in gates) / len(gates)
            for gate in gates
        }
        for flight in instance.flights:
            for gate in flight.eligible_gates:
                coefficient = (
                    average_to[gate] * incoming[flight.id]
                    + average_from[gate] * outgoing[flight.id]
                    + instance.terminal_to_gate[gate] * flight.departing_passengers
                    + instance.gate_to_terminal[gate] * flight.arriving_passengers
                )
                expression += coefficient * x[flight.id, gate]
    model.setObjective(expression, GRB.MINIMIZE)
    model.Params.TimeLimit = max(0.001, timeout)
    model.optimize()
    assignment = _decode(instance, x) if model.SolCount else None
    return assignment, perf_counter() - started, model.NumConstrs, clique_count


def karsu23_restricted_heuristic(
    instance: AGAPInstance,
    timeout: float,
    threads: int = 1,
    seed: int = 1,
    conflict_form: str = "clique",
    initial_beta: int = 6,
    walking_lower_bound: int | None = None,
) -> HeuristicResult | None:
    """IFS (or IFS' on ICN) followed by the restricted FC matheuristic (Karsu--Solyalı 2023)."""

    if timeout <= 0 or (
        instance.profile != "karsu2021" and bool(instance.remote_gates)
    ):
        return None
    started = perf_counter()
    # Section 4.3 of Karsu--Solyalı (2023): on no-apron AGAP-WD (ICN), use IFS'
    # and solve the restricted formulation once with fixed beta (beta=8).
    icn_mode = instance.profile != "karsu2021" and not instance.remote_gates
    return_margin = min(6.0, max(0.05, timeout * 0.10))
    working_budget = max(0.001, timeout - return_margin)
    evaluator = MaxSATModel(instance)
    fallback = karsu_upper_bound(instance)
    best_assignment = None if fallback is None else fallback.assignments
    best_value = inf if fallback is None else fallback.objective.total
    best_time = None if fallback is None else fallback.elapsed
    ifs_budget = min(
        max(0.01, working_budget * (0.15 if icn_mode else 0.10)),
        max(0.01, working_budget - 0.01),
    )
    ifs, _, _, _ = _ifs_assignment(
        instance, ifs_budget, threads, seed, conflict_form, use_ifs_prime=icn_mode
    )
    if ifs is None:
        return fallback
    ifs_value = evaluator.evaluate(ifs).total
    if ifs_value < best_value:
        best_assignment, best_value = ifs, ifs_value
        best_time = perf_counter() - started

    remote = set(instance.remote_gates)
    incoming = {flight.id: 0 for flight in instance.flights}
    outgoing = {flight.id: 0 for flight in instance.flights}
    for transfer in instance.transfers:
        outgoing[transfer.origin] += transfer.passengers
        incoming[transfer.destination] += transfer.passengers
    all_gates = instance.gate_ids
    average_to = {
        gate: sum(instance.gate_to_gate[other][gate] for other in all_gates) / len(all_gates)
        for gate in all_gates
    }
    average_from = {
        gate: sum(instance.gate_to_gate[gate][other] for other in all_gates) / len(all_gates)
        for gate in all_gates
    }
    ranked: dict[str, list[str]] = {}
    for flight in instance.flights:
        fixed = [gate for gate in flight.eligible_gates if gate not in remote]
        ranked[flight.id] = sorted(
            fixed,
            key=lambda gate: (
                (
                    instance.terminal_to_gate[gate] * flight.departing_passengers
                    + instance.gate_to_terminal[gate] * flight.arriving_passengers
                    if icn_mode
                    else (
                        average_to[gate] * incoming[flight.id]
                        + average_from[gate] * outgoing[flight.id]
                        + instance.terminal_to_gate[gate] * flight.departing_passengers
                        + instance.gate_to_terminal[gate] * flight.arriving_passengers
                    )
                ),
                gate,
            ),
        )
    maximum = max((len(items) + (0 if icn_mode else 1) for items in ranked.values()), default=1)
    beta = min(maximum, max(2, initial_beta))
    previous = None
    while perf_counter() - started < working_budget and beta <= maximum:
        domains: dict[str, tuple[str, ...]] = {}
        take_k = beta if icn_mode else max(0, beta - 1)
        for flight in instance.flights:
            selected = list(ranked[flight.id][:take_k])
            if ifs[flight.id] not in remote and ifs[flight.id] not in selected:
                if selected:
                    selected[-1] = ifs[flight.id]
                else:
                    selected.append(ifs[flight.id])
            selected.extend(
                gate for gate in flight.eligible_gates
                if gate in remote and gate not in selected
            )
            domains[flight.id] = tuple(selected)
        remaining = working_budget - (perf_counter() - started)
        if remaining <= 0.1:
            break
        result = GurobiMIPModel(instance).solve(
            timeout=remaining,
            threads=threads,
            seed=seed,
            flow_fixed=(instance.profile == "karsu2021"),
            warm_start=ifs,
            walking_lower_bound=walking_lower_bound,
            formulation="passenger-flow",
            conflict_form=conflict_form,
            eligible_override=domains,
        )
        value = inf if result.objective is None else result.objective.total
        if value < best_value:
            best_assignment, best_value = result.assignments, value
            best_time = perf_counter() - started
        if icn_mode:
            break
        if previous is not None and value >= previous:
            break
        previous = value
        if beta == maximum:
            break
        beta += 1
    if best_assignment is None:
        return None
    label = (
        f"karsu23-ifsprime-restricted-fc-beta{beta}"
        if icn_mode
        else f"karsu23-ifs-restricted-fc-beta{beta}"
    )
    return HeuristicResult(
        assignments=best_assignment,
        objective=evaluator.evaluate(best_assignment),
        method=label,
        elapsed=perf_counter() - started,
        time_to_best=best_time,
    )


def solve_karsu23_rfh(
    instance: AGAPInstance,
    timeout: float = 200.0,
    threads: int = 1,
    seed: int = 1,
    conflict_form: str = "clique",
    initial_beta: int = 6,
) -> MIPSolution:
    """Paper-facing wrapper for the 2023 IFS/restricted-FC heuristic.

    RFH produces an upper bound.  It is reported as ``OPTIMUM`` only when the
    independently computed analytical lower bound meets that upper bound.
    """

    started = perf_counter()
    analytical = compute_bound_report(instance).walking_lb
    remaining = max(0.05, timeout - (perf_counter() - started))
    result = karsu23_restricted_heuristic(
        instance,
        timeout=remaining,
        threads=threads,
        seed=seed,
        conflict_form=conflict_form,
        initial_beta=initial_beta,
        walking_lower_bound=analytical,
    )
    elapsed = perf_counter() - started
    if result is None:
        return MIPSolution(
            status="TIME_LIMIT", objective=None, assignments={},
            lower_bound=analytical, upper_bound=None, variables=0,
            constraints=0, time_to_best=None, time_to_proof=None,
            gurobi_time=elapsed, remote_optimum=instance.remote_limit,
            mip_gap=None, remote_lower_bound=instance.remote_limit,
            remote_upper_bound=instance.remote_limit,
            heuristic_method="karsu23-rfh", heuristic_time=elapsed,
            mip_formulation="karsu23-restricted-passenger-flow",
            conflict_form=conflict_form, selected_route="karsu23-rfh",
            termination_reason="NO_INCUMBENT",
        )
    upper = result.objective.total
    lower = min(analytical, upper)
    optimal = lower >= upper
    return MIPSolution(
        status="OPTIMUM" if optimal else "FEASIBLE",
        objective=result.objective,
        assignments=result.assignments,
        lower_bound=lower,
        upper_bound=upper,
        variables=0,
        constraints=0,
        time_to_best=result.time_to_best,
        time_to_proof=(elapsed if optimal else None),
        gurobi_time=elapsed,
        remote_optimum=instance.remote_limit,
        mip_gap=(0.0 if optimal else (upper - lower) / max(1, abs(upper))),
        remote_lower_bound=instance.remote_limit,
        remote_upper_bound=instance.remote_limit,
        heuristic_method=result.method,
        heuristic_time=result.elapsed,
        preprocess_time=result.elapsed,
        mip_formulation="karsu23-restricted-passenger-flow",
        conflict_form=conflict_form,
        selected_route="karsu23-rfh",
        termination_reason="BOUND_MATCH" if optimal else "HEURISTIC_COMPLETE",
    )


def solve_rfh_cutoff_mip(
    instance: AGAPInstance,
    timeout: float = 60.0,
    threads: int = 1,
    seed: int = 1,
    conflict_form: str = "clique",
    heuristic_ratio: float = 0.10,
    initial_beta: int = 6,
    strict_cutoff: bool = True,
) -> MIPSolution:
    """RFH incumbent followed by an exact FC proof, optionally with cutoff."""

    if not 0 < heuristic_ratio < 1:
        raise ValueError("heuristic_ratio must be in (0, 1)")
    started = perf_counter()
    analytical = compute_bound_report(instance).walking_lb
    heuristic = karsu23_restricted_heuristic(
        instance,
        timeout=max(0.001, timeout * heuristic_ratio),
        threads=threads,
        seed=seed,
        conflict_form=conflict_form,
        initial_beta=initial_beta,
    )
    heuristic_elapsed = perf_counter() - started
    warm_start = None if heuristic is None else heuristic.assignments
    remaining = timeout - heuristic_elapsed
    if remaining <= 0.001:
        objective = None if heuristic is None else heuristic.objective
        return MIPSolution(
            status="TIME_LIMIT", objective=objective,
            assignments={} if heuristic is None else heuristic.assignments,
            lower_bound=min(
                analytical, analytical if objective is None else objective.total
            ),
            upper_bound=None if objective is None else objective.total,
            variables=0, constraints=0,
            time_to_best=None if heuristic is None else heuristic.time_to_best,
            time_to_proof=None, gurobi_time=0.0,
            remote_optimum=instance.remote_limit, mip_gap=None,
            remote_lower_bound=instance.remote_limit,
            remote_upper_bound=instance.remote_limit,
            heuristic_method=(
                "karsu23-rfh" if heuristic is None else heuristic.method
            ),
            heuristic_time=heuristic_elapsed,
            selected_route="rfh-time-limit", termination_reason="TIME_LIMIT",
        )
    mip = GurobiMIPModel(instance).solve(
        timeout=remaining,
        threads=threads,
        seed=seed,
        flow_fixed=True,
        warm_start=warm_start,
        mip_focus=3,
        walking_lower_bound=analytical,
        formulation="passenger-flow",
        conflict_form=conflict_form,
        strict_incumbent_cutoff=strict_cutoff and warm_start is not None,
    )
    used_heuristic_incumbent = (
        heuristic is not None
        and mip.objective is not None
        and mip.objective.total == heuristic.objective.total
    )
    return replace(
        mip,
        time_to_best=(
            heuristic.time_to_best
            if used_heuristic_incumbent else
            None if mip.time_to_best is None else heuristic_elapsed + mip.time_to_best
        ),
        time_to_proof=(
            None if mip.time_to_proof is None else heuristic_elapsed + mip.time_to_proof
        ),
        heuristic_method=None if heuristic is None else heuristic.method,
        heuristic_time=heuristic_elapsed,
        preprocess_time=mip.preprocess_time + heuristic_elapsed,
        selected_route=(
            "rfh-strict-cutoff-karsu23-mip" if strict_cutoff
            else "rfh-karsu23-mip"
        ),
    )


def solve_routed_rfh_mip(
    instance: AGAPInstance,
    timeout: float = 60.0,
    threads: int = 1,
    seed: int = 1,
    conflict_form: str = "clique",
    heuristic_ratio: float = 0.10,
    initial_beta: int = 6,
    hybrid_min_columns: int = 150_000,
    hybrid_max_columns: int = 400_000,
) -> MIPSolution:
    """Static size router: direct FC outside the RFH-helpful middle band."""

    if not 0 <= hybrid_min_columns <= hybrid_max_columns:
        raise ValueError("require 0 <= hybrid_min_columns <= hybrid_max_columns")
    started = perf_counter()
    by_id = {flight.id: flight for flight in instance.flights}
    estimated_columns = sum(
        len(by_id[transfer.origin].eligible_gates)
        * len(by_id[transfer.destination].eligible_gates)
        for transfer in instance.transfers
    ) + sum(len(flight.eligible_gates) for flight in instance.flights)
    if not hybrid_min_columns <= estimated_columns <= hybrid_max_columns:
        analytical = compute_bound_report(instance).walking_lb
        remaining = max(0.001, timeout - (perf_counter() - started))
        direct = GurobiMIPModel(instance).solve(
            timeout=remaining,
            threads=threads,
            seed=seed,
            flow_fixed=True,
            mip_focus=0,
            walking_lower_bound=analytical,
            formulation="passenger-flow",
            conflict_form=conflict_form,
        )
        return replace(direct, selected_route="static-karsu23-fc")
    return solve_rfh_cutoff_mip(
        instance,
        timeout=timeout,
        threads=threads,
        seed=seed,
        conflict_form=conflict_form,
        heuristic_ratio=heuristic_ratio,
        initial_beta=initial_beta,
        strict_cutoff=False,
    )


def _terminal_relaxed_cost(
    instance: AGAPInstance,
    coefficients: dict[tuple[str, str], int],
    condition: tuple[str, str],
) -> int | None:
    """Independent-flight lower bound with exact terminal apron quotas."""

    remote = set(instance.remote_gates)
    quotas = compute_karsu_terminal_remote_optima(instance)
    total = 0
    for terminal, quota in quotas.items():
        flights = [
            flight for flight in instance.flights if str(flight.terminal) == terminal
        ]
        dp = [0] + [None] * len(flights)
        for flight in flights:
            options = []
            for gate in flight.eligible_gates:
                if flight.id == condition[0] and gate != condition[1]:
                    continue
                options.append((int(gate in remote), coefficients[flight.id, gate]))
            if not options:
                return None
            next_dp = [None] * (len(flights) + 1)
            for used, value in enumerate(dp):
                if value is None:
                    continue
                for add, cost in options:
                    target = used + add
                    candidate = value + cost
                    if next_dp[target] is None or candidate < next_dp[target]:
                        next_dp[target] = candidate
            dp = next_dp
        if quota >= len(dp) or dp[quota] is None:
            return None
        total += dp[quota]
    return total


class _ProximalBundle:
    """Small proximal bundle master used only to propose new multipliers."""

    def __init__(self, keys: tuple[MultiplierKey, ...], scale: int, max_cuts: int = 20):
        self.keys = keys
        self.scale = scale
        self.max_cuts = max_cuts
        self.cuts: list[tuple[dict[MultiplierKey, int], int, dict[MultiplierKey, int]]] = []

    def propose(
        self,
        point: dict[MultiplierKey, int],
        value: int,
        gradient: dict[MultiplierKey, int],
        center: dict[MultiplierKey, int],
        upper: int,
        timeout: float,
        threads: int = 1,
        seed: int = 1,
    ) -> dict[MultiplierKey, int]:
        self.cuts.append((dict(point), value, dict(gradient)))
        self.cuts = self.cuts[-self.max_cuts:]
        gp, GRB = _gurobi()
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        master = gp.Model("agap-lr-bundle", env=env)
        master.Params.OutputFlag = 0
        master.Params.Threads = threads
        master.Params.Seed = seed
        master.Params.TimeLimit = max(0.001, timeout)
        variables = {
            key: master.addVar(lb=-GRB.INFINITY, name=f"u[{index}]")
            for index, key in enumerate(self.keys)
        }
        eta = master.addVar(lb=-GRB.INFINITY, name="eta")
        for cut_index, (at, cut_value, subgradient) in enumerate(self.cuts):
            intercept = cut_value - sum(subgradient[key] * at[key] for key in self.keys)
            master.addConstr(
                eta <= intercept + gp.quicksum(
                    subgradient[key] * variables[key] for key in self.keys
                ),
                name=f"bundle_cut[{cut_index}]",
            )
        norm = sum(value * value for value in gradient.values())
        radius = max(float(self.scale), (upper - value) / max(1.0, sqrt(norm)))
        penalty = gp.quicksum(
            (variables[key] - center[key]) * (variables[key] - center[key])
            for key in self.keys
        ) / (2.0 * radius)
        master.setObjective(eta - penalty, GRB.MAXIMIZE)
        master.optimize()
        if master.SolCount == 0:
            return point
        return {key: int(round(variables[key].X)) for key in self.keys}


def solve_okur25_lagrangian(
    instance: AGAPInstance,
    timeout: float = 60.0,
    threads: int = 1,
    seed: int = 1,
    update: str = "subgradient",
    conflict_form: str = "clique",
    primal_heuristic: str = "karsu23",
    warm_start: dict[str, str] | None = None,
    warm_start_time_to_best: float | None = None,
    warm_start_method: str | None = None,
    warm_start_heuristic_time: float = 0.0,
    analytical_lower_bound: int | None = None,
    max_iterations: int = 1000,
    multiplier_scale: int = 1000,
) -> LagrangianRun:
    """Okur et al. four-index relaxation with certified scaled multipliers."""

    if instance.profile != "karsu2021":
        raise ValueError("okur25-lr is defined for profile karsu2021")
    if update not in {"subgradient", "bundle"}:
        raise ValueError("update must be 'subgradient' or 'bundle'")
    if primal_heuristic not in {"karsu23", "sat-lns", "both"}:
        raise ValueError("primal_heuristic must be karsu23, sat-lns, or both")
    if timeout <= 0:
        raise ValueError("timeout must be positive")
    started = perf_counter()
    evaluator = MaxSATModel(instance)
    if analytical_lower_bound is None:
        analytical_lower_bound = compute_bound_report(instance).walking_lb
    heuristic_time = warm_start_heuristic_time
    heuristic_method = warm_start_method
    if warm_start is None:
        heuristic_budget = max(0.001, min(timeout * 0.15, 2.0, timeout))
        candidates: list[tuple[int, dict[str, str], str]] = []
        if primal_heuristic in {"karsu23", "both"}:
            share = heuristic_budget if primal_heuristic == "karsu23" else heuristic_budget / 2
            heuristic = karsu23_restricted_heuristic(
                instance, share, threads, seed, conflict_form
            )
            if heuristic is None:
                heuristic = karsu_upper_bound(instance)
            if heuristic is not None:
                candidates.append((heuristic.objective.total, heuristic.assignments, heuristic.method))
        if primal_heuristic in {"sat-lns", "both"}:
            from .lns import SATLNSModel

            share = heuristic_budget if primal_heuristic == "sat-lns" else heuristic_budget / 2
            sat = SATLNSModel(instance, seed=seed).solve(
                timeout=share, solver="cadical195", encoder="pb-amo-adder"
            )
            if sat.assignments and sat.objective is not None:
                candidates.append((sat.objective.total, sat.assignments, "sat-lns"))
        if candidates:
            _, warm_start, heuristic_method = min(candidates, key=lambda item: item[0])
        heuristic_time = perf_counter() - started
    best_assignment = dict(warm_start or {})
    best_upper = (
        evaluator.evaluate(best_assignment).total if best_assignment else inf
    )
    best_time = (
        warm_start_time_to_best
        if best_assignment and warm_start_time_to_best is not None
        else heuristic_time if best_assignment else None
    )
    lr_started = perf_counter()

    gp, GRB = _gurobi()
    base = GurobiMIPModel(instance)
    gp, GRB, model, x, _ = base._build(
        threads, seed, conflict_form=conflict_form
    )
    clique_count = getattr(base, "_last_clique_count", 0)
    _add_k21_remote_equalities(gp, model, x, instance)
    if warm_start:
        for key, variable in x.items():
            variable.Start = float(warm_start.get(key[0]) == key[1])

    by_id = {flight.id: flight for flight in instance.flights}
    transfers = tuple(instance.transfers)
    alpha_keys = tuple(
        ("a", index, gate)
        for index, transfer in enumerate(transfers)
        for gate in by_id[transfer.origin].eligible_gates
    )
    beta_keys = tuple(
        ("b", index, gate)
        for index, transfer in enumerate(transfers)
        for gate in by_id[transfer.destination].eligible_gates
    )
    keys = alpha_keys + beta_keys
    multipliers: dict[MultiplierKey, int] = {}
    for kind, index, gate in keys:
        transfer = transfers[index]
        if kind == "a":
            other_gates = by_id[transfer.destination].eligible_gates
            average = sum(instance.gate_to_gate[gate][other] for other in other_gates) / len(other_gates)
        else:
            other_gates = by_id[transfer.origin].eligible_gates
            average = sum(instance.gate_to_gate[other][gate] for other in other_gates) / len(other_gates)
        multipliers[kind, index, gate] = int(round(transfer.passengers * average * multiplier_scale))

    nontransfer = {
        (flight.id, gate): multiplier_scale * (
            flight.departing_passengers * instance.terminal_to_gate[gate]
            + flight.arriving_passengers * instance.gate_to_terminal[gate]
        )
        for flight in instance.flights
        for gate in flight.eligible_gates
    }
    best_lower_scaled: int | None = None
    best_multipliers = dict(multipliers)
    best_coefficients = dict(nontransfer)
    best_sp2 = 0
    iterations = 0
    gurobi_time = 0.0
    lambda_value = 2.0
    no_improvement = 0
    insignificant = 0
    bundle = _ProximalBundle(keys, multiplier_scale) if update == "bundle" else None
    # Keep enough wall-clock margin to evaluate the last subproblem and emit a
    # complete incumbent/bound record before the outer benchmark guard fires.
    return_margin = (
        min(7.0, max(0.5, timeout * 0.12))
        if update == "bundle"
        else min(6.0, max(0.05, timeout * 0.10))
    )
    hard_deadline = started + max(0.05, timeout - min(1.0, 0.05 * timeout))

    while (
        iterations < max_iterations
        and perf_counter() - started < timeout - return_margin
    ):
        coefficients = dict(nontransfer)
        for kind, index, gate in keys:
            transfer = transfers[index]
            flight = transfer.origin if kind == "a" else transfer.destination
            coefficients[flight, gate] += multipliers[kind, index, gate]
        expression = gp.quicksum(
            coefficients[key] * variable for key, variable in x.items()
        )
        model.setObjective(expression, GRB.MINIMIZE)
        model.Params.TimeLimit = max(
            0.001, timeout - return_margin - (perf_counter() - started)
        )
        model.optimize()
        gurobi_time += model.Runtime
        if model.Status != GRB.OPTIMAL:
            break
        assignment = _decode(instance, x)
        primal = evaluator.evaluate(assignment).total
        if primal < best_upper:
            best_upper = primal
            best_assignment = assignment
            best_time = perf_counter() - started

        sp2_value = 0
        selected: dict[int, tuple[str, str]] = {}
        for index, transfer in enumerate(transfers):
            best = None
            for left in by_id[transfer.origin].eligible_gates:
                for right in by_id[transfer.destination].eligible_gates:
                    value = (
                        transfer.passengers
                        * instance.gate_to_gate[left][right]
                        * multiplier_scale
                        - multipliers["a", index, left]
                        - multipliers["b", index, right]
                    )
                    candidate = (value, left, right)
                    if best is None or candidate < best:
                        best = candidate
            assert best is not None
            sp2_value += best[0]
            selected[index] = (best[1], best[2])
        current_lower = int(round(model.ObjVal)) + sp2_value
        gradient: dict[MultiplierKey, int] = {}
        for kind, index, gate in keys:
            transfer = transfers[index]
            flight = transfer.origin if kind == "a" else transfer.destination
            chosen = selected[index][0 if kind == "a" else 1]
            gradient[kind, index, gate] = int(assignment[flight] == gate) - int(chosen == gate)
        improved = best_lower_scaled is None or current_lower > best_lower_scaled
        if improved:
            gain = inf if best_lower_scaled is None else current_lower - best_lower_scaled
            best_lower_scaled = current_lower
            best_multipliers = dict(multipliers)
            best_coefficients = coefficients
            best_sp2 = sp2_value
            no_improvement = 0
            insignificant = 0 if gain > 5 * multiplier_scale else insignificant + 1
        else:
            no_improvement += 1
            insignificant += 1
        iterations += 1
        certified = _ceil_div(best_lower_scaled, multiplier_scale)
        if best_upper < inf and certified >= best_upper:
            break
        norm = sum(value * value for value in gradient.values())
        if norm == 0 or insignificant >= 1000:
            break
        upper_scaled = int(best_upper * multiplier_scale)
        if update == "subgradient":
            step = lambda_value * max(0, upper_scaled - current_lower) / norm
            multipliers = {
                key: int(round(multipliers[key] + step * gradient[key]))
                for key in keys
            }
        else:
            remaining = timeout - return_margin - (perf_counter() - started)
            if remaining <= 0.5:
                break
            multipliers = bundle.propose(
                multipliers, current_lower, gradient, best_multipliers,
                upper_scaled, min(1.0, max(0.05, remaining)),
                threads=threads, seed=seed,
            )
        if no_improvement and no_improvement % 25 == 0:
            lambda_value *= 0.5

    elapsed = perf_counter() - started
    lagrangian_time = perf_counter() - lr_started
    lr_lower = (
        analytical_lower_bound
        if best_lower_scaled is None else _ceil_div(best_lower_scaled, multiplier_scale)
    )
    lower = max(analytical_lower_bound, lr_lower)
    upper = None if best_upper == inf else int(best_upper)
    if upper is not None:
        lower = min(lower, upper)
    status = "OPTIMUM" if upper is not None and lower >= upper else "TIME_LIMIT"

    fixed_zero: set[tuple[str, str]] = set()
    priorities: dict[tuple[str, str], int] = {}
    if best_lower_scaled is not None and upper is not None:
        for flight in instance.flights:
            if perf_counter() >= hard_deadline:
                break
            conditional_values = []
            for gate in flight.eligible_gates:
                sp1_relaxed = _terminal_relaxed_cost(
                    instance, best_coefficients, (flight.id, gate)
                )
                if sp1_relaxed is None:
                    fixed_zero.add((flight.id, gate))
                    continue
                conditional = sp1_relaxed + best_sp2
                conditional_values.append((conditional, gate))
                if conditional > upper * multiplier_scale:
                    fixed_zero.add((flight.id, gate))
            for rank, (_, gate) in enumerate(sorted(conditional_values, reverse=True)):
                if (flight.id, gate) not in fixed_zero:
                    priorities[flight.id, gate] = max(1, len(conditional_values) - rank)

    certificate_payload = {
        "scale": multiplier_scale,
        "lower_scaled": best_lower_scaled,
        "multipliers": sorted((list(key), value) for key, value in best_multipliers.items()),
    }
    certificate_hash = sha256(
        json.dumps(certificate_payload, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    objective = evaluator.evaluate(best_assignment) if best_assignment else None
    solution = MIPSolution(
        status=status,
        objective=objective,
        assignments=best_assignment,
        lower_bound=lower,
        upper_bound=upper,
        variables=model.NumVars,
        constraints=model.NumConstrs,
        time_to_best=best_time,
        time_to_proof=(elapsed if status == "OPTIMUM" else None),
        gurobi_time=gurobi_time,
        remote_optimum=instance.remote_limit,
        mip_gap=(0.0 if status == "OPTIMUM" else None),
        remote_lower_bound=instance.remote_limit,
        remote_upper_bound=instance.remote_limit,
        heuristic_method=heuristic_method,
        heuristic_time=heuristic_time,
        preprocess_time=heuristic_time,
        mip_formulation="okur25-lagrangian",
        conflict_form=conflict_form,
        clique_count=clique_count,
        lagrangian_bound=lr_lower,
        lagrangian_iterations=iterations,
        lagrangian_time=lagrangian_time,
        lagrangian_update=update,
        lagrangian_certificate_valid=(best_lower_scaled is not None),
        bound_certificate_hash=certificate_hash,
        fixing_count=len(fixed_zero),
        selected_route="okur25-lr",
    )
    return LagrangianRun(
        solution=solution,
        fixed_zero=frozenset(fixed_zero),
        branch_priorities=priorities,
        multipliers=best_multipliers,
    )


def solve_lr_exact_mip(
    instance: AGAPInstance,
    timeout: float = 60.0,
    threads: int = 1,
    seed: int = 1,
    update: str = "subgradient",
    conflict_form: str = "clique",
    primal_heuristic: str = "karsu23",
    lr_ratio: float = 0.25,
    heuristic_ratio: float = 0.10,
    direct_okur25_columns: int = 0,
    hybrid_min_columns: int = 0,
    hybrid_max_columns: int = 0,
) -> MIPSolution:
    """Fixed exact policy: primal heuristic, LR, then an exact MIP proof.

    ``direct_okur25_columns`` is a static routing rule.  When the estimated
    four-index model does not exceed this threshold, the policy gives the
    remaining budget directly to that formulation.  Otherwise it executes
    LR/fixing followed by the compact 2023 passenger-flow formulation.

    The optional ``hybrid_min_columns``/``hybrid_max_columns`` band routes
    instances outside the interval directly to the compact 2023 formulation.
    The decision uses only model size known before optimization.
    """

    if primal_heuristic not in {"karsu23", "sat-lns", "both"}:
        raise ValueError("primal_heuristic must be karsu23, sat-lns, or both")
    if not 0 <= heuristic_ratio < 1 or not 0 < lr_ratio < 1:
        raise ValueError("heuristic_ratio and lr_ratio must be fractions in [0,1)")
    if heuristic_ratio + lr_ratio >= 1:
        raise ValueError("heuristic_ratio + lr_ratio must leave time for exact MIP")
    if direct_okur25_columns < 0:
        raise ValueError("direct_okur25_columns must be non-negative")
    if hybrid_min_columns < 0 or hybrid_max_columns < 0:
        raise ValueError("hybrid column thresholds must be non-negative")
    if (hybrid_min_columns and hybrid_max_columns
            and hybrid_min_columns > hybrid_max_columns):
        raise ValueError("hybrid_min_columns must not exceed hybrid_max_columns")
    started = perf_counter()
    analytical = compute_bound_report(instance).walking_lb
    by_id = {flight.id: flight for flight in instance.flights}
    estimated_okur_columns = sum(
        len(by_id[transfer.origin].eligible_gates)
        * len(by_id[transfer.destination].eligible_gates)
        for transfer in instance.transfers
    ) + sum(len(flight.eligible_gates) for flight in instance.flights)

    outside_hybrid_band = (
        (hybrid_min_columns and estimated_okur_columns < hybrid_min_columns)
        or (hybrid_max_columns and estimated_okur_columns > hybrid_max_columns)
    )
    if outside_hybrid_band:
        direct = GurobiMIPModel(instance).solve(
            timeout=max(0.001, timeout - (perf_counter() - started)),
            threads=threads,
            seed=seed,
            flow_fixed=True,
            mip_focus=0,
            walking_lower_bound=analytical,
            formulation="passenger-flow",
            conflict_form=conflict_form,
        )
        return replace(direct, selected_route="static-karsu23-fc")

    warm_start = None
    sat_time = 0.0
    heuristic_time = 0.0
    warm_start_time = None
    warm_start_method = None
    heuristic_total = max(0.001, timeout * heuristic_ratio)
    if primal_heuristic in {"karsu23", "both"}:
        heuristic_budget = (
            heuristic_total if primal_heuristic == "karsu23"
            else heuristic_total / 2
        )
        heuristic = karsu23_restricted_heuristic(
            instance, heuristic_budget, threads, seed, conflict_form
        )
        heuristic_time = perf_counter() - started
        if heuristic is not None:
            warm_start = heuristic.assignments
            warm_start_time = heuristic_time
            warm_start_method = heuristic.method
    if primal_heuristic in {"sat-lns", "both"}:
        from .lns import SATLNSModel

        sat_budget = (
            heuristic_total if primal_heuristic == "sat-lns"
            else heuristic_total / 2
        )
        sat_started = perf_counter()
        sat = SATLNSModel(instance, seed=seed).solve(
            timeout=sat_budget, solver="cadical195", encoder="pb-amo-adder"
        )
        sat_time = perf_counter() - sat_started
        if sat.assignments:
            sat_value = sat.objective.total
            current_value = (
                inf if warm_start is None
                else MaxSATModel(instance).evaluate(warm_start).total
            )
            if sat_value < current_value:
                warm_start = sat.assignments
                warm_start_time = perf_counter() - started
                warm_start_method = "sat-lns"
        if sat.status == "OPTIMUM":
            return MIPSolution(
                status="OPTIMUM", objective=sat.objective,
                assignments=sat.assignments, lower_bound=sat.lower_bound,
                upper_bound=sat.upper_bound, variables=sat.variables,
                constraints=sat.base_clauses + sat.pb_clauses,
                time_to_best=sat.time_to_best, time_to_proof=sat.time_to_proof,
                gurobi_time=0.0, remote_optimum=instance.remote_limit,
                mip_gap=0.0, remote_lower_bound=instance.remote_limit,
                remote_upper_bound=instance.remote_limit, sat_time=sat_time,
                mip_formulation="sat-proof", conflict_form=conflict_form,
                selected_route="sat-lns-proof",
                termination_reason="SAT_PROOF",
            )

    if direct_okur25_columns and estimated_okur_columns <= direct_okur25_columns:
        remaining = timeout - (perf_counter() - started)
        direct = GurobiMIPModel(instance).solve(
            timeout=max(0.001, remaining),
            threads=threads,
            seed=seed,
            flow_fixed=True,
            warm_start=warm_start,
            mip_focus=0,
            walking_lower_bound=analytical,
            formulation="okur25",
            conflict_form=conflict_form,
        )
        return replace(
            direct,
            time_to_best=(
                warm_start_time
                if warm_start is not None and (
                    direct.objective is None
                    or MaxSATModel(instance).evaluate(warm_start).total
                    <= direct.objective.total
                )
                else (
                    None if direct.time_to_best is None
                    else perf_counter() - started - direct.gurobi_time
                    + direct.time_to_best
                )
            ),
            sat_time=sat_time,
            heuristic_method=warm_start_method,
            heuristic_time=heuristic_time,
            preprocess_time=direct.preprocess_time + heuristic_time + sat_time,
            selected_route="static-okur25-mip",
        )

    lr_budget = max(
        0.001,
        min(timeout * lr_ratio, timeout - (perf_counter() - started)),
    )
    lr = solve_okur25_lagrangian(
        instance,
        timeout=lr_budget,
        threads=threads,
        seed=seed,
        update=update,
        conflict_form=conflict_form,
        primal_heuristic=primal_heuristic,
        warm_start=warm_start,
        warm_start_time_to_best=warm_start_time,
        warm_start_method=warm_start_method,
        warm_start_heuristic_time=heuristic_time,
        analytical_lower_bound=analytical,
    )
    if lr.solution.status == "OPTIMUM":
        return replace(lr.solution, sat_time=sat_time, selected_route="lr-proof")
    remaining = timeout - (perf_counter() - started)
    if remaining <= 0.001:
        return replace(lr.solution, sat_time=sat_time, selected_route="lr-time-limit")
    mip_start_elapsed = perf_counter() - started
    mip = GurobiMIPModel(instance).solve(
        timeout=remaining,
        threads=threads,
        seed=seed,
        flow_fixed=True,
        warm_start=lr.solution.assignments or None,
        fixed_zero=set(lr.fixed_zero),
        mip_focus=3,
        walking_lower_bound=max(analytical, lr.solution.lower_bound or analytical),
        formulation="passenger-flow",
        conflict_form=conflict_form,
        branch_priorities=lr.branch_priorities,
    )
    lr_upper = lr.solution.upper_bound
    use_lr_incumbent = (
        lr_upper is not None
        and (mip.upper_bound is None or lr_upper < mip.upper_bound)
    )
    objective = lr.solution.objective if use_lr_incumbent else mip.objective
    assignments = lr.solution.assignments if use_lr_incumbent else mip.assignments
    upper = lr_upper if use_lr_incumbent else mip.upper_bound
    lower = max(
        value for value in (analytical, lr.solution.lower_bound, mip.lower_bound)
        if value is not None
    )
    if upper is not None:
        lower = min(lower, upper)
    status = "OPTIMUM" if upper is not None and lower >= upper else mip.status
    total_elapsed = perf_counter() - started
    return replace(
        mip,
        status=status,
        objective=objective,
        assignments=assignments,
        lower_bound=lower,
        upper_bound=upper,
        time_to_best=(
            lr.solution.time_to_best
            if use_lr_incumbent
            else (
                None if mip.time_to_best is None
                else mip_start_elapsed + mip.time_to_best
            )
        ),
        time_to_proof=(total_elapsed if status == "OPTIMUM" else None),
        sat_time=sat_time,
        heuristic_method=lr.solution.heuristic_method,
        heuristic_time=lr.solution.heuristic_time,
        preprocess_time=(
            mip.preprocess_time + lr.solution.heuristic_time
            + lr.solution.lagrangian_time + sat_time
        ),
        lagrangian_bound=lr.solution.lagrangian_bound,
        lagrangian_iterations=lr.solution.lagrangian_iterations,
        lagrangian_time=lr.solution.lagrangian_time,
        lagrangian_update=update,
        lagrangian_certificate_valid=lr.solution.lagrangian_certificate_valid,
        bound_certificate_hash=lr.solution.bound_certificate_hash,
        fixing_count=len(lr.fixed_zero),
        selected_route="lr-fixing-karsu23-mip",
    )
