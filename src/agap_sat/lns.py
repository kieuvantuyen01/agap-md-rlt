from __future__ import annotations

import random
from math import gcd
from time import perf_counter

from pysat.formula import IDPool
from pysat.solvers import Solver

from .incremental import (
    BoundAttempt,
    IncrementalSolution,
    _ReusableBinaryAdderEncoder,
    _ReusableMDDEncoder,
    _ReusableTotalizerEncoder,
    _SATObjectiveModel,
    _EncodingTimeout,
    _solve_limited,
)
from .instance import AGAPInstance
from .objective import normalize_objective

class SATLNSModel(_SATObjectiveModel):
    """Anytime SAT large-neighborhood search with a global PB improvement bound."""

    def __init__(
        self,
        instance: AGAPInstance,
        seed: int = 1,
        *,
        include_lp_bound: bool = False,
        use_symmetry: bool = False,
        use_preprocess: bool = True,
    ):
        super().__init__(
            instance,
            include_lp_bound=include_lp_bound,
            use_symmetry=use_symmetry,
            use_preprocess=use_preprocess,
        )
        self.seed = seed

    def _local_objective_groups(
        self,
        free: set[str],
        incumbent: dict[str, str],
    ) -> tuple[int, int, list[list[tuple[int, int]]]]:
        """Formula (I4c): fold fixed-neighbor transfer costs into free flights."""

        by_id = {flight.id: flight for flight in self.instance.flights}
        free_costs: dict[str, dict[str, int]] = {}
        offset = 0
        groups: list[list[tuple[int, int]]] = []
        weights: list[int] = []

        for flight in self.instance.flights:
            if flight.id in free:
                free_costs[flight.id] = {
                    gate: (
                        flight.departing_passengers
                        * self.instance.terminal_to_gate[gate]
                        + flight.arriving_passengers
                        * self.instance.gate_to_terminal[gate]
                    )
                    for gate in flight.eligible_gates
                }
            else:
                gate = incumbent[flight.id]
                offset += (
                    flight.departing_passengers
                    * self.instance.terminal_to_gate[gate]
                    + flight.arriving_passengers
                    * self.instance.gate_to_terminal[gate]
                )

        normalized = normalize_objective(self.instance)
        for transfer, item in zip(self.instance.transfers, normalized.transfers):
            origin_free = transfer.origin in free
            destination_free = transfer.destination in free
            if not origin_free and not destination_free:
                offset += transfer.passengers * self.instance.gate_to_gate[
                    incumbent[transfer.origin]
                ][incumbent[transfer.destination]]
            elif origin_free and not destination_free:
                fixed_gate = incumbent[transfer.destination]
                for gate in by_id[transfer.origin].eligible_gates:
                    free_costs[transfer.origin][gate] += (
                        transfer.passengers
                        * self.instance.gate_to_gate[gate][fixed_gate]
                    )
            elif destination_free and not origin_free:
                fixed_gate = incumbent[transfer.origin]
                for gate in by_id[transfer.destination].eligible_gates:
                    free_costs[transfer.destination][gate] += (
                        transfer.passengers
                        * self.instance.gate_to_gate[fixed_gate][gate]
                    )
            else:
                if not item.all_residuals:
                    continue
                gate_1, gate_2, residual = item.all_residuals[0]
                offset += (
                    transfer.passengers
                    * self.instance.gate_to_gate[gate_1][gate_2]
                    - residual
                )
                level_group = []
                for value in sorted({
                    value for _, _, value in item.all_residuals if value > 0
                }):
                    literal = self._transfer_level(item.index, value)
                    level_group.append((literal, value))
                    weights.append(value)
                if level_group:
                    groups.append(level_group)

        for flight_id, costs in free_costs.items():
            minimum = min(costs.values())
            offset += minimum
            group = []
            for gate, cost in costs.items():
                residual = cost - minimum
                if residual > 0:
                    group.append((self.x(flight_id, gate), residual))
                    weights.append(residual)
            if group:
                groups.append(group)

        common = 1
        if weights:
            common = weights[0]
            for weight in weights[1:]:
                common = gcd(common, weight)
        scaled = [
            [(literal, weight // common) for literal, weight in group]
            for group in groups
        ]
        return offset, common, scaled

    def _flight_scores(self, assignments: dict[str, str]) -> dict[str, int]:
        scores = {flight.id: 0 for flight in self.instance.flights}
        by_id = {flight.id: flight for flight in self.instance.flights}
        for flight in self.instance.flights:
            gate = assignments[flight.id]
            scores[flight.id] += (
                flight.departing_passengers
                * self.instance.terminal_to_gate[gate]
                + flight.arriving_passengers
                * self.instance.gate_to_terminal[gate]
            )
        for transfer in self.instance.transfers:
            value = transfer.passengers * self.instance.gate_to_gate[
                assignments[transfer.origin]
            ][assignments[transfer.destination]]
            scores[transfer.origin] += value
            scores[transfer.destination] += value
        for index, first in enumerate(self.instance.flights):
            for second in self.instance.flights[index + 1:]:
                if self._overlap(first, second, self.instance.buffer):
                    scores[first.id] += 1
                    scores[second.id] += 1
        return scores

    def _neighborhood(
        self,
        assignments: dict[str, str],
        fraction: float,
        iteration: int,
        rng: random.Random,
    ) -> set[str]:
        flights = list(self.instance.flight_ids)
        if fraction >= 1:
            return set(flights)
        count = max(2, min(len(flights), round(len(flights) * fraction)))
        scores = self._flight_scores(assignments)
        jitter = {flight: rng.random() for flight in flights}
        ordered = sorted(flights, key=lambda f: (-scores[f], jitter[f]))
        elite = max(1, count // 3)
        chosen = ordered[:elite]
        adjacency = {flight: set() for flight in flights}
        for transfer in self.instance.transfers:
            adjacency[transfer.origin].add(transfer.destination)
            adjacency[transfer.destination].add(transfer.origin)
        for left_index, left in enumerate(self.instance.flights):
            for right in self.instance.flights[left_index + 1:]:
                if self._overlap(left, right, self.instance.buffer):
                    adjacency[left.id].add(right.id)
                    adjacency[right.id].add(left.id)
        frontier = list(chosen)
        chosen_set = set(chosen)
        while frontier and len(chosen) < count:
            source = frontier.pop(0)
            neighbors = sorted(
                adjacency[source] - chosen_set,
                key=lambda item: (-scores[item], jitter[item]),
            )
            for neighbor in neighbors:
                chosen.append(neighbor)
                chosen_set.add(neighbor)
                frontier.append(neighbor)
                if len(chosen) == count:
                    break
        remainder = [flight for flight in ordered if flight not in chosen_set]
        rng.shuffle(remainder)
        if remainder:
            shift = iteration % len(remainder)
            remainder = remainder[shift:] + remainder[:shift]
        chosen.extend(remainder[: max(0, count - len(chosen))])
        return set(chosen)

    def solve(
        self,
        solver: str = "g3",
        timeout: float = 60.0,
        encoder: str = "pb-amo-adder",
        neighborhood_fractions: tuple[float, ...] = (0.10, 0.20, 0.40, 1.0),
        max_iterations: int = 10_000,
        early_stop_after: float | None = None,
    ) -> IncrementalSolution:
        if timeout <= 0:
            raise ValueError("timeout must be positive")
        if encoder not in {"gte", "pb-amo-mdd", "pb-amo-adder"}:
            raise ValueError(
                "SAT-LNS encoder must be 'gte', 'pb-amo-mdd', or 'pb-amo-adder'"
            )
        if not neighborhood_fractions or any(
            value <= 0 or value > 1 for value in neighborhood_fractions
        ):
            raise ValueError("neighborhood fractions must be in (0, 1]")

        started = perf_counter()
        deadline = started + timeout
        rng = random.Random(self.seed)
        self._prepare_heuristic()
        self.build_sat_objective()
        preprocess_time = perf_counter() - started
        assert self.bound_report is not None
        attempts: list[BoundAttempt] = []
        solve_calls = 1
        peak_pb_clauses = 0
        peak_variables = self.vpool.top

        with Solver(name=solver, bootstrap_with=self._base_clauses) as sat:
            feasible, initial_model = self._initial_model(
                sat, max(0.0, deadline - perf_counter())
            )
            if feasible is not True:
                status = "TIME_LIMIT" if feasible is None else "UNSAT"
                heuristic = self._heuristic_result
                if feasible is None and heuristic is not None:
                    return IncrementalSolution(
                        status, heuristic.objective, heuristic.assignments,
                        "lns", encoder, self.bound_report.walking_lb,
                        heuristic.objective.total,
                        self.bound_report.walking_lb,
                        heuristic.objective.total,
                        solve_calls, (), self.vpool.top,
                        len(self._base_clauses), 0,
                        self.bound_report.to_dict(), heuristic.elapsed, None,
                        self._heuristic_method, self._heuristic_time,
                        preprocess_time,
                    )
                return IncrementalSolution(
                    status, None, {}, "lns", encoder, None, None, None, None,
                    solve_calls, (), self.vpool.top, len(self._base_clauses), 0,
                    self.bound_report.to_dict(), None, None,
                    self._heuristic_method, self._heuristic_time,
                    preprocess_time,
                )
            assert initial_model is not None
            best_model = initial_model
            best_assignments, best_objective = self._decode_checked(best_model)
            time_to_best = perf_counter() - started
            lower_units, upper_units = self._initial_bounds(best_objective)
            initial_lower = self._unscale(lower_units)
            initial_upper = self._unscale(upper_units)
            if lower_units == upper_units:
                return IncrementalSolution(
                    "OPTIMUM", best_objective, best_assignments, "lns", encoder,
                    initial_lower, initial_upper, initial_lower, initial_upper,
                    solve_calls, (), self.vpool.top, len(self._base_clauses), 0,
                    self.bound_report.to_dict(), time_to_best,
                    perf_counter() - started,
                    self._heuristic_method, self._heuristic_time,
                    preprocess_time,
                )

        proved = False
        last_improvement = perf_counter()
        fraction_index = 0
        failures_at_fraction = 0
        rounds_per_fraction = 3

        for iteration in range(max_iterations):
            remaining = deadline - perf_counter()
            if remaining <= 0:
                break
            if (
                early_stop_after is not None
                and perf_counter() - last_improvement >= early_stop_after
            ):
                break
            fraction = neighborhood_fractions[fraction_index]
            free = self._neighborhood(
                best_assignments, fraction, iteration, rng
            )
            target = self._unscale(upper_units) - 1
            local_offset, local_gcd, groups = self._local_objective_groups(
                free, best_assignments
            )
            local_bound = (target - local_offset) // local_gcd
            if local_bound < 0:
                attempts.append(BoundAttempt(target, False, None, 0.0))
                fraction_index = min(
                    fraction_index + 1, len(neighborhood_fractions) - 1
                )
                continue
            # The local objective changes when the fixed neighborhood changes.
            # Keeping every old network in one incremental solver causes
            # unbounded growth without reusable semantics.  Reuse the hard
            # model, but solve each neighborhood with a fresh local PB network.
            local_vpool = IDPool(start_from=self.vpool.top + 1)
            try:
                tag = f"lns::{encoder}"
                if encoder == "pb-amo-adder":
                    network = _ReusableBinaryAdderEncoder(
                        local_vpool, groups, tag=tag, deadline=deadline
                    )
                elif encoder == "pb-amo-mdd":
                    network = _ReusableMDDEncoder(
                        local_vpool, groups, cap=local_bound,
                        tag=tag, deadline=deadline,
                    )
                else:
                    network = _ReusableTotalizerEncoder(
                        local_vpool, groups, cap=local_bound,
                        tag=tag, deadline=deadline,
                    )
            except _EncodingTimeout:
                break
            peak_pb_clauses = max(peak_pb_clauses, len(network.clauses))
            peak_variables = max(peak_variables, local_vpool.top)
            if isinstance(
                network, (_ReusableBinaryAdderEncoder, _ReusableMDDEncoder)
            ):
                threshold_assumptions = network.assumptions_for(local_bound)
            else:
                threshold = network.assumption_for(local_bound)
                threshold_assumptions = (
                    [] if threshold is None else [threshold]
                )
            locks = [
                self.x(flight.id, best_assignments[flight.id])
                for flight in self.instance.flights
                if flight.id not in free
            ]
            call_budget = (
                remaining
                if fraction >= 1.0
                else min(remaining, max(0.05, min(3.0, timeout / 20.0)))
            )
            call_started = perf_counter()
            solve_calls += 1
            with Solver(
                name=solver,
                bootstrap_with=[*self._base_clauses, *network.clauses],
            ) as local_sat:
                satisfiable = _solve_limited(
                    local_sat,
                    [*threshold_assumptions, *locks],
                    call_budget,
                )
                candidate_model = (
                    local_sat.get_model() if satisfiable is True else None
                )
            elapsed = perf_counter() - call_started
            bound = target
            if satisfiable is None:
                attempts.append(
                    BoundAttempt(bound, False, None, elapsed, timed_out=True)
                )
                if fraction >= 1.0:
                    break
                failures_at_fraction += 1
                if failures_at_fraction >= rounds_per_fraction:
                    fraction_index = min(
                        fraction_index + 1, len(neighborhood_fractions) - 1
                    )
                    failures_at_fraction = 0
                continue
            if not satisfiable:
                attempts.append(BoundAttempt(bound, False, None, elapsed))
                if fraction >= 1.0:
                    lower_units = upper_units
                    proved = True
                    break
                failures_at_fraction += 1
                if failures_at_fraction >= rounds_per_fraction:
                    fraction_index = min(
                        fraction_index + 1, len(neighborhood_fractions) - 1
                    )
                    failures_at_fraction = 0
                continue
            assert candidate_model is not None
            assignments, objective = self._decode_checked(candidate_model, bound)
            attempts.append(BoundAttempt(bound, True, objective.total, elapsed))
            candidate_units, remainder = divmod(
                objective.total - self._objective_offset,
                self._objective_gcd,
            )
            if remainder:
                raise RuntimeError("objective is not aligned with coefficient GCD")
            if candidate_units < upper_units:
                upper_units = candidate_units
                best_model = candidate_model
                best_assignments = assignments
                best_objective = objective
                time_to_best = perf_counter() - started
                last_improvement = perf_counter()
                fraction_index = 0
                failures_at_fraction = 0
                if lower_units == upper_units:
                    proved = True
                    break

        elapsed = perf_counter() - started
        status = "OPTIMUM" if proved else (
            "TIME_LIMIT" if elapsed >= timeout else "FEASIBLE"
        )
        return IncrementalSolution(
            status, best_objective, best_assignments, "lns", encoder,
            initial_lower, initial_upper, self._unscale(lower_units),
            self._unscale(upper_units), solve_calls, tuple(attempts),
            peak_variables, len(self._base_clauses), peak_pb_clauses,
            self.bound_report.to_dict(), time_to_best,
            elapsed if proved else None,
            getattr(self, "_heuristic_method", None),
            getattr(self, "_heuristic_time", 0.0),
            preprocess_time,
        )
