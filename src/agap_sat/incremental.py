from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import threading
from time import perf_counter
from typing import Iterable

from pysat.card import CardEnc, EncType
from pysat.solvers import Solver

from .bounds import BoundReport, compute_bound_report
from .instance import AGAPInstance
from .model import MaxSATModel, ObjectiveBreakdown
from .objective import normalize_objective


class _EncodingTimeout(RuntimeError):
    pass


def _check_encoding_deadline(deadline: float | None) -> None:
    if deadline is not None and perf_counter() >= deadline:
        raise _EncodingTimeout


def _solve_limited(
    solver: Solver, assumptions: list[int], seconds: float | None
) -> bool | None:
    if seconds is None:
        return solver.solve(assumptions=assumptions)
    if seconds <= 0:
        return None
    # PySAT's CaDiCaL wrapper supports conflict budgets but not asynchronous
    # interrupt().  Use short budgeted calls so learned clauses remain in the
    # same solver while checking the wall clock between calls.
    if solver.solver.__class__.__name__.startswith("Cadical"):
        deadline = perf_counter() + seconds
        while perf_counter() < deadline:
            solver.conf_budget(1_000)
            result = solver.solve_limited(assumptions=assumptions)
            if result is not None:
                return result
        return None
    timer = threading.Timer(seconds, solver.interrupt)
    timer.daemon = True
    timer.start()
    try:
        return solver.solve_limited(
            assumptions=assumptions, expect_interrupt=True
        )
    finally:
        timer.cancel()
        solver.clear_interrupt()


@dataclass(frozen=True)
class BoundAttempt:
    bound: int
    satisfiable: bool
    objective: int | None
    elapsed: float = 0.0
    timed_out: bool = False


@dataclass(frozen=True)
class IncrementalSolution:
    status: str
    objective: ObjectiveBreakdown | None
    assignments: dict[str, str]
    search: str
    encoder: str
    initial_lower_bound: int | None
    initial_upper_bound: int | None
    lower_bound: int | None
    upper_bound: int | None
    solve_calls: int
    attempts: tuple[BoundAttempt, ...]
    variables: int
    base_clauses: int
    pb_clauses: int
    bound_components: dict[str, int | float | None]
    time_to_best: float | None = None
    time_to_proof: float | None = None
    heuristic_method: str | None = None
    heuristic_time: float = 0.0
    preprocess_time: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


class _WeightedBDDEncoder:
    """Fixed-bound BDD encoding of ``sum(w_i x_i) <= bound``.

    This encoder is intentionally used only by the non-incremental baseline. A
    new BDD is never appended to a long-lived solver.
    """

    def __init__(
        self, vpool, literals: list[int], weights: list[int], tag: str,
        deadline: float | None = None,
    ):
        self.vpool = vpool
        self.literals = literals
        self.weights = weights
        self.tag = tag
        self.suffix_sum = [0] * (len(weights) + 1)
        for index in range(len(weights) - 1, -1, -1):
            self.suffix_sum[index] = self.suffix_sum[index + 1] + weights[index]
        self.memo: dict[tuple[int, int], int | bool] = {}
        self.pending: list[tuple[int, int]] = []
        self.clauses: list[list[int]] = []
        self.deadline = deadline

    @staticmethod
    def _append_implication(
        clauses: list[list[int]], prefix: list[int], child: int | bool
    ) -> None:
        if child is True:
            return
        if child is False:
            clauses.append(prefix)
        else:
            clauses.append([*prefix, child])

    def _state_ref(self, index: int, remaining: int) -> int | bool:
        if remaining < 0:
            return False
        if index == len(self.literals) or remaining >= self.suffix_sum[index]:
            return True
        key = (index, remaining)
        if key in self.memo:
            return self.memo[key]
        node = self.vpool.id(f"pb::{self.tag}::{index}::{remaining}")
        self.memo[key] = node
        self.pending.append(key)
        return node

    def encode(self, bound: int) -> list[list[int]]:
        root = self._state_ref(0, bound)
        if root is True:
            return []
        if root is False:
            return [[]]
        cursor = 0
        while cursor < len(self.pending):
            # Large weighted BDDs can create millions of states.  Check the
            # wall clock frequently enough that encoding itself respects the
            # experiment timeout even under memory pressure.
            if cursor % 64 == 0:
                _check_encoding_deadline(self.deadline)
            index, remaining = self.pending[cursor]
            cursor += 1
            node = self.memo[(index, remaining)]
            assert isinstance(node, int)
            variable = self.literals[index]
            high = self._state_ref(
                index + 1, remaining - self.weights[index]
            )
            low = self._state_ref(index + 1, remaining)
            self._append_implication(self.clauses, [-node, -variable], high)
            self._append_implication(self.clauses, [-node, variable], low)
        return [*self.clauses, [root]]


class _ReusableTotalizerEncoder:
    """One generalized-totalizer network shared by all objective bounds.

    ``groups`` contain literals known to be at-most-one. With one literal per
    group this is a standard GTE. Keeping an entire EO/AMO group as one leaf is
    the PB(AMO) variant: impossible sums inside a group are never generated.
    Root outputs mean "the sum is at least this reachable value" after adding
    monotonicity clauses. Thus a bound is selected by one negative assumption.
    """

    def __init__(
        self,
        vpool,
        groups: list[list[tuple[int, int]]],
        cap: int,
        tag: str,
        deadline: float | None = None,
    ):
        self.vpool = vpool
        self.groups = groups
        self.cap = max(0, cap)
        self.overflow = self.cap + 1
        self.tag = tag
        self.deadline = deadline
        self.clauses: list[list[int]] = []
        self._node_count = 0
        leaves = []
        for index, group in enumerate(groups):
            if index % 128 == 0:
                _check_encoding_deadline(self.deadline)
            leaves.append(self._leaf(group, index))
        self.outputs = self._build_balanced(leaves)
        ordered = sorted(self.outputs)
        for low, high in zip(ordered, ordered[1:]):
            self.clauses.append([-self.outputs[high], self.outputs[low]])

    def _new(self, label: str) -> int:
        self._node_count += 1
        return self.vpool.id(f"gte::{self.tag}::{self._node_count}::{label}")

    def _bucket(self, value: int) -> int:
        return min(value, self.overflow)

    def _leaf(
        self, group: list[tuple[int, int]], group_index: int
    ) -> dict[int, int]:
        by_weight: defaultdict[int, list[int]] = defaultdict(list)
        for literal, weight in group:
            if weight > 0:
                by_weight[self._bucket(weight)].append(literal)
        outputs: dict[int, int] = {}
        for weight, literals in sorted(by_weight.items()):
            if len(literals) == 1:
                outputs[weight] = literals[0]
                continue
            output = self._new(f"leaf::{group_index}::{weight}")
            outputs[weight] = output
            for literal in literals:
                self.clauses.append([-literal, output])
        return outputs

    def _build_balanced(self, nodes: list[dict[int, int]]) -> dict[int, int]:
        if not nodes:
            return {}
        current = nodes
        level = 0
        while len(current) > 1:
            _check_encoding_deadline(self.deadline)
            merged: list[dict[int, int]] = []
            for index in range(0, len(current), 2):
                if index + 1 == len(current):
                    merged.append(current[index])
                else:
                    merged.append(
                        self._merge(current[index], current[index + 1], level)
                    )
            current = merged
            level += 1
        return current[0]

    def _merge(
        self, left: dict[int, int], right: dict[int, int], level: int
    ) -> dict[int, int]:
        sums = {self._bucket(value) for value in left}
        sums.update(self._bucket(value) for value in right)
        sums.update(
            self._bucket(a + b) for a in left for b in right
        )
        parent = {
            value: self._new(f"merge::{level}::{value}")
            for value in sorted(sums)
        }
        for value, literal in left.items():
            self.clauses.append([-literal, parent[self._bucket(value)]])
        for value, literal in right.items():
            self.clauses.append([-literal, parent[self._bucket(value)]])
        for left_value, left_literal in left.items():
            for right_value, right_literal in right.items():
                target = parent[self._bucket(left_value + right_value)]
                self.clauses.append([-left_literal, -right_literal, target])
        return parent

    def assumption_for(self, bound: int) -> int | None:
        for value in sorted(self.outputs):
            if value > bound:
                return -self.outputs[value]
        return None


class _ReusableMDDEncoder:
    """MDD over AMO groups, shared by all bounds up to ``cap``.

    A layer represents the exact reachable partial sums after one more AMO
    group.  The value ``cap + 1`` is the overflow bucket.  Forward transition
    clauses force the node for the sum selected by the input assignment; a
    bound is chosen by assuming all final nodes above it to false.
    """

    def __init__(
        self,
        vpool,
        groups: list[list[tuple[int, int]]],
        cap: int,
        tag: str,
        deadline: float | None = None,
    ):
        self.vpool = vpool
        self.cap = max(0, cap)
        self.overflow = self.cap + 1
        self.tag = tag
        self.deadline = deadline
        self.clauses: list[list[int]] = []
        self.counter = 0
        initial = self._new("layer::0::sum::0")
        self.clauses.append([initial])
        states = {0: initial}

        for group_index, group in enumerate(groups, 1):
            if group_index % 32 == 0:
                _check_encoding_deadline(self.deadline)
            choices = [(literal, min(weight, self.overflow))
                       for literal, weight in group if weight > 0]
            reachable = {
                min(value + weight, self.overflow)
                for value in states
                for _, weight in choices
            }
            reachable.update(states)
            next_states = {
                value: self._new(f"layer::{group_index}::sum::{value}")
                for value in sorted(reachable)
            }
            literals = [literal for literal, _ in choices]
            for value, state in states.items():
                # No positive-cost literal in the group is selected.
                self.clauses.append(
                    [-state, *literals, next_states[value]]
                )
                for literal, weight in choices:
                    target = min(value + weight, self.overflow)
                    self.clauses.append(
                        [-state, -literal, next_states[target]]
                    )
            states = next_states
        self.outputs = states

    def _new(self, label: str) -> int:
        self.counter += 1
        return self.vpool.id(f"mdd::{self.tag}::{self.counter}::{label}")

    def assumptions_for(self, bound: int) -> list[int]:
        if bound < 0:
            return [-self.outputs[min(self.outputs)]]
        return [
            -literal for value, literal in self.outputs.items()
            if value > bound
        ]


class _ReusableBinaryAdderEncoder:
    """Reusable weighted-sum circuit with bound bits supplied as assumptions.

    The PB(AMO) mode first turns every AMO group into one binary cost vector,
    so a group is added once rather than once per alternative.
    """

    def __init__(
        self,
        vpool,
        groups: list[list[tuple[int, int]]],
        tag: str,
        deadline: float | None = None,
    ):
        self.vpool = vpool
        self.tag = tag
        self.deadline = deadline
        self.clauses: list[list[int]] = []
        self.counter = 0
        maximum = sum(max((weight for _, weight in group), default=0)
                      for group in groups)
        self.width = max(1, maximum.bit_length())
        self.false = self._new("false")
        self.true = self._new("true")
        self.clauses.extend([[-self.false], [self.true]])
        accumulator = [self.false] * self.width
        for group_index, group in enumerate(groups):
            if group_index % 64 == 0:
                _check_encoding_deadline(self.deadline)
            vector = self._group_vector(group, group_index)
            accumulator = self._add(accumulator, vector, group_index)
        self.sum_bits = accumulator
        self.bound_bits = [self._new(f"bound::{bit}") for bit in range(self.width)]
        equal = self.true
        greater = self.false
        for bit in range(self.width - 1, -1, -1):
            different = self._xor(
                self.sum_bits[bit], self.bound_bits[bit], f"cmp-xor::{bit}"
            )
            equal_and_sum = self._and(
                equal, self.sum_bits[bit], f"cmp-eq-sum::{bit}"
            )
            greater_here = self._and(
                equal_and_sum, -self.bound_bits[bit], f"cmp-gt-here::{bit}"
            )
            greater = self._or(greater, greater_here, f"cmp-gt::{bit}")
            equal = self._and(equal, -different, f"cmp-eq::{bit}")
        self.clauses.append([-greater])

    def _new(self, label: str) -> int:
        self.counter += 1
        return self.vpool.id(f"adder::{self.tag}::{self.counter}::{label}")

    def _and(self, left: int, right: int, label: str) -> int:
        output = self._new(label)
        self.clauses.extend([
            [-left, -right, output], [left, -output], [right, -output]
        ])
        return output

    def _or(self, left: int, right: int, label: str) -> int:
        output = self._new(label)
        self.clauses.extend([
            [left, right, -output], [-left, output], [-right, output]
        ])
        return output

    def _xor(self, left: int, right: int, label: str) -> int:
        output = self._new(label)
        self.clauses.extend([
            [-left, -right, -output], [left, right, -output],
            [left, -right, output], [-left, right, output],
        ])
        return output

    def _majority(self, first: int, second: int, third: int, label: str) -> int:
        output = self._new(label)
        self.clauses.extend([
            [-first, -second, output], [-first, -third, output],
            [-second, -third, output], [first, second, -output],
            [first, third, -output], [second, third, -output],
        ])
        return output

    def _group_vector(
        self, group: list[tuple[int, int]], group_index: int
    ) -> list[int]:
        vector: list[int] = []
        for bit in range(self.width):
            literals = [
                literal for literal, weight in group if (weight >> bit) & 1
            ]
            if not literals:
                vector.append(self.false)
            elif len(literals) == 1:
                vector.append(literals[0])
            else:
                output = self._new(f"group::{group_index}::{bit}")
                for literal in literals:
                    self.clauses.append([-literal, output])
                self.clauses.append([-output, *literals])
                vector.append(output)
        return vector

    def _add(
        self, left: list[int], right: list[int], group_index: int
    ) -> list[int]:
        result: list[int] = []
        carry = self.false
        for bit, (first, second) in enumerate(zip(left, right)):
            partial = self._xor(first, second, f"sum-a::{group_index}::{bit}")
            result.append(
                self._xor(partial, carry, f"sum-b::{group_index}::{bit}")
            )
            carry = self._majority(
                first, second, carry, f"carry::{group_index}::{bit}"
            )
        return result

    def assumptions_for(self, bound: int) -> list[int]:
        if bound < 0:
            return [self.false]
        maximum_encoded = (1 << self.width) - 1
        value = min(bound, maximum_encoded)
        return [
            variable if (value >> bit) & 1 else -variable
            for bit, variable in enumerate(self.bound_bits)
        ]


class _SATObjectiveModel(MaxSATModel):
    """Shared hard model and normalized objective for SAT optimizers."""

    def __init__(
        self,
        instance: AGAPInstance,
        *,
        include_lp_bound: bool = False,
        use_symmetry: bool = False,
        use_preprocess: bool = True,
    ):
        super().__init__(
            instance,
            use_amo_timeslot=use_preprocess,
            use_apron_lb=use_preprocess,
            use_symmetry=use_symmetry,
        )
        self.include_lp_bound = include_lp_bound
        self._objective_weights: defaultdict[int, int] = defaultdict(int)
        self._objective_groups: list[list[int]] = []
        self._objective_offset = 0
        self._objective_gcd = 1
        self._base_clauses: list[list[int]] = []
        self._objective_built = False
        self.bound_report: BoundReport | None = None
        self._heuristic_result = None
        self._heuristic_prepared = False
        self.lp_fixed_zero: set[tuple[str, str]] = set()

    def _prepare_heuristic(self) -> None:
        if self._heuristic_prepared:
            return
        from .heuristics import karsu_upper_bound

        heuristic = karsu_upper_bound(self.instance)
        self._heuristic_result = heuristic
        self._heuristic_prepared = True
        self._heuristic_method = None if heuristic is None else heuristic.method
        self._heuristic_time = 0.0 if heuristic is None else heuristic.elapsed

    def _add_weight(self, literal: int, weight: int) -> None:
        if weight > 0:
            self._objective_weights[literal] += weight

    def _transfer_level(self, transfer_index: int, residual: int) -> int:
        return self.vpool.id(f"cost-level::{transfer_index}::{residual}")

    def build_sat_objective(self) -> None:
        if self._objective_built:
            return
        formula = super().build()
        self._base_clauses = [list(clause) for clause in formula.hard]
        normalized = normalize_objective(self.instance)
        self._objective_offset = normalized.offset
        self._objective_gcd = normalized.coefficient_gcd
        self._objective_weights.clear()
        self._objective_groups.clear()

        flight_groups: defaultdict[str, list[int]] = defaultdict(list)
        for flight, gate, residual in normalized.flight_residuals:
            literal = self.x(flight, gate)
            self._add_weight(literal, residual)
            flight_groups[flight].append(literal)
        self._objective_groups.extend(
            group for group in flight_groups.values() if group
        )

        for transfer in normalized.transfers:
            by_residual: defaultdict[int, list[tuple[str, str]]] = defaultdict(list)
            for gate_1, gate_2, residual in transfer.all_residuals:
                by_residual[residual].append((gate_1, gate_2))
            levels: list[int] = []
            positive_group: list[int] = []
            for residual, pairs in sorted(by_residual.items()):
                level = self._transfer_level(transfer.index, residual)
                levels.append(level)
                if residual > 0:
                    self._add_weight(level, residual)
                    positive_group.append(level)
                # Exactly one gate pair is selected.  Its implication fixes
                # the corresponding distance level; AMO below prevents any
                # other level from being set spuriously.
                for gate_1, gate_2 in pairs:
                    x_origin = self.x(transfer.origin, gate_1)
                    x_destination = self.x(transfer.destination, gate_2)
                    self._base_clauses.append(
                        [-x_origin, -x_destination, level]
                    )
            if len(levels) > 1:
                encoded = CardEnc.atmost(
                    lits=levels,
                    bound=1,
                    vpool=self.vpool,
                    encoding=EncType.seqcounter,
                )
                self._base_clauses.extend(encoded.clauses)
            if positive_group:
                self._objective_groups.append(positive_group)

        lp_fixed_zero: set[tuple[str, str]] = set()
        incumbent_upper = (
            None if self._heuristic_result is None
            else self._heuristic_result.objective.total
        )
        self.bound_report = compute_bound_report(
            self.instance,
            include_lp=self.include_lp_bound,
            incumbent_upper_bound=incumbent_upper,
            lp_fixed_zero=lp_fixed_zero,
        )
        for flight, gate in sorted(lp_fixed_zero):
            self._base_clauses.append([-self.x(flight, gate)])
        self.lp_fixed_zero = lp_fixed_zero
        if self.bound_report.walking_independent_lb != self._objective_offset:
            raise RuntimeError(
                "independent walking bound does not match normalized objective offset"
            )
        self._objective_built = True

    def _scaled_objective(self) -> tuple[list[int], list[int]]:
        ordered = sorted(
            self._objective_weights.items(), key=lambda item: (-item[1], item[0])
        )
        return (
            [literal for literal, _ in ordered],
            [weight // self._objective_gcd for _, weight in ordered],
        )

    def _scaled_groups(self, grouped: bool) -> list[list[tuple[int, int]]]:
        if not grouped:
            return [
                [(literal, weight // self._objective_gcd)]
                for literal, weight in sorted(self._objective_weights.items())
            ]
        result: list[list[tuple[int, int]]] = []
        seen: set[int] = set()
        for group in self._objective_groups:
            values = []
            for literal in group:
                if literal in self._objective_weights:
                    values.append(
                        (literal, self._objective_weights[literal] // self._objective_gcd)
                    )
                    seen.add(literal)
            if values:
                result.append(values)
        for literal, weight in self._objective_weights.items():
            if literal not in seen:
                result.append([(literal, weight // self._objective_gcd)])
        return result

    def _residual_cost(self, model: Iterable[int]) -> int:
        positive = {literal for literal in model if literal > 0}
        return sum(
            weight for literal, weight in self._objective_weights.items()
            if literal in positive
        )

    def _decode_checked(
        self, model: list[int], bound: int | None = None
    ) -> tuple[dict[str, str], ObjectiveBreakdown]:
        assignments = self.decode_assignments(model)
        objective = self.evaluate(assignments)
        encoded = self._objective_offset + self._residual_cost(model)
        if encoded != objective.total:
            raise RuntimeError(
                f"objective mismatch: formula (12)={objective.total}, PB={encoded}"
            )
        if bound is not None and objective.total > bound:
            raise RuntimeError(f"PB encoding accepted cost {objective.total} > {bound}")
        return assignments, objective

    def _initial_bounds(self, objective: ObjectiveBreakdown) -> tuple[int, int]:
        assert self.bound_report is not None
        lower_units = max(
            0,
            (
                self.bound_report.walking_lb
                - self._objective_offset
                + self._objective_gcd
                - 1
            ) // self._objective_gcd,
        )
        upper_units, remainder = divmod(
            objective.total - self._objective_offset, self._objective_gcd
        )
        if remainder:
            raise RuntimeError("objective is not aligned with coefficient GCD")
        if lower_units > upper_units:
            raise RuntimeError("walking lower bound exceeds feasible upper bound")
        return lower_units, upper_units

    def _unscale(self, units: int) -> int:
        return self._objective_offset + self._objective_gcd * units

    def _initial_model(
        self, sat: Solver, remaining: float | None
    ) -> tuple[bool | None, list[int] | None]:
        self._prepare_heuristic()
        heuristic = self._heuristic_result
        assumptions = []
        if heuristic is not None:
            assumptions = [
                self.x(flight.id, heuristic.assignments[flight.id])
                for flight in self.instance.flights
            ]
        result = _solve_limited(sat, assumptions, remaining)
        if result is True:
            return result, sat.get_model()
        if assumptions and result is False:
            raise RuntimeError("Karsu upper-bound heuristic produced an invalid model")
        return result, None


def _next_bound(search: str, lower: int, upper: int) -> int:
    if search == "linear":
        return upper - 1
    if search == "adaptive" and upper - lower <= 8:
        return upper - 1
    return (lower + upper - 1) // 2


class IncrementalSATModel(_SATObjectiveModel):
    """Optimize W with one reusable GTE or PB(AMO) totalizer network."""

    def solve(
        self,
        solver: str = "g3",
        search: str = "adaptive",
        encoder: str = "pb-amo-adder",
        timeout: float | None = None,
    ) -> IncrementalSolution:
        if search not in {"binary", "linear", "adaptive"}:
            raise ValueError("search must be 'binary', 'linear', or 'adaptive'")
        if encoder not in {"gte", "pb-amo-mdd", "pb-amo-adder"}:
            raise ValueError(
                "incremental encoder must be 'gte', 'pb-amo-mdd', or "
                "'pb-amo-adder'; "
                "use nonincremental for fixed-bound BDD"
            )
        started = perf_counter()
        deadline = None if timeout is None else started + timeout
        self._prepare_heuristic()
        self.build_sat_objective()
        preprocess_time = perf_counter() - started
        assert self.bound_report is not None
        attempts: list[BoundAttempt] = []
        solve_calls = 0
        pb_clauses = 0

        with Solver(name=solver, bootstrap_with=self._base_clauses) as sat:
            solve_calls += 1
            first, initial_model = self._initial_model(
                sat, None if deadline is None else deadline - perf_counter()
            )
            if first is not True:
                heuristic = self._heuristic_result
                if first is None and heuristic is not None:
                    return IncrementalSolution(
                        "TIME_LIMIT", heuristic.objective,
                        heuristic.assignments, search, encoder,
                        self.bound_report.walking_lb,
                        heuristic.objective.total,
                        self.bound_report.walking_lb,
                        heuristic.objective.total,
                        solve_calls, (), self.vpool.top,
                        len(self._base_clauses), 0,
                        self.bound_report.to_dict(),
                        heuristic.elapsed, None,
                        self._heuristic_method, self._heuristic_time,
                        preprocess_time,
                    )
                return IncrementalSolution(
                    "TIME_LIMIT" if first is None else "UNSAT",
                    None, {}, search, encoder, None, None, None, None,
                    solve_calls, (), self.vpool.top, len(self._base_clauses), 0,
                    self.bound_report.to_dict(), None, perf_counter() - started,
                )
            assert initial_model is not None
            best_model = initial_model
            best_assignments, best_objective = self._decode_checked(best_model)
            time_to_best = perf_counter() - started
            lower_units, upper_units = self._initial_bounds(best_objective)
            initial_lower = self._unscale(lower_units)
            initial_upper = self._unscale(upper_units)

            if lower_units < upper_units:
                groups = self._scaled_groups(grouped=encoder != "gte")
                try:
                    if encoder == "pb-amo-adder":
                        network = _ReusableBinaryAdderEncoder(
                            self.vpool, groups, tag=encoder, deadline=deadline
                        )
                    elif encoder == "pb-amo-mdd":
                        network = _ReusableMDDEncoder(
                            self.vpool, groups, cap=upper_units - 1,
                            tag=encoder, deadline=deadline,
                        )
                    else:
                        network = _ReusableTotalizerEncoder(
                            self.vpool, groups, cap=upper_units - 1,
                            tag=encoder, deadline=deadline,
                        )
                except _EncodingTimeout:
                    elapsed = perf_counter() - started
                    return IncrementalSolution(
                        "TIME_LIMIT", best_objective, best_assignments,
                        search, encoder, initial_lower, initial_upper,
                        self._unscale(lower_units), self._unscale(upper_units),
                        solve_calls, tuple(attempts), self.vpool.top,
                        len(self._base_clauses), 0,
                        self.bound_report.to_dict(), time_to_best, None,
                        getattr(self, "_heuristic_method", None),
                        getattr(self, "_heuristic_time", 0.0),
                        preprocess_time,
                    )
                sat.append_formula(network.clauses)
                pb_clauses = len(network.clauses)

                while lower_units < upper_units:
                    bound_units = _next_bound(search, lower_units, upper_units)
                    bound = self._unscale(bound_units)
                    if isinstance(
                        network, (_ReusableBinaryAdderEncoder, _ReusableMDDEncoder)
                    ):
                        assumptions = network.assumptions_for(bound_units)
                    else:
                        assumption = network.assumption_for(bound_units)
                        if assumption is None:
                            raise RuntimeError("reusable PB network has no threshold output")
                        assumptions = [assumption]
                    call_started = perf_counter()
                    solve_calls += 1
                    satisfiable = _solve_limited(
                        sat,
                        assumptions,
                        None if deadline is None else deadline - perf_counter(),
                    )
                    elapsed = perf_counter() - call_started
                    if satisfiable is None:
                        attempts.append(
                            BoundAttempt(bound, False, None, elapsed, timed_out=True)
                        )
                        break
                    if not satisfiable:
                        attempts.append(BoundAttempt(bound, False, None, elapsed))
                        lower_units = bound_units + 1
                        continue
                    candidate_model = sat.get_model()
                    assignments, objective = self._decode_checked(candidate_model, bound)
                    attempts.append(
                        BoundAttempt(bound, True, objective.total, elapsed)
                    )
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

        elapsed = perf_counter() - started
        optimal = lower_units == upper_units
        return IncrementalSolution(
            "OPTIMUM" if optimal else "TIME_LIMIT",
            best_objective, best_assignments, search, encoder,
            initial_lower, initial_upper, self._unscale(lower_units),
            self._unscale(upper_units), solve_calls, tuple(attempts),
            self.vpool.top, len(self._base_clauses), pb_clauses,
            self.bound_report.to_dict(), time_to_best,
            elapsed if optimal else None,
            getattr(self, "_heuristic_method", None),
            getattr(self, "_heuristic_time", 0.0),
            preprocess_time,
        )


class NonIncrementalSATModel(_SATObjectiveModel):
    """Clean-solver baseline: rebuild the selected PB encoding at every bound."""

    def solve(
        self,
        solver: str = "g3",
        search: str = "adaptive",
        encoder: str = "bdd",
        timeout: float | None = None,
    ) -> IncrementalSolution:
        if search not in {"binary", "linear", "adaptive"}:
            raise ValueError("search must be 'binary', 'linear', or 'adaptive'")
        if encoder not in {"bdd", "gte", "pb-amo-mdd", "pb-amo-adder"}:
            raise ValueError(
                "encoder must be 'bdd', 'gte', 'pb-amo-mdd', or 'pb-amo-adder'"
            )
        started = perf_counter()
        deadline = None if timeout is None else started + timeout
        self._prepare_heuristic()
        self.build_sat_objective()
        preprocess_time = perf_counter() - started
        assert self.bound_report is not None
        attempts: list[BoundAttempt] = []
        solve_calls = 1
        total_pb_clauses = 0

        with Solver(name=solver, bootstrap_with=self._base_clauses) as sat:
            first, initial_model = self._initial_model(
                sat, None if deadline is None else deadline - perf_counter()
            )
            if first is not True:
                heuristic = self._heuristic_result
                if first is None and heuristic is not None:
                    return IncrementalSolution(
                        "TIME_LIMIT", heuristic.objective,
                        heuristic.assignments, search, encoder,
                        self.bound_report.walking_lb,
                        heuristic.objective.total,
                        self.bound_report.walking_lb,
                        heuristic.objective.total,
                        solve_calls, (), self.vpool.top,
                        len(self._base_clauses), 0,
                        self.bound_report.to_dict(),
                        heuristic.elapsed, None,
                        self._heuristic_method, self._heuristic_time,
                        preprocess_time,
                    )
                return IncrementalSolution(
                    "TIME_LIMIT" if first is None else "UNSAT",
                    None, {}, search, encoder, None, None, None, None,
                    solve_calls, (), self.vpool.top, len(self._base_clauses), 0,
                    self.bound_report.to_dict(), None, perf_counter() - started,
                )
            assert initial_model is not None
            best_model = initial_model
        best_assignments, best_objective = self._decode_checked(best_model)
        time_to_best = perf_counter() - started
        lower_units, upper_units = self._initial_bounds(best_objective)
        initial_lower = self._unscale(lower_units)
        initial_upper = self._unscale(upper_units)
        literals, weights = self._scaled_objective()

        iteration = 0
        while lower_units < upper_units:
            iteration += 1
            bound_units = _next_bound(search, lower_units, upper_units)
            bound = self._unscale(bound_units)
            if encoder == "bdd":
                try:
                    pb_clauses = _WeightedBDDEncoder(
                        self.vpool, literals, weights, f"noninc::{iteration}",
                        deadline=deadline,
                    ).encode(bound_units)
                except _EncodingTimeout:
                    attempts.append(BoundAttempt(
                        bound, False, None,
                        perf_counter() - started, timed_out=True,
                    ))
                    break
                assumptions: list[int] = []
            else:
                groups = self._scaled_groups(grouped=encoder != "gte")
                try:
                    if encoder == "pb-amo-adder":
                        network = _ReusableBinaryAdderEncoder(
                            self.vpool, groups, tag=f"noninc::{iteration}",
                            deadline=deadline,
                        )
                        assumptions = network.assumptions_for(bound_units)
                    elif encoder == "pb-amo-mdd":
                        network = _ReusableMDDEncoder(
                            self.vpool, groups, cap=bound_units,
                            tag=f"noninc::{iteration}", deadline=deadline,
                        )
                        assumptions = network.assumptions_for(bound_units)
                    else:
                        network = _ReusableTotalizerEncoder(
                            self.vpool, groups, cap=bound_units,
                            tag=f"noninc::{iteration}", deadline=deadline,
                        )
                        threshold = network.assumption_for(bound_units)
                        assumptions = [] if threshold is None else [threshold]
                except _EncodingTimeout:
                    attempts.append(BoundAttempt(
                        bound, False, None,
                        perf_counter() - started, timed_out=True,
                    ))
                    break
                pb_clauses = network.clauses
            total_pb_clauses += len(pb_clauses)
            call_started = perf_counter()
            solve_calls += 1
            with Solver(
                name=solver, bootstrap_with=[*self._base_clauses, *pb_clauses]
            ) as sat:
                satisfiable = _solve_limited(
                    sat,
                    assumptions,
                    None if deadline is None else deadline - perf_counter(),
                )
                elapsed = perf_counter() - call_started
                if satisfiable is True:
                    candidate_model = sat.get_model()
                else:
                    candidate_model = None
            if satisfiable is None:
                attempts.append(
                    BoundAttempt(bound, False, None, elapsed, timed_out=True)
                )
                break
            if candidate_model is None:
                attempts.append(BoundAttempt(bound, False, None, elapsed))
                lower_units = bound_units + 1
                continue
            assignments, objective = self._decode_checked(candidate_model, bound)
            attempts.append(BoundAttempt(bound, True, objective.total, elapsed))
            candidate_units, remainder = divmod(
                objective.total - self._objective_offset, self._objective_gcd
            )
            if remainder:
                raise RuntimeError("objective is not aligned with coefficient GCD")
            if candidate_units < upper_units:
                upper_units = candidate_units
                best_model = candidate_model
                best_assignments = assignments
                best_objective = objective
                time_to_best = perf_counter() - started

        elapsed = perf_counter() - started
        optimal = lower_units == upper_units
        return IncrementalSolution(
            "OPTIMUM" if optimal else "TIME_LIMIT",
            best_objective, best_assignments, search, encoder,
            initial_lower, initial_upper, self._unscale(lower_units),
            self._unscale(upper_units), solve_calls, tuple(attempts),
            self.vpool.top, len(self._base_clauses), total_pb_clauses,
            self.bound_report.to_dict(), time_to_best,
            elapsed if optimal else None,
            getattr(self, "_heuristic_method", None),
            getattr(self, "_heuristic_time", 0.0),
            preprocess_time,
        )
