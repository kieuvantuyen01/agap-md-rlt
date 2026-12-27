from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
import threading
from time import perf_counter
from typing import Iterator

from pysat.card import CardEnc, EncType
from pysat.examples.rc2 import RC2, RC2Stratified
from pysat.formula import IDPool, WCNF

from .bounds import _active_sets, _maximum_contact_matching
from .instance import AGAPInstance, Flight, assignments_locally_compatible, flights_overlap
from .objective import normalize_objective


@dataclass(frozen=True)
class ObjectiveBreakdown:
    transfer: int
    departure: int
    arrival: int
    total: int


@dataclass(frozen=True)
class Solution:
    status: str
    objective: ObjectiveBreakdown | None
    assignments: dict[str, str]
    variables: int
    hard_clauses: int
    soft_clauses: int
    lower_bound: int | None
    upper_bound: int | None
    bound_source: str
    time_to_best: float | None = None
    time_to_proof: float | None = None
    sat_time: float = 0.0
    heuristic_method: str | None = None

    def to_dict(self) -> dict:
        data = asdict(self)
        return data


class MaxSATModel:
    """Weighted MaxSAT encoding of walking-distance objective (12).

    Parameters
    ----------
    use_amo_timeslot:
        True  → I1b: AMO per maximal time-slot group Q_t (fewer clauses).
        False → baseline: pairwise (¬x_ik ∨ ¬x_jk) for every conflict pair.
    """

    def __init__(
        self,
        instance: AGAPInstance,
        *,
        use_amo_timeslot: bool = True,
        use_apron_lb: bool = True,
        use_symmetry: bool = False,
    ):
        self.instance = instance
        self.use_amo_timeslot = use_amo_timeslot
        self.use_apron_lb = use_apron_lb
        self.use_symmetry = use_symmetry
        self.vpool = IDPool()
        self.wcnf = WCNF()
        self._x: dict[tuple[str, str], int] = {}
        self._soft_weights: defaultdict[tuple[int, ...], int] = defaultdict(int)
        self._hard_clause_keys: set[tuple[int, ...]] = set()
        self._objective_offset = 0
        self._objective_gcd = 1
        self._built = False

    def x(self, flight: str, gate: str) -> int:
        key = (flight, gate)
        if key not in self._x:
            self._x[key] = self.vpool.id(f"x::{flight}::{gate}")
        return self._x[key]

    @staticmethod
    def _overlap(first: Flight, second: Flight, buffer: int) -> bool:
        return flights_overlap(first, second, buffer)

    def _add_soft(self, clause: list[int], weight: int) -> None:
        if weight <= 0:
            return
        # A disjunction is unchanged by literal order; aggregation preserves cost.
        key = tuple(sorted(set(clause)))
        self._soft_weights[key] += weight

    def _add_hard(self, clause: list[int]) -> None:
        """Append one hard clause, dropping duplicates created by clique AMOs."""

        key = tuple(sorted(set(clause)))
        if key not in self._hard_clause_keys:
            self._hard_clause_keys.add(key)
            self.wcnf.append(list(key))

    def _extend_hard(self, clauses: list[list[int]]) -> None:
        for clause in clauses:
            self._add_hard(clause)

    def assignment_pair_feasible(
        self,
        flight_1: Flight,
        gate_1: str,
        flight_2: Flight,
        gate_2: str,
    ) -> bool:
        """Cheap, safe local test used to avoid impossible transfer variables."""

        return assignments_locally_compatible(
            self.instance, flight_1, gate_1, flight_2, gate_2
        )

    def build(self) -> WCNF:
        if self._built:
            return self.wcnf

        flights = self.instance.flights
        unlimited = {g.id for g in self.instance.gates if g.unlimited}

        # Exactly one eligible position for every aircraft.
        for flight in flights:
            literals = [self.x(flight.id, gate) for gate in flight.eligible_gates]
            encoded = CardEnc.equals(
                lits=literals,
                bound=1,
                vpool=self.vpool,
                encoding=EncType.seqcounter,
            )
            self._extend_hard(encoded.clauses)

        # Overlapping aircraft cannot use the same capacity-one gate.
        # I1b: AMO per maximal time-slot group Q_t  vs  baseline pairwise.
        if self.use_amo_timeslot:
            self._add_amo_timeslot(flights, unlimited)
        else:
            self._add_pairwise(flights, unlimited)

        # Optional spatial/shadow conflicts between two concrete assignments.
        eligible = {f.id: set(f.eligible_gates) for f in flights}
        for pair in self.instance.forbidden_pairs:
            if pair.gate_1 in eligible[pair.flight_1] and pair.gate_2 in eligible[pair.flight_2]:
                self._add_hard(
                    [
                        -self.x(pair.flight_1, pair.gate_1),
                        -self.x(pair.flight_2, pair.gate_2),
                    ]
                )

        # Karsu fixes R=R*. The generalized profile may use an upper bound R<=B.
        if self.instance.remote_limit is not None:
            remote_literals = [
                self.x(flight.id, gate)
                for flight in flights
                for gate in flight.eligible_gates
                if gate in self.instance.remote_gates
            ]
            cardinality = (
                CardEnc.equals
                if self.instance.profile == "karsu2021"
                else CardEnc.atmost
            )
            encoded = cardinality(
                lits=remote_literals,
                bound=self.instance.remote_limit,
                vpool=self.vpool,
                encoding=EncType.seqcounter,
            )
            self._extend_hard(encoded.clauses)

            if self.instance.profile == "karsu2021":
                from .bounds import compute_karsu_terminal_remote_optima

                terminal_limits = compute_karsu_terminal_remote_optima(self.instance)
                for terminal, limit in terminal_limits.items():
                    terminal_remote = [
                        self.x(flight.id, gate)
                        for flight in flights
                        if str(flight.terminal) == terminal
                        for gate in flight.eligible_gates
                        if gate in self.instance.remote_gates
                    ]
                    terminal_encoding = CardEnc.equals(
                        lits=terminal_remote,
                        bound=limit,
                        vpool=self.vpool,
                        encoding=EncType.seqcounter,
                    )
                    self._extend_hard(terminal_encoding.clauses)

        # I2b: cardinality lower-bound constraints for apron assignments.
        # For each maximal active group Q_t, the bipartite matching gives delta_t =
        # |Q_t| - nu_t flights that cannot reach any contact gate.  Adding
        #   sum_{i in Q_t} r_i >= delta_t
        # as a hard clause tightens the formula without changing its solutions.
        if self.use_apron_lb and self.instance.remote_gates:
            self._add_apron_lb_constraints(flights)

        if self.use_symmetry:
            self._add_safe_gate_symmetry(flights)

        normalized = normalize_objective(self.instance)
        self._objective_offset = normalized.offset
        self._objective_gcd = normalized.coefficient_gcd
        for flight, gate, residual in normalized.flight_residuals:
            self._add_soft(
                [-self.x(flight, gate)], residual // self._objective_gcd
            )
        for transfer in normalized.transfers:
            for gate_1, gate_2, residual in transfer.residuals:
                self._add_soft(
                    [
                        -self.x(transfer.origin, gate_1),
                        -self.x(transfer.destination, gate_2),
                    ],
                    residual // self._objective_gcd,
                )

        for clause, weight in self._soft_weights.items():
            self.wcnf.append(list(clause), weight=weight)

        self._built = True
        return self.wcnf

    # ------------------------------------------------------------------
    # I1b helpers
    # ------------------------------------------------------------------

    def _add_pairwise(self, flights: list[Flight], unlimited: set[str]) -> None:
        """Baseline: one binary clause (¬x_ik ∨ ¬x_jk) per conflict pair."""
        for index, first in enumerate(flights):
            for second in flights[index + 1:]:
                if not self._overlap(first, second, self.instance.buffer):
                    continue
                common = set(first.eligible_gates) & set(second.eligible_gates)
                for gate in common - unlimited:
                    self._add_hard([-self.x(first.id, gate),
                                    -self.x(second.id, gate)])

    def _timeslot_groups(self, flights: list[Flight]) -> Iterator[frozenset[str]]:
        """Yield every *maximal* group Q_t of flights simultaneously at the airport.

        Q_t = {i : a_i <= t < d_i + buffer}.  We only need to check breakpoints
        (arrival / departure+buffer times) because Q_t is constant between two
        consecutive breakpoints.  A group is *maximal* if it is not a subset of
        any other group — redundant AMOs are dropped.
        """
        buf = self.instance.buffer
        # Collect all distinct breakpoints from arrivals and adjusted departures.
        breakpoints: list[int] = sorted(
            {t for f in flights for t in (f.arrival, f.departure + buf)}
        )

        seen: set[frozenset[str]] = set()
        groups: list[frozenset[str]] = []

        for t in breakpoints:
            # Q_t: flights present at time t (half-open interval [a_i, d_i+b))
            group = frozenset(
                f.id for f in flights if f.arrival <= t < f.departure + buf
            )
            if len(group) < 2 or group in seen:
                continue
            seen.add(group)
            groups.append(group)

        # Keep only maximal groups (not a subset of any larger group).
        maximal = [
            g for g in groups
            if not any(g < other for other in groups)
        ]
        yield from maximal

    def _add_amo_timeslot(self, flights: list[Flight], unlimited: set[str]) -> None:
        """I1b: one AMO per (maximal Q_t group, gate) instead of pairwise clauses.

        For each maximal group and each fixed gate k, the AMO encodes:
            sum_{i in Q_t, k in C_i} x_ik <= 1
        which subsumes all pairwise (¬x_ik ∨ ¬x_jk) for i,j in that group.
        """
        flight_by_id = {f.id: f for f in flights}
        fixed_gates = {g.id for g in self.instance.gates} - unlimited

        for group in self._timeslot_groups(flights):
            group_flights = [flight_by_id[fid] for fid in group]
            for gate in fixed_gates:
                lits = [
                    self.x(f.id, gate)
                    for f in group_flights
                    if gate in set(f.eligible_gates)
                ]
                if len(lits) < 2:
                    continue  # nothing to constrain
                # AMO: at most one of these literals can be true.
                # Pairwise is compact for very small cliques.  Sequential AMO
                # prevents quadratic growth on dense time slices.
                encoding = EncType.pairwise if len(lits) <= 5 else EncType.seqcounter
                encoded = CardEnc.atmost(
                    lits=lits, bound=1, vpool=self.vpool, encoding=encoding
                )
                self._extend_hard(encoded.clauses)


    def _add_apron_lb_constraints(self, flights: list[Flight]) -> None:
        """I2b: cardinality lower-bound on apron literals for each active group Q_t.

        For every maximal active group Q_t:
          1. nu_t  = maximum bipartite matching (Q_t <-> contact gates).
          2. delta_t = |Q_t| - nu_t  (flights that must go to apron).
          3. If delta_t > 0, add hard clause:
               sum_{i in Q_t}  x_{i, apron}  >=  delta_t
        """
        remote_set = set(self.instance.remote_gates)

        for active in _active_sets(self.instance):
            nu = _maximum_contact_matching(active, self.instance)
            delta = len(active) - nu
            if delta <= 0:
                continue

            # Sum every eligible remote assignment.  Exactly-one assignment per
            # flight means this still counts each remote flight once, including
            # generalized instances with more than one remote position.
            apron_lits: list[int] = []
            for flight in active:
                apron_lits.extend(
                    self.x(flight.id, gate)
                    for gate in flight.eligible_gates
                    if gate in remote_set
                )

            if len(apron_lits) < delta:
                continue  # degenerate; bounds module handles this separately

            # atleast delta of apron_lits must be True.
            encoded = CardEnc.atleast(
                lits=apron_lits,
                bound=delta,
                vpool=self.vpool,
                encoding=EncType.seqcounter,
            )
            self._extend_hard(encoded.clauses)

    def _equivalent_fixed_gate_classes(self) -> list[list[str]]:
        """Find gate classes invariant under a global exchange of labels."""

        if self.instance.forbidden_pairs:
            return []
        fixed = [gate for gate in self.instance.gates if not gate.unlimited]

        def equivalent(first: str, second: str) -> bool:
            gate_by_id = {gate.id: gate for gate in fixed}
            if gate_by_id[first].terminal != gate_by_id[second].terminal:
                return False
            if (
                self.instance.terminal_to_gate[first]
                != self.instance.terminal_to_gate[second]
                or self.instance.gate_to_terminal[first]
                != self.instance.gate_to_terminal[second]
            ):
                return False
            for flight in self.instance.flights:
                if ((first in flight.eligible_gates)
                        != (second in flight.eligible_gates)):
                    return False
            others = set(self.instance.gate_ids) - {first, second}
            if any(
                self.instance.gate_to_gate[first][other]
                != self.instance.gate_to_gate[second][other]
                or self.instance.gate_to_gate[other][first]
                != self.instance.gate_to_gate[other][second]
                for other in others
            ):
                return False
            return (
                self.instance.gate_to_gate[first][first]
                == self.instance.gate_to_gate[second][second]
                and self.instance.gate_to_gate[first][second]
                == self.instance.gate_to_gate[second][first]
            )

        classes: list[list[str]] = []
        unused = {gate.id for gate in fixed}
        while unused:
            first = min(unused)
            group = sorted(
                gate for gate in unused if equivalent(first, gate)
            )
            for gate in group:
                unused.remove(gate)
            if len(group) > 1:
                classes.append(group)
        return classes

    def _add_safe_gate_symmetry(self, flights: list[Flight]) -> None:
        """Value precedence for rigorously interchangeable fixed gates."""

        ordered_flights = sorted(flights, key=lambda flight: (
            flight.arrival, flight.departure, flight.id
        ))
        for group in self._equivalent_fixed_gate_classes():
            for earlier_gate, later_gate in zip(group, group[1:]):
                previous: list[int] = []
                for flight in ordered_flights:
                    if later_gate in flight.eligible_gates:
                        self._add_hard([
                            -self.x(flight.id, later_gate), *previous
                        ])
                    if earlier_gate in flight.eligible_gates:
                        previous.append(self.x(flight.id, earlier_gate))

    def export_wcnf(self, path: str | Path) -> None:
        formula = self.build()
        top = sum(formula.wght) + 1
        lines = [
            "c AGAP objective (12): transfer + departure + arrival walking distance",
            f"p wcnf {formula.nv} {len(formula.hard) + len(formula.soft)} {top}",
        ]
        lines.extend(
            f"{top} {' '.join(map(str, clause))} 0" for clause in formula.hard
        )
        lines.extend(
            f"{weight} {' '.join(map(str, clause))} 0"
            for clause, weight in zip(formula.soft, formula.wght)
        )
        Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")

    def evaluate(self, assignments: dict[str, str]) -> ObjectiveBreakdown:
        flight_by_id = {f.id: f for f in self.instance.flights}
        departure = sum(
            flight.departing_passengers
            * self.instance.terminal_to_gate[assignments[flight.id]]
            for flight in self.instance.flights
        )
        arrival = sum(
            flight.arriving_passengers
            * self.instance.gate_to_terminal[assignments[flight.id]]
            for flight in self.instance.flights
        )
        transfer_cost = sum(
            transfer.passengers
            * self.instance.gate_to_gate[assignments[transfer.origin]][
                assignments[transfer.destination]
            ]
            for transfer in self.instance.transfers
            if transfer.origin in flight_by_id and transfer.destination in flight_by_id
        )
        return ObjectiveBreakdown(
            transfer=transfer_cost,
            departure=departure,
            arrival=arrival,
            total=transfer_cost + departure + arrival,
        )

    def decode_assignments(self, model: list[int]) -> dict[str, str]:
        positive = {literal for literal in model if literal > 0}
        assignments: dict[str, str] = {}
        for flight in self.instance.flights:
            selected = [
                gate
                for gate in flight.eligible_gates
                if self.x(flight.id, gate) in positive
            ]
            if len(selected) != 1:
                raise RuntimeError(f"invalid model for flight {flight.id}: {selected}")
            assignments[flight.id] = selected[0]
        return assignments

    def solve(
        self,
        solver: str = "g3",
        engine: str = "rc2",
        timeout: float | None = None,
    ) -> Solution:
        if engine not in {"rc2", "stratified"}:
            raise ValueError("engine must be 'rc2' or 'stratified'")
        started = perf_counter()
        incumbent = None
        if self.instance.profile == "karsu2021":
            # Local import avoids the model/heuristic module cycle.
            from .heuristics import karsu_upper_bound

            incumbent = karsu_upper_bound(self.instance)
        self.build()
        rc2_class = RC2 if engine == "rc2" else RC2Stratified
        interrupted = threading.Event()
        with rc2_class(self.wcnf, solver=solver) as rc2:
            timer = None
            if timeout is not None:
                remaining = max(0.0, timeout - (perf_counter() - started))

                def interrupt() -> None:
                    interrupted.set()
                    rc2.oracle.interrupt()

                timer = threading.Timer(remaining, interrupt)
                timer.daemon = True
                timer.start()
            try:
                model = rc2.compute(expect_interrupt=timeout is not None)
            finally:
                if timer is not None:
                    timer.cancel()
                try:
                    rc2.oracle.clear_interrupt()
                except AttributeError:
                    pass
            elapsed = perf_counter() - started
            if interrupted.is_set():
                lower = self._objective_offset + self._objective_gcd * int(rc2.cost)
                objective = None if incumbent is None else incumbent.objective
                assignments = {} if incumbent is None else incumbent.assignments
                upper = None if objective is None else objective.total
                if upper is not None:
                    lower = min(lower, upper)
                return Solution(
                    status="TIME_LIMIT",
                    objective=objective,
                    assignments=assignments,
                    variables=self.wcnf.nv,
                    hard_clauses=len(self.wcnf.hard),
                    soft_clauses=len(self.wcnf.soft),
                    lower_bound=lower,
                    upper_bound=upper,
                    bound_source="RC2 internal core-guided bounds",
                    time_to_best=(None if incumbent is None else incumbent.elapsed),
                    time_to_proof=None,
                    sat_time=elapsed,
                    heuristic_method=(None if incumbent is None else incumbent.method),
                )
            if model is None:
                return Solution(
                    status="UNSAT",
                    objective=None,
                    assignments={},
                    variables=self.wcnf.nv,
                    hard_clauses=len(self.wcnf.hard),
                    soft_clauses=len(self.wcnf.soft),
                    lower_bound=None,
                    upper_bound=None,
                    bound_source="RC2 internal core-guided bounds",
                    time_to_best=None,
                    time_to_proof=elapsed,
                    sat_time=elapsed,
                )
            assignments = self.decode_assignments(model)
            objective = self.evaluate(assignments)
            encoded_cost = self._objective_offset + self._objective_gcd * rc2.cost
            if objective.total != encoded_cost:
                raise RuntimeError(
                    f"objective mismatch: formula (12)={objective.total}, "
                    f"MaxSAT={encoded_cost}"
                )
            return Solution(
                status="OPTIMUM",
                objective=objective,
                assignments=assignments,
                variables=self.wcnf.nv,
                hard_clauses=len(self.wcnf.hard),
                soft_clauses=len(self.wcnf.soft),
                lower_bound=objective.total,
                upper_bound=objective.total,
                bound_source="RC2 internal core-guided bounds",
                time_to_best=elapsed,
                time_to_proof=elapsed,
                sat_time=elapsed,
            )
