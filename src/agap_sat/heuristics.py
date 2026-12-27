from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

from .bounds import compute_karsu_terminal_remote_optima
from .instance import AGAPInstance, Flight, flights_overlap
from .model import MaxSATModel, ObjectiveBreakdown


@dataclass(frozen=True)
class HeuristicResult:
    assignments: dict[str, str]
    objective: ObjectiveBreakdown
    method: str
    elapsed: float
    time_to_best: float | None = None


def _longest_path_for_gate(
    flights: list[Flight], transfer: dict[frozenset[str], int]
) -> list[Flight]:
    """Karsu's gate-wise longest path with weights nt_i + p_ij."""

    ordered = sorted(flights, key=lambda f: (f.departure, f.arrival, f.id))
    value: list[int] = []
    predecessor: list[int | None] = []
    for right, flight in enumerate(ordered):
        nontransfer = flight.departing_passengers + flight.arriving_passengers
        best = nontransfer
        parent = None
        for left in range(right):
            previous = ordered[left]
            if previous.departure > flight.arrival:
                continue
            candidate = (
                value[left]
                + nontransfer
                + transfer.get(frozenset((previous.id, flight.id)), 0)
            )
            if candidate > best:
                best = candidate
                parent = left
        value.append(best)
        predecessor.append(parent)
    if not ordered:
        return []
    cursor = max(range(len(ordered)), key=lambda index: (value[index], -index))
    path = []
    while cursor is not None:
        path.append(ordered[cursor])
        cursor = predecessor[cursor]
    path.reverse()
    return path


def _paper_schedule(instance: AGAPInstance) -> dict[str, str]:
    transfer: dict[frozenset[str], int] = {}
    for item in instance.transfers:
        key = frozenset((item.origin, item.destination))
        transfer[key] = transfer.get(key, 0) + item.passengers
    remote = set(instance.remote_gates)
    assignment: dict[str, str] = {}
    terminals = sorted({str(flight.terminal) for flight in instance.flights})
    for terminal in terminals:
        remaining = [
            flight for flight in instance.flights
            if str(flight.terminal) == terminal
        ]
        gates = sorted(
            (
                gate.id for gate in instance.gates
                if gate.id not in remote and str(gate.terminal) == terminal
            ),
            key=lambda gate: (instance.terminal_to_gate[gate], gate),
        )
        for gate in gates:
            eligible = [flight for flight in remaining if gate in flight.eligible_gates]
            selected = _longest_path_for_gate(eligible, transfer)
            for flight in selected:
                assignment[flight.id] = gate
            selected_ids = {flight.id for flight in selected}
            remaining = [flight for flight in remaining if flight.id not in selected_ids]
        for flight in remaining:
            apron = next(
                gate for gate in flight.eligible_gates if gate in remote
            )
            assignment[flight.id] = apron
    return assignment


def _maximum_cardinality_schedule(instance: AGAPInstance) -> dict[str, str]:
    """Exact maximum-cardinality interval schedule used to repair apron count."""

    remote = set(instance.remote_gates)
    assignment: dict[str, str] = {}
    terminals = sorted({str(flight.terminal) for flight in instance.flights})
    for terminal in terminals:
        gates = sorted(
            (
                gate.id for gate in instance.gates
                if gate.id not in remote and str(gate.terminal) == terminal
            ),
            key=lambda gate: (instance.terminal_to_gate[gate], gate),
        )
        releases = {gate: -1 for gate in gates}
        flights = sorted(
            (f for f in instance.flights if str(f.terminal) == terminal),
            key=lambda flight: (flight.departure, flight.arrival, flight.id),
        )
        for flight in flights:
            available = [
                gate for gate in gates
                if gate in flight.eligible_gates and releases[gate] <= flight.arrival
            ]
            if available:
                gate = min(
                    available,
                    key=lambda item: (
                        -(releases[item]),
                        flight.departing_passengers * instance.terminal_to_gate[item]
                        + flight.arriving_passengers * instance.gate_to_terminal[item],
                        item,
                    ),
                )
                assignment[flight.id] = gate
                releases[gate] = flight.departure
            else:
                assignment[flight.id] = next(
                    gate for gate in flight.eligible_gates if gate in remote
                )
    return assignment


def _is_feasible(instance: AGAPInstance, assignment: dict[str, str]) -> bool:
    if set(assignment) != set(instance.flight_ids):
        return False
    by_id = {flight.id: flight for flight in instance.flights}
    unlimited = {gate.id for gate in instance.gates if gate.unlimited}
    for flight in instance.flights:
        if assignment[flight.id] not in flight.eligible_gates:
            return False
    for index, first in enumerate(instance.flights):
        for second in instance.flights[index + 1:]:
            gate = assignment[first.id]
            if (
                gate == assignment[second.id]
                and gate not in unlimited
                and flights_overlap(first, second, instance.buffer)
            ):
                return False
    for pair in instance.forbidden_pairs:
        if (
            assignment[pair.flight_1] == pair.gate_1
            and assignment[pair.flight_2] == pair.gate_2
        ):
            return False
    return True


def _terminal_remote_counts(
    instance: AGAPInstance, assignment: dict[str, str]
) -> dict[str, int]:
    remote = set(instance.remote_gates)
    result: dict[str, int] = {}
    for flight in instance.flights:
        terminal = str(flight.terminal)
        result.setdefault(terminal, 0)
        result[terminal] += assignment[flight.id] in remote
    return result


def _local_improvement(
    instance: AGAPInstance,
    assignment: dict[str, str],
    max_passes: int = 3,
) -> dict[str, str]:
    evaluator = MaxSATModel(instance)
    current = evaluator.evaluate(assignment).total
    flights = sorted(instance.flights, key=lambda flight: flight.id)
    contribution = {flight.id: 0 for flight in flights}
    for flight in flights:
        gate = assignment[flight.id]
        contribution[flight.id] += (
            flight.departing_passengers * instance.terminal_to_gate[gate]
            + flight.arriving_passengers * instance.gate_to_terminal[gate]
        )
    for transfer in instance.transfers:
        cost = transfer.passengers * instance.gate_to_gate[
            assignment[transfer.origin]
        ][assignment[transfer.destination]]
        contribution[transfer.origin] += cost
        contribution[transfer.destination] += cost
    chain_candidates = sorted(
        flights, key=lambda flight: (-contribution[flight.id], flight.id)
    )[: min(40, len(flights))]
    for _ in range(max_passes):
        best_value = current
        best_assignment = None
        # Relocate a flight without changing its remote/contact status.
        for flight in flights:
            old = assignment[flight.id]
            old_remote = old in instance.remote_gates
            for gate in flight.eligible_gates:
                if gate == old or ((gate in instance.remote_gates) != old_remote):
                    continue
                candidate = dict(assignment)
                candidate[flight.id] = gate
                if not _is_feasible(instance, candidate):
                    continue
                value = evaluator.evaluate(candidate).total
                if value < best_value:
                    best_value, best_assignment = value, candidate
        # A swap is a length-two ejection chain and preserves terminal quotas.
        for left_index, left in enumerate(chain_candidates):
            for right in chain_candidates[left_index + 1:]:
                if left.terminal != right.terminal:
                    continue
                left_gate = assignment[left.id]
                right_gate = assignment[right.id]
                if (
                    left_gate == right_gate
                    or right_gate not in left.eligible_gates
                    or left_gate not in right.eligible_gates
                ):
                    continue
                candidate = dict(assignment)
                candidate[left.id], candidate[right.id] = right_gate, left_gate
                if not _is_feasible(instance, candidate):
                    continue
                value = evaluator.evaluate(candidate).total
                if value < best_value:
                    best_value, best_assignment = value, candidate
        # Recolor one flight and move every overlapping occupant of the
        # target gate to its previous gate.  This captures ejection chains
        # longer than a pair swap while preserving apron quotas.
        for flight in chain_candidates:
            old_gate = assignment[flight.id]
            if old_gate in instance.remote_gates:
                continue
            for target_gate in flight.eligible_gates:
                if (
                    target_gate == old_gate
                    or target_gate in instance.remote_gates
                ):
                    continue
                displaced = [
                    other for other in flights
                    if other.id != flight.id
                    and assignment[other.id] == target_gate
                    and flights_overlap(flight, other, instance.buffer)
                ]
                if not displaced or any(
                    old_gate not in other.eligible_gates for other in displaced
                ):
                    continue
                candidate = dict(assignment)
                candidate[flight.id] = target_gate
                for other in displaced:
                    candidate[other.id] = old_gate
                if not _is_feasible(instance, candidate):
                    continue
                value = evaluator.evaluate(candidate).total
                if value < best_value:
                    best_value, best_assignment = value, candidate
        # A three-cycle preserves each gate load and both terminal apron
        # counts, and can leave a pair-swap local optimum.
        triple_candidates = chain_candidates[: min(20, len(chain_candidates))]
        for first_index, first in enumerate(triple_candidates):
            for second_index in range(first_index + 1, len(triple_candidates)):
                second = triple_candidates[second_index]
                if second.terminal != first.terminal:
                    continue
                for third in triple_candidates[second_index + 1:]:
                    if third.terminal != first.terminal:
                        continue
                    gates = (
                        assignment[first.id],
                        assignment[second.id],
                        assignment[third.id],
                    )
                    if len(set(gates)) < 2:
                        continue
                    for rotated in (
                        (gates[1], gates[2], gates[0]),
                        (gates[2], gates[0], gates[1]),
                    ):
                        if (
                            rotated[0] not in first.eligible_gates
                            or rotated[1] not in second.eligible_gates
                            or rotated[2] not in third.eligible_gates
                        ):
                            continue
                        candidate = dict(assignment)
                        candidate[first.id] = rotated[0]
                        candidate[second.id] = rotated[1]
                        candidate[third.id] = rotated[2]
                        if not _is_feasible(instance, candidate):
                            continue
                        value = evaluator.evaluate(candidate).total
                        if value < best_value:
                            best_value, best_assignment = value, candidate
        if best_assignment is None:
            break
        assignment = best_assignment
        current = best_value
    return assignment


def karsu_upper_bound(instance: AGAPInstance) -> HeuristicResult | None:
    if instance.profile != "karsu2021":
        return None
    started = perf_counter()
    target = compute_karsu_terminal_remote_optima(instance)
    assignment = _paper_schedule(instance)
    method = "karsu-longest-path"
    if not _is_feasible(instance, assignment) or (
        _terminal_remote_counts(instance, assignment) != target
    ):
        assignment = _maximum_cardinality_schedule(instance)
        method += "+cardinality-repair"
    if not _is_feasible(instance, assignment):
        return None
    if _terminal_remote_counts(instance, assignment) != target:
        return None
    assignment = _local_improvement(instance, assignment)
    evaluator = MaxSATModel(instance)
    return HeuristicResult(
        assignments=assignment,
        objective=evaluator.evaluate(assignment),
        method=method + "+relocate-swap-ejection-3cycle",
        elapsed=perf_counter() - started,
    )
