from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from math import ceil

from .instance import AGAPInstance, Flight, assignments_locally_compatible, flights_overlap


@dataclass(frozen=True)
class BoundReport:
    remote_demand_lb: int
    remote_matching_lb: int
    remote_exact_karsu: int | None
    walking_independent_lb: int
    walking_time_slice_lb: int
    walking_terminal_quota_lb: int | None
    walking_karsu_root_lb: int | None
    walking_lp_lb: int | None
    walking_lp_fixed_variables: int
    walking_lagrangian_lb: int | None
    walking_lb: int

    def to_dict(self) -> dict:
        return asdict(self)


def _active_sets(instance: AGAPInstance) -> tuple[tuple[Flight, ...], ...]:
    """Return distinct interval cliques at arrival event times."""

    seen: set[tuple[str, ...]] = set()
    result: list[tuple[Flight, ...]] = []
    for time in sorted({flight.arrival for flight in instance.flights}):
        active = tuple(
            flight
            for flight in instance.flights
            if flight.arrival <= time < flight.departure + instance.buffer
        )
        key = tuple(flight.id for flight in active)
        if key and key not in seen:
            seen.add(key)
            result.append(active)
    return tuple(result)


def _maximum_contact_matching(
    flights: tuple[Flight, ...],
    instance: AGAPInstance,
) -> int:
    """Maximum active flights assignable to non-remote positions."""

    remote = set(instance.remote_gates)
    columns: list[str] = []
    for gate in instance.gates:
        if gate.id in remote:
            continue
        copies = len(flights) if gate.unlimited else 1
        columns.extend([gate.id] * copies)

    adjacency = [
        [
            column
            for column, gate in enumerate(columns)
            if gate in flight.eligible_gates
        ]
        for flight in flights
    ]
    matched_flight = [-1] * len(columns)

    def augment(flight_index: int, visited: set[int]) -> bool:
        for column in adjacency[flight_index]:
            if column in visited:
                continue
            visited.add(column)
            owner = matched_flight[column]
            if owner == -1 or augment(owner, visited):
                matched_flight[column] = flight_index
                return True
        return False

    matches = 0
    for flight_index in range(len(flights)):
        if augment(flight_index, set()):
            matches += 1
    return matches


def remote_lower_bounds(instance: AGAPInstance) -> tuple[int, int]:
    """Demand and compatibility-aware lower bounds for remote assignments."""

    finite_contact_gates = sum(
        1
        for gate in instance.gates
        if gate.id not in instance.remote_gates and not gate.unlimited
    )
    has_unlimited_contact = any(
        gate.id not in instance.remote_gates and gate.unlimited
        for gate in instance.gates
    )

    demand_lb = 0
    matching_lb = 0
    for active in _active_sets(instance):
        if not has_unlimited_contact:
            demand_lb = max(demand_lb, len(active) - finite_contact_gates)
        matching_lb = max(
            matching_lb,
            len(active) - _maximum_contact_matching(active, instance),
        )
    return max(0, demand_lb), max(0, matching_lb)


@dataclass
class _FlowEdge:
    to: int
    reverse: int
    capacity: int
    cost: int


def _add_edge(
    graph: list[list[_FlowEdge]],
    start: int,
    end: int,
    capacity: int,
    cost: int,
) -> None:
    forward = _FlowEdge(end, len(graph[end]), capacity, cost)
    reverse = _FlowEdge(start, len(graph[start]), 0, -cost)
    graph[start].append(forward)
    graph[end].append(reverse)


def _min_cost_flow(
    graph: list[list[_FlowEdge]],
    source: int,
    sink: int,
    required_flow: int,
) -> int:
    """Successive shortest augmenting paths; supports negative arc costs."""

    total_cost = 0
    sent = 0
    node_count = len(graph)
    infinity = 10**30

    while sent < required_flow:
        distance = [infinity] * node_count
        parent_node = [-1] * node_count
        parent_edge = [-1] * node_count
        in_queue = [False] * node_count
        distance[source] = 0
        queue = deque([source])
        in_queue[source] = True

        while queue:
            node = queue.popleft()
            in_queue[node] = False
            for edge_index, edge in enumerate(graph[node]):
                if edge.capacity <= 0:
                    continue
                candidate = distance[node] + edge.cost
                if candidate >= distance[edge.to]:
                    continue
                distance[edge.to] = candidate
                parent_node[edge.to] = node
                parent_edge[edge.to] = edge_index
                if not in_queue[edge.to]:
                    queue.append(edge.to)
                    in_queue[edge.to] = True

        if distance[sink] == infinity:
            raise ValueError("flow network cannot carry the required capacity")

        augmentation = required_flow - sent
        node = sink
        while node != source:
            previous = parent_node[node]
            edge = graph[previous][parent_edge[node]]
            augmentation = min(augmentation, edge.capacity)
            node = previous

        node = sink
        while node != source:
            previous = parent_node[node]
            edge_index = parent_edge[node]
            edge = graph[previous][edge_index]
            edge.capacity -= augmentation
            graph[node][edge.reverse].capacity += augmentation
            node = previous

        sent += augmentation
        total_cost += augmentation * distance[sink]

    return total_cost


def _maximum_interval_selection(flights: list[Flight], gate_count: int) -> int:
    """Maximum accepted intervals on identical contact gates."""

    if not flights or gate_count == 0:
        return 0
    times = sorted(
        {time for flight in flights for time in (flight.arrival, flight.departure)}
    )
    time_index = {time: index for index, time in enumerate(times)}
    graph: list[list[_FlowEdge]] = [[] for _ in times]
    for index in range(len(times) - 1):
        _add_edge(graph, index, index + 1, gate_count, 0)
    for flight in flights:
        _add_edge(
            graph,
            time_index[flight.arrival],
            time_index[flight.departure],
            1,
            -1,
        )
    minimum_cost = _min_cost_flow(graph, 0, len(times) - 1, gate_count)
    return -minimum_cost


def compute_karsu_terminal_remote_optima(
    instance: AGAPInstance,
) -> dict[str, int]:
    """Compute the exact Karsu-2021 apron count for every terminal."""

    if instance.profile != "karsu2021":
        raise ValueError("exact Karsu flow is only defined for profile karsu2021")
    remote = set(instance.remote_gates)
    terminal_gate_count: dict[str, int] = {}
    for gate in instance.gates:
        if gate.id not in remote and gate.terminal is not None:
            terminal_gate_count[gate.terminal] = (
                terminal_gate_count.get(gate.terminal, 0) + 1
            )

    result: dict[str, int] = {}
    for terminal in sorted({str(flight.terminal) for flight in instance.flights}):
        group = [
            flight for flight in instance.flights
            if str(flight.terminal) == terminal
        ]
        selected = _maximum_interval_selection(
            group,
            terminal_gate_count.get(terminal, 0),
        )
        result[terminal] = len(group) - selected
    return result


def compute_karsu_remote_optimum(instance: AGAPInstance) -> int:
    """Compute the exact Karsu-2021 total apron count R* by network flow."""

    return sum(compute_karsu_terminal_remote_optima(instance).values())


def _hungarian_minimum(costs: list[list[int]], infinity: int) -> int:
    """Minimum rectangular assignment cost for rows <= columns."""

    row_count = len(costs)
    if row_count == 0:
        return 0
    column_count = len(costs[0])
    if row_count > column_count:
        raise ValueError("not enough position capacity for active flights")

    u = [0] * (row_count + 1)
    v = [0] * (column_count + 1)
    matching = [0] * (column_count + 1)
    way = [0] * (column_count + 1)

    for row in range(1, row_count + 1):
        matching[0] = row
        minimum = [infinity] * (column_count + 1)
        used = [False] * (column_count + 1)
        column = 0
        while True:
            used[column] = True
            current_row = matching[column]
            delta = infinity
            next_column = 0
            for candidate in range(1, column_count + 1):
                if used[candidate]:
                    continue
                reduced = (
                    costs[current_row - 1][candidate - 1]
                    - u[current_row]
                    - v[candidate]
                )
                if reduced < minimum[candidate]:
                    minimum[candidate] = reduced
                    way[candidate] = column
                if minimum[candidate] < delta:
                    delta = minimum[candidate]
                    next_column = candidate
            if delta >= infinity:
                raise ValueError("active flights have no feasible local assignment")
            for candidate in range(column_count + 1):
                if used[candidate]:
                    u[matching[candidate]] += delta
                    v[candidate] -= delta
                else:
                    minimum[candidate] -= delta
            column = next_column
            if matching[column] == 0:
                break
        while True:
            previous = way[column]
            matching[column] = matching[previous]
            column = previous
            if column == 0:
                break

    assignment = [-1] * row_count
    for column in range(1, column_count + 1):
        if matching[column]:
            assignment[matching[column] - 1] = column - 1
    total = sum(costs[row][assignment[row]] for row in range(row_count))
    if total >= infinity:
        raise ValueError("active flights have no feasible local assignment")
    return total


def walking_lower_bounds(instance: AGAPInstance) -> tuple[int, int]:
    """Independent and time-slice matching lower bounds for objective (12)."""

    linear_cost: dict[tuple[str, str], int] = {}
    alpha: dict[str, int] = {}
    for flight in instance.flights:
        for gate in flight.eligible_gates:
            linear_cost[(flight.id, gate)] = (
                flight.departing_passengers * instance.terminal_to_gate[gate]
                + flight.arriving_passengers * instance.gate_to_terminal[gate]
            )
        alpha[flight.id] = min(
            linear_cost[(flight.id, gate)]
            for gate in flight.eligible_gates
        )

    flight_by_id = {flight.id: flight for flight in instance.flights}
    has_forbidden = bool(instance.forbidden_pairs)
    unlimited_gates = {g.id for g in instance.gates if g.unlimited}
    min_pair_cache: dict[tuple[tuple[str, ...], tuple[str, ...], bool], int] = {}
    transfer_minimum = 0
    for transfer in instance.transfers:
        origin = flight_by_id[transfer.origin]
        destination = flight_by_id[transfer.destination]
        if not has_forbidden:
            overlap = flights_overlap(origin, destination, instance.buffer)
            cache_key = (origin.eligible_gates, destination.eligible_gates, overlap)
            unit_min = min_pair_cache.get(cache_key)
            if unit_min is None:
                unit_min = min(
                    instance.gate_to_gate[gate_1][gate_2]
                    for gate_1 in origin.eligible_gates
                    for gate_2 in destination.eligible_gates
                    if (not overlap or gate_1 != gate_2 or gate_1 in unlimited_gates)
                )
                min_pair_cache[cache_key] = unit_min
            transfer_minimum += transfer.passengers * unit_min
        else:
            transfer_minimum += min(
                transfer.passengers * instance.gate_to_gate[gate_1][gate_2]
                for gate_1 in origin.eligible_gates
                for gate_2 in destination.eligible_gates
                if assignments_locally_compatible(
                    instance, origin, gate_1, destination, gate_2
                )
            )

    independent = sum(alpha.values()) + transfer_minimum
    time_slice = independent

    for active in _active_sets(instance):
        maximum_linear_cost = max(linear_cost.values(), default=0)
        infinity = (maximum_linear_cost + 1) * (len(active) + 1) + 1
        columns: list[str] = []
        for gate in instance.gates:
            copies = len(active) if gate.unlimited else 1
            columns.extend([gate.id] * copies)
        matrix = [
            [
                (
                    linear_cost[(flight.id, gate)]
                    if gate in flight.eligible_gates
                    else infinity
                )
                for gate in columns
            ]
            for flight in active
        ]
        local_cost = _hungarian_minimum(matrix, infinity)
        candidate = (
            independent
            + local_cost
            - sum(alpha[flight.id] for flight in active)
        )
        time_slice = max(time_slice, candidate)

    return independent, time_slice


def walking_terminal_quota_bound(instance: AGAPInstance) -> int | None:
    """Lower bound using the exact apron count of each K21 terminal.

    The non-transfer terms are minimized subject only to the number of apron
    flights in each terminal.  Transfer terms are minimized independently.
    Removing gate conflicts and coupling between those two parts is a
    relaxation, so the result cannot exceed the true optimum.
    """

    if instance.profile != "karsu2021":
        return None
    terminal_limits = compute_karsu_terminal_remote_optima(instance)
    remote = set(instance.remote_gates)
    infinity = 10**30
    nontransfer_bound = 0
    for terminal, required_remote in terminal_limits.items():
        group = [
            flight for flight in instance.flights
            if str(flight.terminal) == terminal
        ]
        # DP[j] is the cheapest independent assignment with exactly j apron
        # flights among the flights processed so far.
        dynamic = [0] + [infinity] * len(group)
        processed = 0
        for flight in group:
            contact_costs = [
                flight.departing_passengers * instance.terminal_to_gate[gate]
                + flight.arriving_passengers * instance.gate_to_terminal[gate]
                for gate in flight.eligible_gates if gate not in remote
            ]
            remote_costs = [
                flight.departing_passengers * instance.terminal_to_gate[gate]
                + flight.arriving_passengers * instance.gate_to_terminal[gate]
                for gate in flight.eligible_gates if gate in remote
            ]
            next_dynamic = [infinity] * (len(group) + 1)
            for count in range(processed + 1):
                if dynamic[count] >= infinity:
                    continue
                if contact_costs:
                    next_dynamic[count] = min(
                        next_dynamic[count], dynamic[count] + min(contact_costs)
                    )
                if remote_costs:
                    next_dynamic[count + 1] = min(
                        next_dynamic[count + 1],
                        dynamic[count] + min(remote_costs),
                    )
            dynamic = next_dynamic
            processed += 1
        if required_remote >= len(dynamic) or dynamic[required_remote] >= infinity:
            return None
        nontransfer_bound += dynamic[required_remote]

    by_id = {flight.id: flight for flight in instance.flights}
    has_forbidden = bool(instance.forbidden_pairs)
    unlimited_gates = {g.id for g in instance.gates if g.unlimited}
    min_pair_cache: dict[tuple[tuple[str, ...], tuple[str, ...], bool], int | None] = {}
    transfer_bound = 0
    for transfer in instance.transfers:
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        if not has_forbidden:
            overlap = flights_overlap(origin, destination, instance.buffer)
            cache_key = (origin.eligible_gates, destination.eligible_gates, overlap)
            if cache_key not in min_pair_cache:
                vals = [
                    instance.gate_to_gate[gate_1][gate_2]
                    for gate_1 in origin.eligible_gates
                    for gate_2 in destination.eligible_gates
                    if (not overlap or gate_1 != gate_2 or gate_1 in unlimited_gates)
                ]
                min_pair_cache[cache_key] = min(vals) if vals else None
            unit_min = min_pair_cache[cache_key]
            if unit_min is None:
                return None
            transfer_bound += transfer.passengers * unit_min
        else:
            feasible_costs = [
                transfer.passengers * instance.gate_to_gate[gate_1][gate_2]
                for gate_1 in origin.eligible_gates
                for gate_2 in destination.eligible_gates
                if assignments_locally_compatible(
                    instance, origin, gate_1, destination, gate_2
                )
            ]
            if not feasible_costs:
                return None
            transfer_bound += min(feasible_costs)
    return nontransfer_bound + transfer_bound


def _maximum_weight_interval_selection(flights: list[Flight]) -> int:
    """Maximum non-transfer passenger weight served by one K21 gate."""

    ordered = sorted(flights, key=lambda item: (item.departure, item.arrival))
    best = [0] * (len(ordered) + 1)
    for right, flight in enumerate(ordered, 1):
        predecessor = right - 1
        while (
            predecessor > 0
            and ordered[predecessor - 1].departure > flight.arrival
        ):
            predecessor -= 1
        weight = flight.departing_passengers + flight.arriving_passengers
        best[right] = max(best[right - 1], best[predecessor] + weight)
    return best[-1]


def _maximum_cardinality_interval_selection(flights: list[Flight]) -> int:
    """Maximum number of flights that one gate can serve."""

    count = 0
    release = -1
    for flight in sorted(flights, key=lambda item: (item.departure, item.arrival)):
        if flight.arrival >= release:
            count += 1
            release = flight.departure
    return count


def _karsu_transfer_capacity_bound(instance: AGAPInstance) -> int:
    """Root version of Karsu et al.'s transfer bound LBT2.

    For each first flight ``i``, transfer passenger groups are packed onto
    ascending gate-distance slots.  A fixed target gate receives at most
    ``M_D`` or ``M_I`` flights, where that capacity is the maximum-cardinality
    interval schedule for its terminal.  We minimize over every eligible gate
    of ``i`` and reset capacities between the three groups (same-terminal
    overlapping, same-terminal non-overlapping, and other-terminal).  Those
    relaxations can only lower the cost, so summing pairs once gives a safe
    root lower bound.
    """

    remote = set(instance.remote_gates)
    terminal_remote = compute_karsu_terminal_remote_optima(instance)
    flights = list(instance.flights)
    by_id = {flight.id: flight for flight in flights}
    order = {flight.id: index for index, flight in enumerate(flights)}
    fixed_by_terminal = {
        terminal: [
            gate.id for gate in instance.gates
            if gate.id not in remote and str(gate.terminal) == terminal
        ]
        for terminal in {str(flight.terminal) for flight in flights}
    }
    capacity = {
        terminal: _maximum_cardinality_interval_selection([
            flight for flight in flights if str(flight.terminal) == terminal
        ])
        for terminal in fixed_by_terminal
    }
    passenger_pairs: dict[tuple[str, str], int] = {}
    for transfer in instance.transfers:
        left, right = transfer.origin, transfer.destination
        if order[left] > order[right]:
            left, right = right, left
        passenger_pairs[left, right] = (
            passenger_pairs.get((left, right), 0) + transfer.passengers
        )

    def overlap(first: Flight, second: Flight) -> bool:
        return flights_overlap(first, second, instance.buffer)

    def relaxed_group_cost(
        origin_gate: str,
        neighbors: list[tuple[Flight, int]],
        target_terminal: str,
        forbid_origin: bool,
    ) -> int:
        if not neighbors:
            return 0
        distances: list[int] = []
        copies = capacity[target_terminal]
        for target_gate in fixed_by_terminal[target_terminal]:
            if forbid_origin and target_gate == origin_gate:
                continue
            distances.extend(
                [instance.gate_to_gate[origin_gate][target_gate]] * copies
            )
        # If this terminal has apron flights, allowing every neighbor to use
        # an unlimited apron is a relaxation of its exact apron quota.
        if terminal_remote.get(target_terminal, 0) > 0:
            for apron in instance.remote_gates:
                distances.extend(
                    [instance.gate_to_gate[origin_gate][apron]] * len(neighbors)
                )
        if len(distances) < len(neighbors):
            # This can only occur for an inconsistent declared K21 instance;
            # retain a conservative bound rather than overestimating.
            return sum(
                passengers * min(
                    instance.gate_to_gate[origin_gate][gate]
                    for gate in by_id[neighbor.id].eligible_gates
                )
                for neighbor, passengers in neighbors
            )
        weights = sorted(
            (passengers for _, passengers in neighbors), reverse=True
        )
        return sum(
            passengers * distance
            for passengers, distance in zip(weights, sorted(distances))
        )

    total = 0
    for flight in flights:
        same_overlap: list[tuple[Flight, int]] = []
        same_nonoverlap: list[tuple[Flight, int]] = []
        other_terminal: list[tuple[Flight, int]] = []
        for later in flights[order[flight.id] + 1:]:
            passengers = passenger_pairs.get((flight.id, later.id), 0)
            if passengers <= 0:
                continue
            if str(later.terminal) != str(flight.terminal):
                other_terminal.append((later, passengers))
            elif overlap(flight, later):
                same_overlap.append((later, passengers))
            else:
                same_nonoverlap.append((later, passengers))

        values = []
        origin_gates = [
            gate for gate in flight.eligible_gates
            if gate not in remote or terminal_remote.get(str(flight.terminal), 0) > 0
        ]
        for origin_gate in origin_gates:
            value = relaxed_group_cost(
                origin_gate, same_overlap, str(flight.terminal), True
            )
            value += relaxed_group_cost(
                origin_gate, same_nonoverlap, str(flight.terminal), False
            )
            other_terminals = {str(item.terminal) for item, _ in other_terminal}
            for terminal in other_terminals:
                value += relaxed_group_cost(
                    origin_gate,
                    [item for item in other_terminal if str(item[0].terminal) == terminal],
                    terminal,
                    False,
                )
            values.append(value)
        if values:
            total += min(values)
    return total


def walking_karsu_root_bound(instance: AGAPInstance) -> int | None:
    """Karsu-style root LB for non-transfer passengers plus transfer LB.

    Each contact gate can carry at most the maximum-weight interval path of
    its terminal. Passenger mass is then fractionally packed into the closest
    such gate capacities, while the exact terminal apron quota forces at
    least the sum of the smallest corresponding flight weights onto apron.
    This is a relaxation of the integer schedule and therefore a safe LB.
    """

    if instance.profile != "karsu2021":
        return None
    remote = set(instance.remote_gates)
    terminal_limits = compute_karsu_terminal_remote_optima(instance)
    bound = 0
    for terminal, remote_count in terminal_limits.items():
        flights = [
            flight for flight in instance.flights
            if str(flight.terminal) == terminal
        ]
        weights = sorted(
            flight.departing_passengers + flight.arriving_passengers
            for flight in flights
        )
        mandatory_remote_mass = sum(weights[:remote_count])
        total_mass = sum(weights)
        apron_distances = [
            instance.terminal_to_gate[gate]
            for gate in instance.remote_gates
            if any(gate in flight.eligible_gates for flight in flights)
        ]
        if not apron_distances:
            return None
        apron_distance = min(apron_distances)
        bound += mandatory_remote_mass * apron_distance
        remaining = total_mass - mandatory_remote_mass
        capacity = _maximum_weight_interval_selection(flights)
        slots = [
            (instance.terminal_to_gate[gate.id], capacity)
            for gate in instance.gates
            if gate.id not in remote and str(gate.terminal) == terminal
        ]
        # Additional apron passenger mass is allowed by the relaxation.
        slots.append((apron_distance, remaining))
        for distance, available in sorted(slots):
            used = min(remaining, available)
            bound += used * distance
            remaining -= used
            if remaining == 0:
                break
        if remaining:
            return None

    # Karsu's LBT1 starts with the independent gate-pair minimum.  At the root
    # LBT2 additionally accounts for the maximum number of flights that one
    # gate can serve.  The paper uses them as alternatives, so keep the larger.
    by_id = {flight.id: flight for flight in instance.flights}
    transfer_lbt1 = 0
    for transfer in instance.transfers:
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        values = [
            transfer.passengers * instance.gate_to_gate[gate_1][gate_2]
            for gate_1 in origin.eligible_gates
            for gate_2 in destination.eligible_gates
            if assignments_locally_compatible(
                instance, origin, gate_1, destination, gate_2
            )
        ]
        if not values:
            return None
        transfer_lbt1 += min(values)
    transfer_lbt2 = _karsu_transfer_capacity_bound(instance)
    return bound + max(transfer_lbt1, transfer_lbt2)


def walking_lp_relaxation_bound(
    instance: AGAPInstance,
    *,
    incumbent_upper_bound: int | None = None,
    fixed_zero: set[tuple[str, str]] | None = None,
) -> int | None:
    """Four-index LP relaxation. Returns None when SciPy is unavailable.

    This is deliberately separate from the default cheap bounds because its
    construction can dominate runtime on large instances.
    """

    try:
        import numpy as np
        from scipy.optimize import linprog
        from scipy.sparse import lil_matrix
    except ImportError:
        return None

    x_index: dict[tuple[str, str], int] = {}
    objective: list[float] = []
    for flight in instance.flights:
        for gate in flight.eligible_gates:
            x_index[flight.id, gate] = len(objective)
            objective.append(float(
                flight.departing_passengers * instance.terminal_to_gate[gate]
                + flight.arriving_passengers * instance.gate_to_terminal[gate]
            ))

    by_id = {flight.id: flight for flight in instance.flights}
    z_records: list[tuple[object, Flight, Flight, list[tuple[int, str, str]]]] = []
    for transfer in instance.transfers:
        origin = by_id[transfer.origin]
        destination = by_id[transfer.destination]
        records: list[tuple[int, str, str]] = []
        for gate_1 in origin.eligible_gates:
            for gate_2 in destination.eligible_gates:
                if not assignments_locally_compatible(
                    instance, origin, gate_1, destination, gate_2
                ):
                    continue
                z = len(objective)
                objective.append(float(
                    transfer.passengers * instance.gate_to_gate[gate_1][gate_2]
                ))
                records.append((z, gate_1, gate_2))
        z_records.append((transfer, origin, destination, records))

    equalities: list[tuple[dict[int, float], float]] = []
    inequalities: list[tuple[dict[int, float], float]] = []
    for flight in instance.flights:
        equalities.append((
            {x_index[flight.id, gate]: 1.0 for gate in flight.eligible_gates},
            1.0,
        ))

    unlimited = {gate.id for gate in instance.gates if gate.unlimited}
    # Maximal interval cliques describe the one-gate scheduling polytope more
    # tightly than pairwise overlap rows in the LP relaxation.
    for active in _active_sets(instance):
        for gate in instance.gates:
            if gate.id in unlimited:
                continue
            row = {
                x_index[flight.id, gate.id]: 1.0
                for flight in active if gate.id in flight.eligible_gates
            }
            if len(row) >= 2:
                inequalities.append((row, 1.0))
    for pair in instance.forbidden_pairs:
        first = (pair.flight_1, pair.gate_1)
        second = (pair.flight_2, pair.gate_2)
        if first in x_index and second in x_index:
            inequalities.append(({
                x_index[first]: 1.0, x_index[second]: 1.0
            }, 1.0))

    if instance.remote_limit is not None:
        row = {
            x_index[flight.id, gate]: 1.0
            for flight in instance.flights
            for gate in flight.eligible_gates
            if gate in instance.remote_gates
        }
        if instance.profile == "karsu2021":
            equalities.append((row, float(instance.remote_limit)))
            terminal_limits = compute_karsu_terminal_remote_optima(instance)
            for terminal, limit in terminal_limits.items():
                terminal_row = {
                    x_index[flight.id, gate]: 1.0
                    for flight in instance.flights
                    if str(flight.terminal) == terminal
                    for gate in flight.eligible_gates
                    if gate in instance.remote_gates
                }
                equalities.append((terminal_row, float(limit)))
        else:
            inequalities.append((row, float(instance.remote_limit)))

    # Transportation marginal equalities are the convex hull of one transfer's
    # gate-pair choices for fixed x marginals.  They dominate independent
    # McCormick inequalities while remaining a valid relaxation of the common
    # gate assignment shared by all transfers.
    for _, origin, destination, records in z_records:
        for gate_1 in origin.eligible_gates:
            row = {
                z: 1.0 for z, left, _ in records if left == gate_1
            }
            row[x_index[origin.id, gate_1]] = -1.0
            equalities.append((row, 0.0))
        for gate_2 in destination.eligible_gates:
            row = {
                z: 1.0 for z, _, right in records if right == gate_2
            }
            row[x_index[destination.id, gate_2]] = -1.0
            equalities.append((row, 0.0))

    def matrix(rows):
        result = lil_matrix((len(rows), len(objective)), dtype=float)
        rhs = np.empty(len(rows), dtype=float)
        for row_index, (coefficients, value) in enumerate(rows):
            for column, coefficient in coefficients.items():
                result[row_index, column] = coefficient
            rhs[row_index] = value
        return result.tocsr(), rhs

    a_eq, b_eq = matrix(equalities)
    a_ub, b_ub = matrix(inequalities)
    result = linprog(
        np.asarray(objective), A_ub=a_ub, b_ub=b_ub,
        A_eq=a_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs",
    )
    if not result.success:
        return None
    if incumbent_upper_bound is not None and fixed_zero is not None:
        lp_value = float(result.fun)
        reduced_costs = result.lower.marginals
        for assignment, column in x_index.items():
            if (
                result.x[column] <= 1e-8
                and lp_value + float(reduced_costs[column])
                > incumbent_upper_bound + 1e-7
            ):
                fixed_zero.add(assignment)
    return max(0, ceil(float(result.fun) - 1e-7))


def compute_bound_report(
    instance: AGAPInstance,
    *,
    include_lp: bool = False,
    incumbent_upper_bound: int | None = None,
    lp_fixed_zero: set[tuple[str, str]] | None = None,
) -> BoundReport:
    demand, matching = remote_lower_bounds(instance)
    exact = (
        compute_karsu_remote_optimum(instance)
        if instance.profile == "karsu2021"
        else None
    )
    independent, time_slice = walking_lower_bounds(instance)
    terminal_quota = walking_terminal_quota_bound(instance)
    karsu_root = walking_karsu_root_bound(instance)
    lp = (
        walking_lp_relaxation_bound(
            instance,
            incumbent_upper_bound=incumbent_upper_bound,
            fixed_zero=lp_fixed_zero,
        )
        if include_lp else None
    )
    candidates = [independent, time_slice]
    if terminal_quota is not None:
        candidates.append(terminal_quota)
    if karsu_root is not None:
        candidates.append(karsu_root)
    if lp is not None:
        candidates.append(lp)
    return BoundReport(
        remote_demand_lb=demand,
        remote_matching_lb=matching,
        remote_exact_karsu=exact,
        walking_independent_lb=independent,
        walking_time_slice_lb=time_slice,
        walking_terminal_quota_lb=terminal_quota,
        walking_karsu_root_lb=karsu_root,
        walking_lp_lb=lp,
        walking_lp_fixed_variables=(
            0 if lp_fixed_zero is None else len(lp_fixed_zero)
        ),
        # The 2025 subgradient LR is intentionally not approximated without
        # its complete formulation; this field makes missing evidence explicit.
        walking_lagrangian_lb=None,
        walking_lb=max(candidates),
    )
