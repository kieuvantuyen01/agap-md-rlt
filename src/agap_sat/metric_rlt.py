from __future__ import annotations

from dataclasses import dataclass
import heapq
from math import ceil, isfinite
from time import perf_counter
from typing import Any

import numpy as np

from .bounds import compute_bound_report, compute_karsu_terminal_remote_optima
from .heuristics import _is_feasible, _local_improvement, _terminal_remote_counts, karsu_upper_bound
from .instance import AGAPInstance, Flight, intervals_overlap
from .layout import LayoutDescription, detect_layout
from .mip import (
    GurobiMIPModel,
    MIPSolution,
    MIPUnavailable,
    _gurobi,
    compute_model_fingerprint,
    maximal_gate_cliques,
)
from .model import MaxSATModel


@dataclass(frozen=True)
class GateClassStructure:
    """Exact symmetry-preserving gate equivalence classes."""

    classes: tuple[tuple[str, ...], ...]
    capacities: tuple[int, ...]
    representatives: tuple[str, ...]
    gate_to_class: dict[str, int]


@dataclass(frozen=True)
class ZoneResidualStructure:
    """Exact additive + low-dimensional zone-residual decomposition.

    Satisfies D[g, h] == e_out[g] + e_in[h] + R[zone(g), zone(h)] for every
    pair of gates (g, h), verified entry-by-entry.
    """

    gate_classes: GateClassStructure
    zones: tuple[tuple[int, ...], ...]
    class_to_zone: dict[int, int]
    residual: tuple[tuple[int, ...], ...]
    e_out: dict[str, int]
    e_in: dict[str, int]


@dataclass(frozen=True)
class MetricBackboneStructure:
    """Exact minimal shortest-path backbone graph on gate equivalence classes."""

    gate_classes: GateClassStructure
    apron_class: int | None
    apron_star_weight: float
    edges: tuple[tuple[int, int, float], ...]  # undirected (u, v, weight)
    residual_matrix: tuple[tuple[float, ...], ...]
    is_metric: bool


@dataclass(frozen=True)
class DistanceStructure:
    """Automatic, data-driven exact structural decomposition of D."""

    mode: str  # "opposed-arm" | "parallel-arm" | "zone-residual" | "metric-backbone"
    layout: LayoutDescription | None = None
    zone_structure: ZoneResidualStructure | None = None
    backbone: MetricBackboneStructure | None = None
    gate_classes: GateClassStructure | None = None


def compute_gate_classes(instance: AGAPInstance) -> GateClassStructure:
    """Group gates that are completely indistinguishable in costs and eligibility."""

    gate_ids = list(instance.gate_ids)
    remote = set(instance.remote_gates)
    # Track flight eligibility signature per gate so generalized domains remain exact.
    elig_sig = {
        g: tuple(f.id for f in instance.flights if g in f.eligible_gates)
        for g in gate_ids
    }
    # Forbidden pairs prevent merging any gate that participates in a shadow constraint.
    forbidden_gates = {
        g
        for pair in instance.forbidden_pairs
        for g in (pair.gate_1, pair.gate_2)
    }
    groups: dict[tuple, list[str]] = {}
    order: list[tuple] = []
    for gate in instance.gates:
        g = gate.id
        if g in forbidden_gates or gate.unlimited or g in remote:
            sig = ("singleton", g)
        else:
            sig = (
                "class",
                gate.terminal,
                instance.terminal_to_gate[g],
                instance.gate_to_terminal[g],
                tuple(instance.gate_to_gate[g][h] for h in gate_ids),
                tuple(instance.gate_to_gate[h][g] for h in gate_ids),
                elig_sig[g],
            )
        if sig not in groups:
            groups[sig] = []
            order.append(sig)
        groups[sig].append(g)

    classes = tuple(tuple(groups[sig]) for sig in order)
    capacities = tuple(len(cls) for cls in classes)
    representatives = tuple(cls[0] for cls in classes)
    gate_to_class = {
        g: idx for idx, cls in enumerate(classes) for g in cls
    }
    return GateClassStructure(
        classes=classes,
        capacities=capacities,
        representatives=representatives,
        gate_to_class=gate_to_class,
    )


def detect_zone_residual(
    instance: AGAPInstance, gate_classes: GateClassStructure
) -> ZoneResidualStructure | None:
    """Detect exact D[g, h] == e_out[g] + e_in[h] + R[zone(g), zone(h)]."""

    if (
        instance.remote_gates
        or instance.forbidden_pairs
        or any(g.unlimited for g in instance.gates)
    ):
        return None
    reps = gate_classes.representatives
    n_cls = len(reps)
    if n_cls <= 1:
        return None
    e_out = {g: instance.gate_to_terminal[g] for g in instance.gate_ids}
    e_in = {g: instance.terminal_to_gate[g] for g in instance.gate_ids}

    # Check if subtracting entrance/exit distances yields a low-rank/few-zone residual.
    zone_sigs: dict[tuple, int] = {}
    zones_list: list[list[int]] = []
    cls_to_zone: dict[int, int] = {}
    for c_idx, rep in enumerate(reps):
        zsig = (
            tuple(instance.gate_to_gate[rep][h] - e_out[rep] - e_in[h] for h in reps),
            tuple(instance.gate_to_gate[h][rep] - e_out[h] - e_in[rep] for h in reps),
        )
        if zsig not in zone_sigs:
            zone_sigs[zsig] = len(zones_list)
            zones_list.append([])
        zid = zone_sigs[zsig]
        zones_list[zid].append(c_idx)
        cls_to_zone[c_idx] = zid

    n_zones = len(zones_list)
    # Only worth using zone-residual if it substantially compresses the gate space.
    if n_zones >= min(n_cls, len(instance.gate_ids) // 2 + 1):
        return None

    zone_reps = [reps[z[0]] for z in zones_list]
    residual = tuple(
        tuple(
            instance.gate_to_gate[zone_reps[a]][zone_reps[b]]
            - e_out[zone_reps[a]]
            - e_in[zone_reps[b]]
            for b in range(n_zones)
        )
        for a in range(n_zones)
    )
    # Exact entry-by-entry verification on every concrete gate pair.
    for g in instance.gate_ids:
        zg = cls_to_zone[gate_classes.gate_to_class[g]]
        for h in instance.gate_ids:
            zh = cls_to_zone[gate_classes.gate_to_class[h]]
            if instance.gate_to_gate[g][h] != e_out[g] + e_in[h] + residual[zg][zh]:
                return None

    return ZoneResidualStructure(
        gate_classes=gate_classes,
        zones=tuple(tuple(z) for z in zones_list),
        class_to_zone=cls_to_zone,
        residual=residual,
        e_out=e_out,
        e_in=e_in,
    )


def detect_metric_backbone(
    instance: AGAPInstance, gate_classes: GateClassStructure
) -> MetricBackboneStructure:
    """Extract an apron star-cut and minimal shortest-path backbone graph H."""

    reps = gate_classes.representatives
    n_cls = len(reps)
    remote = set(instance.remote_gates)
    apron_class = None
    if len(instance.remote_gates) == 1:
        apron_class = gate_classes.gate_to_class[instance.remote_gates[0]]

    D = np.array(
        [[float(instance.gate_to_gate[reps[i]][reps[j]]) for j in range(n_cls)] for i in range(n_cls)],
        dtype=float,
    )
    symmetric = np.allclose(D, D.T) and np.allclose(np.diag(D), 0.0)
    apron_star = 0.0
    D_res = D.copy()

    # For symmetric zero-diagonal metrics with a single apron, extract the largest
    # safe apron star-cut weight A_star preserving triangle inequality on D_res.
    if symmetric and apron_class is not None and n_cls > 2:
        contact = [c for c in range(n_cls) if c != apron_class]
        # Candidate upper bound on star weight:
        # 1) D_res[c, apron] = D[c, apron] - A_star > 0 (strictly positive off-diagonal
        #    guarantees strict-triangle filtering never isolates a node) -> A_star <= min_c D[c, apron] - 1
        # 2) Triangle via apron: D_res[c1, apron] + D_res[c2, apron] >= D[c1, c2]
        #    -> 2 * A_star <= D[c1, apron] + D[c2, apron] - D[c1, c2]
        bound_pos = min(D[c, apron_class] for c in contact) - 1.0
        bound_tri = min(
            (D[c1, apron_class] + D[c2, apron_class] - D[c1, c2]) / 2.0
            for idx, c1 in enumerate(contact)
            for c2 in contact[idx + 1 :]
        )
        raw_star = max(0.0, min(bound_pos, bound_tri))
        apron_star = float(int(raw_star))
        if apron_star > 0:
            for c in contact:
                D_res[c, apron_class] -= apron_star
                D_res[apron_class, c] -= apron_star

    # Verify strict positivity off-diagonal and triangle inequality on D_res, then extract edges.
    is_metric = False
    edges: list[tuple[int, int, float]] = []
    if symmetric:
        is_metric = True
        for i in range(n_cls):
            for j in range(i + 1, n_cls):
                if D_res[i, j] <= 1e-9:
                    is_metric = False
                    break
                for k in range(n_cls):
                    if k != i and k != j and D_res[i, j] > D_res[i, k] + D_res[k, j] + 1e-9:
                        is_metric = False
                        break
                if not is_metric:
                    break
            if not is_metric:
                break
        if is_metric:
            for i in range(n_cls):
                for j in range(i + 1, n_cls):
                    strictly_needed = True
                    for k in range(n_cls):
                        if k != i and k != j and D_res[i, j] >= D_res[i, k] + D_res[k, j] - 1e-9:
                            strictly_needed = False
                            break
                    if strictly_needed:
                        edges.append((i, j, float(D_res[i, j])))
            # Double-check Floyd-Warshall reproduces D_res exactly!
            dist = np.full((n_cls, n_cls), np.inf)
            np.fill_diagonal(dist, 0.0)
            for u, v, w in edges:
                dist[u, v] = dist[v, u] = min(dist[u, v], w)
            for k in range(n_cls):
                dist = np.minimum(dist, dist[:, k : k + 1] + dist[k : k + 1, :])
            if not np.allclose(dist, D_res, atol=1e-7):
                is_metric = False
                edges = []

    return MetricBackboneStructure(
        gate_classes=gate_classes,
        apron_class=apron_class,
        apron_star_weight=apron_star,
        edges=tuple(edges),
        residual_matrix=tuple(tuple(float(v) for v in row) for row in D_res),
        is_metric=is_metric,
    )


def analyze_distance_structure(instance: AGAPInstance) -> DistanceStructure:
    """Automatically classify the exact algebraic/metric structure of D."""

    gate_classes = compute_gate_classes(instance)
    if instance.profile == "karsu2021":
        layout = detect_layout(instance)
        if layout.valid and len(layout.axes) == 2:
            if layout.mode == "opposed" and all(
                mode == "affine" for _, mode, _ in layout.remote_modes
            ):
                return DistanceStructure(
                    mode="opposed-arm", layout=layout, gate_classes=gate_classes
                )
            if layout.mode == "parallel" and all(
                mode == "constant" for _, mode, _ in layout.remote_modes
            ):
                sample = layout.axes[0]
                half_span = (sample.heights[-1] - sample.heights[0]) / 2.0
                min_apron = min(base for _, _, base in layout.remote_modes)
                if min_apron >= half_span and all(
                    ax.heights == sample.heights for ax in layout.axes
                ):
                    return DistanceStructure(
                        mode="parallel-arm", layout=layout, gate_classes=gate_classes
                    )
    zone = detect_zone_residual(instance, gate_classes)
    if zone is not None:
        return DistanceStructure(
            mode="zone-residual", zone_structure=zone, gate_classes=gate_classes
        )
    backbone = detect_metric_backbone(instance, gate_classes)
    return DistanceStructure(
        mode="metric-backbone", backbone=backbone, gate_classes=gate_classes
    )


def _maximal_terminal_cliques(
    flights: list[Flight], buffer: int
) -> list[tuple[str, ...]]:
    cands: set[frozenset[str]] = set()
    for tm in sorted({f.arrival for f in flights}):
        act = frozenset(
            f.id for f in flights if f.arrival <= tm < f.departure + buffer
        )
        if len(act) > 1:
            cands.add(act)
    maximal = [c for c in cands if not any(c < o for o in cands)]
    return [tuple(sorted(c)) for c in sorted(maximal, key=lambda s: (len(s), sorted(s)))]


def _greedy_contact_from_r(
    instance: AGAPInstance, r_int: dict[str, int]
) -> dict[str, str]:
    """O(n log n) guaranteed-feasible interval coloring for a clique-feasible r_int."""

    remote = instance.remote_gates[0]
    assign = {f.id: remote for f in instance.flights if r_int[f.id] == 1}
    for term in sorted({str(f.terminal) for f in instance.flights}):
        gates = sorted(
            [g.id for g in instance.gates if g.id != remote and str(g.terminal) == term],
            key=lambda g: (instance.terminal_to_gate[g], g),
        )
        fls = sorted(
            [f for f in instance.flights if str(f.terminal) == term and r_int[f.id] == 0],
            key=lambda f: (f.arrival, f.departure, f.id),
        )
        ends = {g: -1 for g in gates}
        for f in fls:
            if f.departure + instance.buffer <= f.arrival:
                assign[f.id] = gates[0]
                continue
            avail = [g for g in gates if ends[g] <= f.arrival]
            if not avail:
                raise RuntimeError("r_int violates interval coloring feasibility")
            chosen = min(avail, key=lambda g: (instance.terminal_to_gate[g], g))
            assign[f.id] = chosen
            ends[chosen] = f.departure + instance.buffer
    return assign


def _fast_local_search(
    instance: AGAPInstance,
    init_assign: dict[str, str],
    *,
    max_time: float = 0.8,
) -> tuple[int, dict[str, str]]:
    """Fast O(deg)-delta local search (relocate, 2-swap incl. apron<->contact,
    ejection-chain, and 3-step apron rebalance). Strictly feasible and quota-preserving.
    """

    started = perf_counter()
    deadline = started + max(0.05, max_time)
    ev = MaxSATModel(instance)
    assign = dict(init_assign)
    cur_obj = ev.evaluate(assign).total
    if max_time <= 0.02:
        return cur_obj, assign

    buf = instance.buffer
    remote_set = set(instance.remote_gates)
    unlimited = {g.id for g in instance.gates if g.unlimited} | remote_set
    by_id = {f.id: f for f in instance.flights}
    fids = [f.id for f in instance.flights]
    arr = {f.id: f.arrival for f in instance.flights}
    dep = {f.id: f.departure for f in instance.flights}
    dep_buf = {f.id: f.departure + buf for f in instance.flights}
    elig_set = {f.id: set(f.eligible_gates) for f in instance.flights}
    elig_contact = {
        f.id: [g for g in f.eligible_gates if g not in remote_set]
        for f in instance.flights
    }
    term_of = {f.id: str(f.terminal) for f in instance.flights}
    t2g = instance.terminal_to_gate
    g2t = instance.gate_to_terminal
    D = instance.gate_to_gate

    # Precompute linear non-transfer cost nt[fid][g]
    nt = {
        f.id: {
            g: f.departing_passengers * t2g[g] + f.arriving_passengers * g2t[g]
            for g in f.eligible_gates
        }
        for f in instance.flights
    }

    # Precompute directed transfer adjacency nbrs[u] = [(v, p_uv, p_vu)]
    pair_out: dict[str, dict[str, int]] = {fid: {} for fid in fids}
    pair_in: dict[str, dict[str, int]] = {fid: {} for fid in fids}
    for tr in instance.transfers:
        if tr.origin == tr.destination or tr.passengers == 0:
            continue
        pair_out[tr.origin][tr.destination] = (
            pair_out[tr.origin].get(tr.destination, 0) + tr.passengers
        )
        pair_in[tr.destination][tr.origin] = (
            pair_in[tr.destination].get(tr.origin, 0) + tr.passengers
        )
    nbrs: dict[str, list[tuple[str, int, int]]] = {}
    for fid in fids:
        others = sorted(set(pair_out[fid]) | set(pair_in[fid]))
        nbrs[fid] = [
            (o, pair_out[fid].get(o, 0), pair_in[fid].get(o, 0))
            for o in others
        ]

    # Precompute forbidden pairs lookup
    forb: dict[str, list[tuple[str, str, str]]] = {}
    for fp in instance.forbidden_pairs:
        forb.setdefault(fp.flight_1, []).append((fp.flight_2, fp.gate_1, fp.gate_2))
        forb.setdefault(fp.flight_2, []).append((fp.flight_1, fp.gate_2, fp.gate_1))

    # Gate occupancy lists
    gate_occ: dict[str, list[str]] = {g.id: [] for g in instance.gates}
    for fid, g in assign.items():
        gate_occ[g].append(fid)

    def overlaps(u: str, v: str) -> bool:
        return intervals_overlap(arr[u], dep_buf[u], arr[v], dep_buf[v])

    def can_place(u: str, g: str, ignore: set[str] | None = None) -> bool:
        if g not in elig_set[u]:
            return False
        if g not in unlimited:
            for o in gate_occ[g]:
                if o == u or (ignore is not None and o in ignore):
                    continue
                if overlaps(u, o):
                    return False
        if u in forb:
            for other, g_self, g_other in forb[u]:
                if g == g_self and (ignore is None or other not in ignore):
                    if assign[other] == g_other:
                        return False
        return True

    def delta_move(u: str, g_new: str) -> int:
        g_old = assign[u]
        if g_new == g_old:
            return 0
        d = nt[u][g_new] - nt[u][g_old]
        Dg_new = D[g_new]
        Dg_old = D[g_old]
        for v, p_uv, p_vu in nbrs[u]:
            gv = assign[v]
            if p_uv:
                d += p_uv * (Dg_new[gv] - Dg_old[gv])
            if p_vu:
                d += p_vu * (D[gv][g_new] - D[gv][g_old])
        return d

    def delta_swap(u: str, v: str) -> int:
        gu, gv = assign[u], assign[v]
        if gu == gv:
            return 0
        d = delta_move(u, gv) + delta_move(v, gu)
        p_uv = pair_out[u].get(v, 0)
        p_vu = pair_out[v].get(u, 0)
        if p_uv:
            d += p_uv * (D[gv][gu] + D[gu][gv] - D[gv][gv] - D[gu][gu])
        if p_vu:
            d += p_vu * (D[gu][gv] + D[gv][gu] - D[gu][gu] - D[gv][gv])
        return d

    def apply_move(u: str, g_new: str) -> None:
        g_old = assign[u]
        gate_occ[g_old].remove(u)
        gate_occ[g_new].append(u)
        assign[u] = g_new

    by_term: dict[str, list[str]] = {}
    for fid in fids:
        by_term.setdefault(term_of[fid], []).append(fid)

    # Sort flights by total passenger activity descending for faster greedy convergence
    pax_weight = {
        f.id: (
            f.departing_passengers
            + f.arriving_passengers
            + sum(p1 + p2 for _, p1, p2 in nbrs[f.id])
        )
        for f in instance.flights
    }
    ordered_fids = sorted(fids, key=lambda fid: (-pax_weight[fid], fid))

    for _pass in range(12):
        if perf_counter() >= deadline:
            break
        improved = False

        # Move 1: Contact relocate (first-pass best-improving per flight)
        for u in ordered_fids:
            if perf_counter() >= deadline:
                break
            gu = assign[u]
            if gu in remote_set:
                continue
            best_d = 0
            best_g = None
            for g in elig_contact[u]:
                if g == gu:
                    continue
                if can_place(u, g):
                    d = delta_move(u, g)
                    if d < best_d:
                        best_d = d
                        best_g = g
            if best_g is not None:
                apply_move(u, best_g)
                cur_obj += best_d
                improved = True

        if perf_counter() >= deadline:
            break

        # Move 2: Same-terminal 2-flight swap (Contact<->Contact & Apron<->Contact!)
        for term, tfids in by_term.items():
            if perf_counter() >= deadline:
                break
            t_ord = sorted(tfids, key=lambda fid: (-pax_weight[fid], fid))
            # Limit pairwise scan on huge instances (e.g. ICN n=300) to keep O(n*K) crisp
            limit_i = len(t_ord) if len(t_ord) <= 160 else 140
            for idx_u in range(limit_i):
                if perf_counter() >= deadline:
                    break
                u = t_ord[idx_u]
                gu = assign[u]
                best_d = 0
                best_v = None
                for idx_v in range(idx_u + 1, len(t_ord)):
                    v = t_ord[idx_v]
                    gv = assign[v]
                    if gu == gv or gv not in elig_set[u] or gu not in elig_set[v]:
                        continue
                    ign = {u, v}
                    if not can_place(u, gv, ign) or not can_place(v, gu, ign):
                        continue
                    if forb and u in forb:
                        if any(o == v and g1 == gv and g2 == gu for o, g1, g2 in forb[u]):
                            continue
                    d = delta_swap(u, v)
                    if d < best_d:
                        best_d = d
                        best_v = v
                if best_v is not None:
                    gv = assign[best_v]
                    apply_move(u, gv)
                    apply_move(best_v, gu)
                    cur_obj += best_d
                    improved = True

        if perf_counter() >= deadline:
            break

        # Move 3: Contact ejection-chain (u: gu -> g2, displacing all overlapping occupants of g2 to gu)
        if not forb:
            for u in ordered_fids[: min(120, len(ordered_fids))]:
                if perf_counter() >= deadline:
                    break
                gu = assign[u]
                if gu in remote_set:
                    continue
                for g2 in elig_contact[u]:
                    if g2 == gu:
                        continue
                    disp = [o for o in gate_occ[g2] if overlaps(u, o)]
                    if len(disp) < 2 or len(disp) > 4:
                        continue
                    if any(gu not in elig_set[o] for o in disp):
                        continue
                    # Check all displaced flights fit on gu without conflicting with gu \ {u}
                    ign = {u}
                    if any(not can_place(o, gu, ign) for o in disp):
                        continue
                    # Compute exact delta by temporary sequential move
                    d_tot = 0
                    moves = [(u, gu, g2)] + [(o, g2, gu) for o in disp]
                    for fid_m, _, g_to in moves:
                        d_tot += delta_move(fid_m, g_to)
                        apply_move(fid_m, g_to)
                    if d_tot < 0:
                        cur_obj += d_tot
                        improved = True
                        break
                    else:
                        for fid_m, g_from, _ in reversed(moves):
                            apply_move(fid_m, g_from)

        if perf_counter() >= deadline:
            break

        # Move 4: 3-step Apron Rebalance (apron a -> g2, single displaced d -> gb, contact b -> apron)
        if remote_set and not forb:
            for term, tfids in by_term.items():
                if perf_counter() >= deadline:
                    break
                apron_fls = [fid for fid in tfids if assign[fid] in remote_set]
                if not apron_fls:
                    continue
                apron_fls.sort(key=lambda fid: -pax_weight[fid])
                contact_fls = sorted(
                    [fid for fid in tfids if assign[fid] not in remote_set],
                    key=lambda fid: pax_weight[fid],
                )[: min(40, len(tfids))]
                for a in apron_fls:
                    if perf_counter() >= deadline:
                        break
                    ra = assign[a]
                    moved_a = False
                    for g2 in elig_contact[a]:
                        disp = [o for o in gate_occ[g2] if overlaps(a, o)]
                        if len(disp) != 1:
                            continue
                        d_fl = disp[0]
                        for b in contact_fls:
                            if b == d_fl or ra not in elig_set[b]:
                                continue
                            gb = assign[b]
                            if gb == g2 or gb not in elig_set[d_fl]:
                                continue
                            if not can_place(d_fl, gb, {b}):
                                continue
                            d_tot = 0
                            moves = [(b, gb, ra), (d_fl, g2, gb), (a, ra, g2)]
                            for fid_m, _, g_to in moves:
                                d_tot += delta_move(fid_m, g_to)
                                apply_move(fid_m, g_to)
                            if d_tot < 0:
                                cur_obj += d_tot
                                improved = True
                                moved_a = True
                                break
                            else:
                                for fid_m, g_from, _ in reversed(moves):
                                    apply_move(fid_m, g_from)
                        if moved_a:
                            break

        if not improved:
            break

    # Final exact verification
    exact_val = ev.evaluate(assign).total
    if exact_val < ev.evaluate(init_assign).total:
        return exact_val, assign
    return ev.evaluate(init_assign).total, dict(init_assign)


def _nearest_feasible_r(
    instance: AGAPInstance,
    r_vals: dict[str, float],
    tlimits: dict[str, int],
    env: Any,
) -> dict[str, int]:
    """Project fractional LP apron vector r_vals onto the exact integer apron polytope."""

    gp, GRB = _gurobi()
    remote = instance.remote_gates[0]
    by_term: dict[str, list[Flight]] = {}
    for f in instance.flights:
        by_term.setdefault(str(f.terminal), []).append(f)

    mr = gp.Model("apron_round", env=env)
    mr.Params.OutputFlag = 0
    mr.Params.Threads = 1
    mr.Params.TimeLimit = 1.0
    rb = {f.id: mr.addVar(vtype=GRB.BINARY) for f in instance.flights}
    for term, lim in tlimits.items():
        tfls = by_term[term]
        mr.addConstr(gp.quicksum(rb[f.id] for f in tfls) == lim)
        fixed_count = sum(
            1 for g in instance.gates if g.id != remote and str(g.terminal) == term
        )
        for clq in _maximal_terminal_cliques(tfls, instance.buffer):
            if len(clq) > fixed_count:
                mr.addConstr(
                    gp.quicksum(rb[fid] for fid in clq) >= len(clq) - fixed_count
                )
    mr.setObjective(
        gp.quicksum((1.0 - 2.0 * r_vals[f.id]) * rb[f.id] for f in instance.flights),
        GRB.MINIMIZE,
    )
    mr.optimize()
    if mr.SolCount == 0:
        raise RuntimeError("failed to project LP apron values to feasible integer r")
    return {f.id: int(round(rb[f.id].X)) for f in instance.flights}


def _progress_integrals(
    progress: list[tuple[float, float, float]],
    runtime: float,
    final_upper: float,
    final_lower: float,
) -> tuple[float, float]:
    samples = [(0.0, float("inf"), -float("inf")), *progress]
    samples.append((runtime, final_upper, final_lower))
    primal = dual = 0.0
    for left, right in zip(samples, samples[1:]):
        duration = max(0.0, right[0] - left[0])
        incumbent, bound = left[1], left[2]
        primal_error = (
            1.0
            if not isfinite(incumbent)
            else max(0.0, (incumbent - final_lower) / max(1.0, abs(incumbent)))
        )
        dual_error = (
            1.0
            if not isfinite(bound)
            else max(0.0, (final_upper - bound) / max(1.0, abs(final_upper)))
        )
        primal += duration * min(1.0, primal_error)
        dual += duration * min(1.0, dual_error)
    return primal, dual


def _separate_padberg_triangles(
    r_vals: np.ndarray,
    Y: np.ndarray,
    *,
    eps: float = 1e-2,
    max_cuts: int = 600,
) -> list[tuple[float, int, int, int, int]]:
    """Vectorized O(n^3) separation of Padberg (1989) triangle inequalities."""

    n = len(r_vals)
    cuts: list[tuple[float, int, int, int, int]] = []
    for i in range(n):
        if r_vals[i] < 1e-4 or r_vals[i] > 1.0 - 1e-4:
            continue
        # Type 1: y_ij + y_ik - y_jk <= r_i
        m1 = Y[i, :, None] + Y[i, None, :] - Y - r_vals[i]
        js, ks = np.where(np.triu(m1, 1) > eps)
        for j, k in zip(js, ks):
            if j != i and k != i:
                cuts.append((float(m1[j, k]), 1, int(i), int(j), int(k)))
        # Type 2: y_ij + y_ik + y_jk >= r_i + r_j + r_k - 1
        m2 = (
            (r_vals[i] + r_vals[:, None] + r_vals[None, :] - 1.0)
            - Y[i, :, None]
            - Y[i, None, :]
            - Y
        )
        m2[: i + 1, :] = 0.0
        js, ks = np.where(np.triu(m2, 1) > eps)
        for j, k in zip(js, ks):
            cuts.append((float(m2[j, k]), 2, int(i), int(j), int(k)))
    cuts.sort(reverse=True)
    return cuts[:max_cuts]


def _polish_contact_assignment(
    instance: AGAPInstance,
    r_int: dict[str, int],
    init_assign: dict[str, str],
    layout: LayoutDescription,
    env: Any,
    timeout: float,
    seed: int,
) -> tuple[int, dict[str, str]]:
    """Fast compact 1D-line flow polish on fixed r_int to tighten UB before probing."""

    ev = MaxSATModel(instance)
    best_val, best_assign = _fast_local_search(
        instance, dict(init_assign), max_time=min(0.45, max(0.1, timeout * 0.35))
    )
    if timeout <= 0.25:
        return best_val, best_assign

    gp, GRB = _gurobi()
    remote = instance.remote_gates[0]
    by_id = {f.id: f for f in instance.flights}
    axes = {ax.terminal: ax for ax in layout.axes}
    contact_f = [f for f in instance.flights if r_int[f.id] == 0]
    if not contact_f:
        return best_val, best_assign

    mp = gp.Model("contact_polish", env=env)
    mp.Params.OutputFlag = 0
    mp.Params.Threads = 1
    mp.Params.Seed = seed
    mp.Params.TimeLimit = timeout

    xp = {
        (f.id, g): mp.addVar(vtype=GRB.BINARY)
        for f in contact_f
        for g in f.eligible_gates
        if g != remote
    }
    for (fid, g), v in xp.items():
        v.Start = 1.0 if best_assign[fid] == g else 0.0
    for f in contact_f:
        mp.addConstr(
            gp.quicksum(xp[f.id, g] for g in f.eligible_gates if g != remote) == 1
        )
    for term in sorted(axes):
        tfls = [f for f in contact_f if str(f.terminal) == term]
        for clq in _maximal_terminal_cliques(tfls, instance.buffer):
            for g in axes[term].gates:
                mp.addConstr(gp.quicksum(xp[fid, g] for fid in clq) <= 1)

    height_of = {
        g: h for ax in layout.axes for g, h in zip(ax.gates, ax.heights)
    }
    cross_pax = {f.id: 0 for f in contact_f}
    out_c: dict[str, list[tuple[str, int]]] = {}
    for tr in instance.transfers:
        if r_int[tr.origin] == 0 and r_int[tr.destination] == 0:
            if layout.mode == "opposed" and by_id[tr.origin].terminal != by_id[tr.destination].terminal:
                cross_pax[tr.origin] += tr.passengers
                cross_pax[tr.destination] += tr.passengers
            else:
                out_c.setdefault(tr.origin, []).append((tr.destination, tr.passengers))
        elif layout.mode == "opposed":
            # In opposed-arm with affine apron (30 + h_k), contact flight still pays p * h_k!
            if r_int[tr.origin] == 0 and r_int[tr.destination] == 1:
                cross_pax[tr.origin] += tr.passengers
            elif r_int[tr.origin] == 1 and r_int[tr.destination] == 0:
                cross_pax[tr.destination] += tr.passengers

    objp = gp.LinExpr()
    for f in contact_f:
        cp = cross_pax[f.id]
        for g in f.eligible_gates:
            if g == remote:
                continue
            c = (
                f.departing_passengers * instance.terminal_to_gate[g]
                + f.arriving_passengers * instance.gate_to_terminal[g]
                + cp * height_of[g]
            )
            if c:
                objp += c * xp[f.id, g]

    # Pure 1D-line cut flow: ONLY 2*(m_T - 1) vars per origin flight!
    for orig, dests in out_c.items():
        ax = axes[str(by_id[orig].terminal)]
        tot = sum(p for _, p in dests)
        for cut in range(len(ax.heights) - 1):
            step = ax.heights[cut + 1] - ax.heights[cut]
            fp = mp.addVar(lb=0.0, ub=float(tot))
            fm = mp.addVar(lb=0.0, ub=float(tot))
            sup = tot * gp.quicksum(xp[orig, g] for g in ax.gates[cut + 1 :])
            dem = gp.quicksum(
                p * xp[dest, g]
                for dest, p in dests
                for g in axes[str(by_id[dest].terminal)].gates[cut + 1 :]
            )
            mp.addConstr(fp - fm == sup - dem)
            objp += step * (fp + fm)

    mp.setObjective(objp, GRB.MINIMIZE)
    mp.optimize()
    if mp.SolCount > 0:
        cand = {
            f.id: (
                remote
                if r_int[f.id] == 1
                else next(
                    g
                    for g in f.eligible_gates
                    if g != remote and xp[f.id, g].X > 0.5
                )
            )
            for f in instance.flights
        }
        val = ev.evaluate(cand).total
        if val < best_val:
            best_val, best_assign = val, cand
    return best_val, best_assign


def _build_causal_trace(
    mip_offset: float,
    pre_lb: float,
    pre_ub: float | None,
    progress: list[tuple[float, float, float]],
    elapsed: float,
    final_lb: float,
    final_ub: float | None,
    max_points: int = 80,
) -> list[tuple[float, float, float]]:
    """Build strictly causal (t, LB, UB) trajectory with zero look-ahead."""

    cur_lb = float(pre_lb)
    cur_ub = float(pre_ub) if pre_ub is not None else float("inf")
    raw: list[tuple[float, float, float, bool]] = []
    if isfinite(cur_ub):
        raw.append((round(mip_offset, 3), round(cur_lb, 2), round(cur_ub, 2), True))
    for rt, inc_v, bnd_v in progress:
        lb_changed = False
        ub_improved = False
        if isfinite(bnd_v) and float(bnd_v) > cur_lb + 1e-6:
            cur_lb = float(bnd_v)
            lb_changed = True
        if isfinite(inc_v) and float(inc_v) < cur_ub - 1e-6:
            cur_ub = float(inc_v)
            ub_improved = True
        if isfinite(cur_ub) and (lb_changed or ub_improved or not raw):
            t_abs = round(mip_offset + max(0.0, float(rt)), 3)
            raw.append((t_abs, round(cur_lb, 2), round(cur_ub, 2), ub_improved))

    if len(raw) <= max_points:
        trace = [(t, lb_v, ub_v) for t, lb_v, ub_v, _ in raw]
    else:
        must_keep = {0, len(raw) - 1} | {
            idx for idx, item in enumerate(raw) if item[3]
        }
        rem_slots = max(0, max_points - len(must_keep))
        others = [idx for idx in range(len(raw)) if idx not in must_keep]
        if rem_slots > 0 and others:
            step = max(1, len(others) // rem_slots)
            must_keep.update(others[::step][:rem_slots])
        trace = [
            (raw[idx][0], raw[idx][1], raw[idx][2]) for idx in sorted(must_keep)
        ]

    if final_ub is not None:
        end_pt = (round(elapsed, 3), float(final_lb), float(final_ub))
        if not trace or trace[-1] != end_pt:
            trace.append(end_pt)
    return trace


def _solve_structured_k21(
    instance: AGAPInstance,
    structure: DistanceStructure,
    *,
    timeout: float,
    threads: int,
    seed: int,
    use_apron_rlt: bool,
    use_padberg: bool,
    use_probing: bool,
    use_clique_rlt: bool,
    contact_mode: str,
    mip_focus: int,
    walking_lower_bound: int,
    keep_full_y: bool = False,
    use_rc_apron: bool = True,
    use_clique_cuts_sep: bool = True,
    warm_start: dict[str, str] | None = None,
    hard_deadline_override: float | None = None,
) -> MIPSolution:
    """Exact Metric-RLT MIP for parallel-arm and opposed-arm K21 airports."""

    started = perf_counter()
    # Hard wall-clock deadline with generous margin for large-scale root LP/crossover teardown!
    hard_deadline = (
        hard_deadline_override
        if hard_deadline_override is not None
        else started + max(0.2, timeout - min(4.0, 0.10 * timeout))
    )
    gp, GRB = _gurobi()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    assert structure.layout is not None
    layout = structure.layout
    mode = structure.mode  # "opposed-arm" or "parallel-arm"
    remote = instance.remote_gates[0]
    by_id = {f.id: f for f in instance.flights}
    fids = [f.id for f in instance.flights]
    n = len(fids)
    idx_of = {fid: i for i, fid in enumerate(fids)}
    axes = {ax.terminal: ax for ax in layout.axes}
    by_term: dict[str, list[Flight]] = {}
    for f in instance.flights:
        by_term.setdefault(str(f.terminal), []).append(f)

    tlimits = compute_karsu_terminal_remote_optima(instance)
    total_remote = sum(tlimits.values())
    ev = MaxSATModel(instance)

    cross_base = layout.cross(layout.axes[0].terminal, layout.axes[1].terminal)[1]
    apron_base = {
        term: layout.remote_rule(term)[1] for term in axes
    }
    height_of = {remote: 0}
    for ax in layout.axes:
        for g, h in zip(ax.gates, ax.heights):
            height_of[g] = h

    half_span = (
        (layout.axes[0].heights[-1] - layout.axes[0].heights[0]) / 2.0
        if mode == "parallel-arm"
        else 0.0
    )

    # Undirected transfer passenger map p_map[i, j] (i < j)
    p_map: dict[tuple[int, int], int] = {}
    for tr in instance.transfers:
        a, b = idx_of[tr.origin], idx_of[tr.destination]
        if a > b:
            a, b = b, a
        p_map[a, b] = p_map.get((a, b), 0) + tr.passengers

    # Precompute maximal cliques per terminal
    term_cliques: dict[str, tuple[int, list[tuple[str, ...]]]] = {}
    for term, tfls in by_term.items():
        m_T = len(axes[term].gates)
        term_cliques[term] = (m_T, _maximal_terminal_cliques(tfls, instance.buffer))

    # Helper to compute exact apron/cross coefficients for pair (i, j)
    def apron_pair_coeffs(fi: str, fj: str, p: int) -> tuple[float, float, float, float]:
        """Return (const, coeff_ri, coeff_rj, coeff_yij) for apron + cross terms."""

        ti, tj = str(by_id[fi].terminal), str(by_id[fj].terminal)
        same_t = ti == tj
        ai = apron_base[ti] - (half_span if mode == "parallel-arm" else 0.0)
        aj = apron_base[tj] - (half_span if mode == "parallel-arm" else 0.0)
        # Cost of (ri=1, rj=0) is aj (going from apron to gate in tj);
        # cost of (ri=0, rj=1) is ai (going from gate in ti to apron);
        # cost of (ri=0, rj=0) is 0 (same_t) or cross_base (diff_t);
        # cost of (ri=1, rj=1) is 0.
        # Exact multilinear form: c0 + c1*ri + c2*rj + c12*ri*rj:
        c0 = 0.0 if same_t else float(cross_base)
        c1 = float(aj) - c0
        c2 = float(ai) - c0
        c12 = c0 - float(ai) - float(aj)
        return p * c0, p * c1, p * c2, p * c12

    # ------------------------------------------------------------------
    # PHASE 1: Build Compact Phase-1 LP (Apron-RLT + 1D-Line/Spine Flow)
    # ------------------------------------------------------------------
    build_started = perf_counter()
    m1 = gp.Model("metric_rlt_phase1", env=env)
    m1.Params.OutputFlag = 0
    m1.Params.Threads = threads
    m1.Params.Seed = seed
    m1.Params.MIPGap = 0.0
    m1.Params.MIPGapAbs = 0.0
    m1.Params.MIPFocus = mip_focus

    x1 = {
        (f.id, g): m1.addVar(
            lb=0.0,
            ub=(0.0 if (g == remote and tlimits[str(f.terminal)] == 0) else 1.0),
            name=f"x[{f.id},{g}]",
        )
        for f in instance.flights
        for g in f.eligible_gates
    }
    for f in instance.flights:
        m1.addConstr(gp.quicksum(x1[f.id, g] for g in f.eligible_gates) == 1)

    clique_count = 0
    for term, (m_T, clqs) in term_cliques.items():
        for g in axes[term].gates:
            for clq in clqs:
                m1.addConstr(gp.quicksum(x1[fid, g] for fid in clq) <= 1)
                clique_count += 1
        m1.addConstr(
            gp.quicksum(x1[f.id, remote] for f in by_term[term]) == tlimits[term]
        )
        for clq in clqs:
            if len(clq) > m_T:
                m1.addConstr(
                    gp.quicksum(x1[fid, remote] for fid in clq) >= len(clq) - m_T
                )

    # Bilinear apron product y1[i, j] = r_i * r_j (only needed when total_remote > 0)
    y1: dict[tuple[int, int], Any] = {}
    active_r_terms = {t for t, lim in tlimits.items() if lim > 0}
    active_r_idx = [i for i in range(n) if str(by_id[fids[i]].terminal) in active_r_terms]
    active_r_set = set(active_r_idx)

    full_y_enabled = use_apron_rlt or keep_full_y
    if total_remote > 0:
        if full_y_enabled:
            for a_pos, i in enumerate(active_r_idx):
                for j in active_r_idx[a_pos + 1 :]:
                    v = m1.addVar(lb=0.0, ub=1.0)
                    y1[i, j] = v
                    ri, rj = x1[fids[i], remote], x1[fids[j], remote]
                    m1.addConstr(v <= ri)
                    m1.addConstr(v <= rj)
                    m1.addConstr(v >= ri + rj - 1.0)
            if use_apron_rlt:
                for term in sorted(active_r_terms):
                    lim = tlimits[term]
                    t_idx = [idx_of[f.id] for f in by_term[term]]
                    for i in active_r_idx:
                        if str(by_id[fids[i]].terminal) == term:
                            m1.addConstr(
                                gp.quicksum(
                                    y1[(i, j) if i < j else (j, i)]
                                    for j in t_idx
                                    if j != i
                                )
                                == (lim - 1) * x1[fids[i], remote]
                            )
                        else:
                            m1.addConstr(
                                gp.quicksum(
                                    y1[(i, j) if i < j else (j, i)] for j in t_idx
                                )
                                == lim * x1[fids[i], remote]
                            )
        else:
            for (i, j) in p_map:
                if i in active_r_set and j in active_r_set:
                    v = m1.addVar(lb=0.0, ub=1.0)
                    y1[i, j] = v
                    m1.addConstr(v <= x1[fids[i], remote])
                    m1.addConstr(v <= x1[fids[j], remote])

    # Objective: non-transfer + linear cross-terminal (opposed) + apron/cross bilinear
    cross_pax_1 = {fid: 0 for fid in fids}
    obj1 = gp.LinExpr()
    const1 = 0.0
    for (i, j), p in p_map.items():
        fi, fj = fids[i], fids[j]
        if mode == "opposed-arm" and by_id[fi].terminal != by_id[fj].terminal:
            cross_pax_1[fi] += p
            cross_pax_1[fj] += p
        c0, c1, c2, c12 = apron_pair_coeffs(fi, fj, p)
        const1 += c0
        if i in active_r_set and c1:
            obj1 += c1 * x1[fi, remote]
        if j in active_r_set and c2:
            obj1 += c2 * x1[fj, remote]
        if i in active_r_set and j in active_r_set and c12:
            obj1 += c12 * y1[i, j]

    for f in instance.flights:
        cp = cross_pax_1[f.id]
        for g in f.eligible_gates:
            c = (
                f.departing_passengers * instance.terminal_to_gate[g]
                + f.arriving_passengers * instance.gate_to_terminal[g]
                + cp * height_of[g]
            )
            if c:
                obj1 += c * x1[f.id, g]

    # Add compact corridor flow for residual along-arm walking distance!
    if mode == "opposed-arm":
        # Same-terminal transfers only, pure 1D-line cut flow (2*(m_T - 1) vars/origin)!
        same_out: dict[str, list[tuple[str, int]]] = {}
        for tr in instance.transfers:
            if by_id[tr.origin].terminal == by_id[tr.destination].terminal:
                same_out.setdefault(tr.origin, []).append((tr.destination, tr.passengers))
        for orig, dests in same_out.items():
            ax = axes[str(by_id[orig].terminal)]
            tot = sum(p for _, p in dests)
            for cut in range(len(ax.heights) - 1):
                step = ax.heights[cut + 1] - ax.heights[cut]
                fp = m1.addVar(lb=0.0, ub=float(tot))
                fm = m1.addVar(lb=0.0, ub=float(tot))
                rg = ax.gates[cut + 1 :]
                sup = tot * gp.quicksum(x1[orig, g] for g in rg)
                dem = gp.quicksum(
                    p * x1[dest, g] for dest, p in dests for g in rg
                )
                m1.addConstr(fp - fm == sup - dem)
                obj1 += step * (fp + fm)
    else:
        # Parallel-arm: (m_T + 1)-node Spine-Star flow (positions 0..m_T-1 + APRON)!
        sample_ax = layout.axes[0]
        num_pos = len(sample_ax.heights)
        steps = [
            sample_ax.heights[c + 1] - sample_ax.heights[c]
            for c in range(num_pos - 1)
        ]
        gate_pos: dict[str, Any] = {remote: "APRON"}
        for ax in layout.axes:
            for idx, g in enumerate(ax.gates):
                gate_pos[g] = idx
        nodes = list(range(num_pos)) + ["APRON"]
        arcs: list[tuple[Any, Any, float]] = []
        for c in range(num_pos - 1):
            arcs.append((c, c + 1, float(steps[c])))
            arcs.append((c + 1, c, float(steps[c])))
        if total_remote > 0:
            for c in range(num_pos):
                arcs.append((c, "APRON", half_span))
                arcs.append(("APRON", c, half_span))
        else:
            nodes = list(range(num_pos))

        outgoing: dict[str, list[tuple[str, int]]] = {}
        for tr in instance.transfers:
            outgoing.setdefault(tr.origin, []).append((tr.destination, tr.passengers))
        for orig, dests in outgoing.items():
            tot = sum(p for _, p in dests)
            fvars = {(u, v): m1.addVar(lb=0.0, ub=float(tot)) for (u, v, _) in arcs}
            for (u, v, w) in arcs:
                obj1 += w * fvars[u, v]
            for node in nodes:
                out_f = gp.quicksum(fvars[u, v] for (u, v, _) in arcs if u == node)
                in_f = gp.quicksum(fvars[u, v] for (u, v, _) in arcs if v == node)
                sup = gp.quicksum(
                    tot * x1[orig, g]
                    for g in by_id[orig].eligible_gates
                    if gate_pos[g] == node
                )
                dem = gp.quicksum(
                    p * x1[dest, g]
                    for dest, p in dests
                    for g in by_id[dest].eligible_gates
                    if gate_pos[g] == node
                )
                m1.addConstr(out_f - in_f == sup - dem)

    obj1 += const1
    m1.setObjective(obj1, GRB.MINIMIZE)
    model_build_time = perf_counter() - build_started

    # Solve Phase 1 LP (capped cleanly to respect timeout!)
    lp_started = perf_counter()
    lp_budget = max(0.5, min(timeout * 0.30, hard_deadline - perf_counter()))
    m1.Params.TimeLimit = lp_budget
    # Barrier is dramatically faster and deterministic on dense RLT LPs (active_r >= 70)!
    if full_y_enabled and len(active_r_idx) >= 70:
        m1.Params.Method = 2
    m1.optimize()
    root_lp_time = perf_counter() - lp_started

    lp_lower = walking_lower_bound
    best_assign: dict[str, str] | None = None
    best_ub: int | None = None
    time_to_best: float | None = None
    heuristic_method: str | None = None
    heuristic_time = 0.0
    padberg_cuts_list: list[tuple[int, int, int, int]] = []

    if m1.Status == GRB.OPTIMAL:
        lp_val = float(m1.ObjVal)
        lp_lower = max(lp_lower, ceil(lp_val - 1e-5))

        # Vectorized Padberg triangle separation when apron variables are fractional!
        # Keep model lean on large n (>110) so Gurobi B&B gets >= 75% of the budget.
        if total_remote > 0 and full_y_enabled and use_padberg:
            m1.Params.Method = 1  # Dual simplex warm-starts cleanly across cut rounds!
            max_pad_rounds = 3 if len(active_r_idx) <= 110 else 1
            pad_max_cuts = 400 if len(active_r_idx) <= 110 else 300
            pad_time_cap = min(12.0 if len(active_r_idx) <= 110 else 10.0, timeout * 0.22)
            for _ in range(max_pad_rounds):
                elapsed_so_far = perf_counter() - started
                if elapsed_so_far > pad_time_cap:
                    break
                r_arr = np.array([x1[fid, remote].X for fid in fids])
                frac_r = int(np.sum((r_arr > 1e-5) & (r_arr < 1.0 - 1e-5)))
                if frac_r == 0:
                    break
                Y_mat = np.zeros((n, n))
                for (i, j), v in y1.items():
                    Y_mat[i, j] = Y_mat[j, i] = v.X
                np.fill_diagonal(Y_mat, r_arr)
                cuts = _separate_padberg_triangles(
                    r_arr, Y_mat, eps=1e-2, max_cuts=pad_max_cuts
                )
                if not cuts:
                    break
                for _, kind, i, j, k in cuts:
                    if i not in active_r_set or j not in active_r_set or k not in active_r_set:
                        continue
                    yij = y1[(i, j) if i < j else (j, i)]
                    yik = y1[(i, k) if i < k else (k, i)]
                    yjk = y1[(j, k) if j < k else (k, j)]
                    if kind == 1:
                        m1.addConstr(yij + yik - yjk <= x1[fids[i], remote])
                    else:
                        m1.addConstr(
                            yij + yik + yjk
                            >= x1[fids[i], remote] + x1[fids[j], remote] + x1[fids[k], remote] - 1.0
                        )
                    padberg_cuts_list.append((kind, i, j, k))
                m1.Params.TimeLimit = max(0.5, pad_time_cap + 2.0 - (perf_counter() - started))
                m1.optimize()
                if m1.Status != GRB.OPTIMAL:
                    break
                prev_lp = lp_val
                lp_val = float(m1.ObjVal)
                lp_lower = max(lp_lower, ceil(lp_val - 1e-5))
                if lp_val - prev_lp < max(1.0, 2e-4 * abs(lp_val)):
                    break

        # ------------------------------------------------------------------
        # PHASE 2: Fast Multi-Start Primal (LP-Apron + Fast LS + Contact Polish)
        # ------------------------------------------------------------------
        h_started = perf_counter()
        if m1.Status == GRB.OPTIMAL:
            r_vals = {fid: float(x1[fid, remote].X) for fid in fids}
            frac_list = [fid for fid in fids if 1e-5 < r_vals[fid] < 1.0 - 1e-5]
            if not frac_list:
                r_int = {fid: int(round(r_vals[fid])) for fid in fids}
            else:
                r_int = _nearest_feasible_r(instance, r_vals, tlimits, env)
            init_assign = _greedy_contact_from_r(instance, r_int)
            ls_cap = min(0.65, max(0.1, (hard_deadline - perf_counter()) * 0.03))
            best_ub, best_assign = _fast_local_search(
                instance, init_assign, max_time=ls_cap
            )
            heuristic_method = "lp-apron+fast-ls"
            time_to_best = perf_counter() - started
        else:
            r_vals = {fid: 0.0 for fid in fids}

        # Check cheap karsu_upper_bound + fast LS & keep strictly better incumbent!
        if perf_counter() - started < timeout * 0.40:
            kh = karsu_upper_bound(instance)
            if kh is not None:
                kh_ub, kh_assign = _fast_local_search(
                    instance,
                    kh.assignments,
                    max_time=min(0.45, max(0.08, (hard_deadline - perf_counter()) * 0.02)),
                )
                if best_ub is None or kh_ub < best_ub:
                    best_ub = kh_ub
                    best_assign = kh_assign
                    heuristic_method = f"{kh.method}+fast-ls"
                    time_to_best = perf_counter() - started

        # Compact 1D contact-only MIP polish on the winning apron vector r_int (n <= 120)
        if (
            best_assign is not None
            and n <= 120
            and perf_counter() - started < timeout * 0.35
        ):
            r_best = {fid: (1 if best_assign[fid] == remote else 0) for fid in fids}
            polish_budget = min(
                3.0,
                max(0.2, (hard_deadline - perf_counter()) * 0.07),
            )
            p_ub, p_assign = _polish_contact_assignment(
                instance, r_best, best_assign, layout, env, polish_budget, seed
            )
            if p_ub < best_ub:
                # One more fast LS pass to exploit apron<->contact swaps around polished gates
                p_ub, p_assign = _fast_local_search(
                    instance, p_assign, max_time=min(0.30, max(0.05, (hard_deadline - perf_counter()) * 0.02))
                )
                if p_ub < best_ub:
                    best_ub = p_ub
                    best_assign = p_assign
                    heuristic_method = "lp-apron+polish+fast-ls"
                    time_to_best = perf_counter() - started
        heuristic_time = perf_counter() - h_started

        if best_ub is not None and lp_lower >= best_ub:
            if not _is_feasible(instance, best_assign) or _terminal_remote_counts(instance, best_assign) != tlimits:
                raise RuntimeError("Phase-2 incumbent failed feasibility or terminal quota validation")
            elapsed = perf_counter() - started
            obj_bd = ev.evaluate(best_assign)
            return MIPSolution(
                status="OPTIMUM",
                objective=obj_bd,
                assignments=best_assign,
                lower_bound=best_ub,
                upper_bound=best_ub,
                variables=m1.NumVars,
                constraints=m1.NumConstrs,
                time_to_best=time_to_best,
                time_to_proof=elapsed,
                gurobi_time=elapsed,
                remote_optimum=instance.remote_limit,
                mip_gap=0.0,
                remote_lower_bound=instance.remote_limit,
                remote_upper_bound=instance.remote_limit,
                heuristic_method=heuristic_method,
                heuristic_time=heuristic_time,
                preprocess_time=elapsed,
                mip_formulation=f"metric-rlt-{mode}",
                conflict_form="clique",
                clique_count=clique_count,
                model_build_time=model_build_time,
                root_relaxation_time=root_lp_time,
                fixing_count=0,
                selected_route=f"metric-rlt-{mode}-lp-proof",
                primal_integral=0.0,
                dual_integral=0.0,
                termination_reason="ROOT_LP_PROOF",
                raw_obj_bound=float(lp_val) if isfinite(lp_val) else float(lp_lower),
                fixing_breakdown={
                    "zero_quota": 0,
                    "rc_apron": 0,
                    "probe_apron": 0,
                    "rc_gate": 0,
                },
                bound_trace=[(round(elapsed, 3), float(best_ub), float(best_ub))],
                model_fingerprint=compute_model_fingerprint(m1),
            )
    else:
        r_vals = {fid: 0.0 for fid in fids}
        kh = karsu_upper_bound(instance)
        if kh is not None:
            best_ub = kh.objective.total
            best_assign = kh.assignments
            heuristic_method = kh.method
            time_to_best = perf_counter() - started

    # ------------------------------------------------------------------
    # PHASE 3: Exact Reduced-Cost Fixing + Dual-Simplex Probing on r_i
    # ------------------------------------------------------------------
    fixed_r: dict[str, int] = {}
    zero_quota_fixed = 0
    rc_apron_fixed = 0
    probe_apron_fixed = 0
    rc_gate_fixed = 0
    rc_apron_p2_fixed = 0
    for f in instance.flights:
        if tlimits[str(f.terminal)] == 0:
            fixed_r[f.id] = 0
            zero_quota_fixed += 1

    phase3_eligible = (
        total_remote > 0
        and m1.Status == GRB.OPTIMAL
        and best_ub is not None
        and perf_counter() - started < timeout * 0.55
    )
    if phase3_eligible and use_rc_apron:
        lp_cur = float(m1.ObjVal)
        # Step 3a: Zero-cost reduced-cost fixing!
        for fid in fids:
            if fid in fixed_r:
                continue
            v = x1[fid, remote]
            if v.X < 1e-6 and lp_cur + v.RC > best_ub - 1 + 1e-3:
                fixed_r[fid] = 0
                v.LB = v.UB = 0.0
                rc_apron_fixed += 1
            elif v.X > 1.0 - 1e-6 and lp_cur - v.RC > best_ub - 1 + 1e-3:
                fixed_r[fid] = 1
                v.LB = v.UB = 1.0
                rc_apron_fixed += 1
        m1.update()

    if phase3_eligible and use_probing:
        # Step 3b: Dual-simplex probing on remaining near-integer apron variables!
        probe_started = perf_counter()
        probe_budget = min(
            5.0, max(0.4, (hard_deadline - perf_counter()) * 0.10)
        )
        m1.Params.Method = 1
        candidates = sorted(
            [fid for fid in fids if fid not in fixed_r],
            key=lambda fid: min(r_vals[fid], 1.0 - r_vals[fid]),
        )
        probed_count = 0
        probe_fixed = 0
        for fid in candidates:
            if perf_counter() - probe_started > probe_budget:
                break
            # Early-exit if first 8 most-promising candidates fix nothing (saves time on hard n=150!)
            if probed_count >= 8 and probe_fixed == 0:
                break
            if min(r_vals[fid], 1.0 - r_vals[fid]) > 0.25 and n >= 120:
                break
            v = x1[fid, remote]
            test_vals = [1] if r_vals[fid] < 0.5 else [0]
            if 1e-5 < r_vals[fid] < 1.0 - 1e-5:
                test_vals = [0, 1]
            probed_count += 1
            orig_lb, orig_ub = 0.0, 1.0
            for tv in test_vals:
                v.LB = v.UB = float(tv)
                m1.Params.TimeLimit = max(0.1, probe_budget - (perf_counter() - probe_started))
                m1.optimize()
                pruned = (m1.Status == GRB.INFEASIBLE) or (
                    m1.Status == GRB.OPTIMAL and m1.ObjVal > best_ub - 1 + 1e-3
                )
                v.LB, v.UB = orig_lb, orig_ub
                if pruned:
                    fixed_r[fid] = 1 - tv
                    v.LB = v.UB = float(1 - tv)
                    probe_fixed += 1
                    probe_apron_fixed += 1
                    break
            m1.update()
        m1.update()
        leaked = [
            fid for fid in fids
            if abs(x1[fid, remote].LB - x1[fid, remote].UB) < 1e-9 and fid not in fixed_r
        ]
        if leaked:
            raise RuntimeError(f"probing bound leak detected on {leaked[:5]}")

    fixing_count = rc_apron_fixed + probe_apron_fixed
    free_fids = [fid for fid in fids if fid not in fixed_r]
    free_set = set(free_fids)
    contact_fixed = {fid for fid, val in fixed_r.items() if val == 0}
    apron_fixed = {fid for fid, val in fixed_r.items() if val == 1}

    free_by_term: dict[str, list[str]] = {}
    for fid in free_fids:
        free_by_term.setdefault(str(by_id[fid].terminal), []).append(fid)
    rem_tlimits: dict[str, int] = {
        term: lim - sum(1 for f in by_term[term] if f.id in apron_fixed)
        for term, lim in tlimits.items()
    }
    term_quota_diag: dict[str, dict[str, int]] = {
        term: {
            "rem_lim": int(rem_tlimits[term]),
            "free_vars": len(free_by_term.get(term, [])),
        }
        for term in sorted(tlimits)
    }

    quota_infeasible = any(
        rem_lim < 0 or rem_lim > len(free_by_term.get(term, []))
        for term, rem_lim in rem_tlimits.items()
    )
    if quota_infeasible and best_ub is not None:
        if not _is_feasible(instance, best_assign) or _terminal_remote_counts(instance, best_assign) != tlimits:
            raise RuntimeError("Incumbent failed feasibility or terminal quota validation after probing")
        elapsed = perf_counter() - started
        obj_bd = ev.evaluate(best_assign)
        fix_bd = {
            "zero_quota": zero_quota_fixed,
            "rc_apron": rc_apron_fixed,
            "probe_apron": probe_apron_fixed,
            "rc_gate": rc_gate_fixed,
            "rc_apron_p2": rc_apron_p2_fixed,
        }
        return MIPSolution(
            status="OPTIMUM",
            objective=obj_bd,
            assignments=best_assign,
            lower_bound=best_ub,
            upper_bound=best_ub,
            variables=m1.NumVars,
            constraints=m1.NumConstrs,
            time_to_best=time_to_best,
            time_to_proof=elapsed,
            gurobi_time=elapsed,
            remote_optimum=instance.remote_limit,
            mip_gap=0.0,
            remote_lower_bound=instance.remote_limit,
            remote_upper_bound=instance.remote_limit,
            heuristic_method=heuristic_method,
            heuristic_time=heuristic_time,
            preprocess_time=elapsed,
            mip_formulation=f"metric-rlt-{mode}",
            conflict_form="clique",
            clique_count=clique_count,
            model_build_time=model_build_time,
            root_relaxation_time=root_lp_time,
            fixing_count=fixing_count,
            selected_route=f"metric-rlt-{mode}-probe-proof",
            primal_integral=0.0,
            dual_integral=0.0,
            termination_reason="INFEASIBILITY_CERTIFIED_OPTIMUM",
            raw_obj_bound=float(lp_lower),
            fixing_breakdown=fix_bd,
            bound_trace=[(round(elapsed, 3), float(best_ub), float(best_ub))],
            terminal_residual_quotas=term_quota_diag,
            model_fingerprint=compute_model_fingerprint(m1),
        )

    # Decide Phase 4 strategy:
    # - With Dynamic Root-Separated Universal Clique-Cut RLT, we scale cleanly to n_active <= 105!
    # - If probing fixed < 40% of active apron flights AND Padberg cuts were added,
    #   solve IN-PLACE on m1 (keeping all Padberg cuts!) unless clique RLT is active.
    n_active = n - len(apron_fixed)
    want_clique_rlt = (
        use_clique_rlt
        and (
            contact_mode == "cuts"
            or (
                contact_mode == "auto"
                and (
                    (mode == "parallel-arm" and len(free_fids) <= 20 and n_active <= 105)
                    or (mode == "opposed-arm" and n_active <= 105)
                )
            )
        )
    )
    solve_in_place = (
        not want_clique_rlt
        and len(apron_fixed) == 0
        and len(free_fids) > int(0.6 * max(1, len(active_r_idx)))
        and (len(padberg_cuts_list) > 0 or total_remote > 0)
    )

    preprocess_time = perf_counter() - started

    # Helper to run Gurobi MIP with progress tracking + hard wall-clock termination!
    def run_mip_with_callback(model_mip, x_map, apron_set):
        progress: list[tuple[float, float, float]] = []
        best_cb = {"obj": float("inf"), "t": None}
        root_cb = {"t": None}

        def cb(cb_model, where):
            if perf_counter() >= hard_deadline:
                cb_model.terminate()
                return
            if where == GRB.Callback.MIP:
                rt = cb_model.cbGet(GRB.Callback.RUNTIME)
                inc = cb_model.cbGet(GRB.Callback.MIP_OBJBST)
                bnd = cb_model.cbGet(GRB.Callback.MIP_OBJBND)
                if not progress or (inc != progress[-1][1] or bnd != progress[-1][2]):
                    progress.append((rt, inc, bnd))
            elif where == GRB.Callback.MIPNODE and root_cb["t"] is None:
                if cb_model.cbGet(GRB.Callback.MIPNODE_NODCNT) <= 0.5:
                    root_cb["t"] = cb_model.cbGet(GRB.Callback.RUNTIME)
            elif where == GRB.Callback.MIPSOL:
                val = cb_model.cbGet(GRB.Callback.MIPSOL_OBJ)
                rt = cb_model.cbGet(GRB.Callback.RUNTIME)
                bnd = cb_model.cbGet(GRB.Callback.MIPSOL_OBJBND)
                if val < best_cb["obj"] - 1e-9:
                    best_cb["obj"] = val
                    best_cb["t"] = rt
                    progress.append((rt, val, bnd))

        model_mip.Params.TimeLimit = max(0.05, hard_deadline - perf_counter())
        # Use Barrier for root relaxation on dense RLT models (>= 70 free apron vars) so root LP never stalls!
        if full_y_enabled and len(free_fids) >= 70:
            model_mip.Params.Method = 2
            model_mip.Params.NodeMethod = 1
        else:
            model_mip.Params.Method = -1
        model_mip.optimize(cb)
        sol_assign = None
        if model_mip.SolCount > 0:
            sol_assign = {}
            for f in instance.flights:
                if f.id in apron_set:
                    sol_assign[f.id] = remote
                else:
                    chosen = [
                        g
                        for g in f.eligible_gates
                        if (f.id, g) in x_map and x_map[f.id, g].X > 0.5
                    ]
                    if len(chosen) != 1:
                        raise RuntimeError(f"invalid MIP solution for {f.id}: {chosen}")
                    sol_assign[f.id] = chosen[0]
        return sol_assign, progress, best_cb["t"], root_cb["t"]

    if solve_in_place:
        # Convert Phase 1 model to binary IN-PLACE, keeping every Padberg cut and fixing!
        for v in x1.values():
            v.VType = GRB.BINARY
        if best_assign is not None:
            for (fid, g), v in x1.items():
                v.Start = 1.0 if best_assign.get(fid) == g else 0.0
        for fid, val in fixed_r.items():
            x1[fid, remote].LB = x1[fid, remote].UB = float(val)
        m1.addConstr(obj1 >= lp_lower, name="phase1_lp_lb")
        route_label = f"metric-rlt-{mode}-inplace"
        mip_offset = perf_counter() - started
        pre_mip_ub = best_ub
        pre_mip_lb = lp_lower
        sol_assign, progress, mip_best_t, mip_root_t = run_mip_with_callback(m1, x1, set())
        final_model = m1
    else:
        # ------------------------------------------------------------------
        # PHASE 4: Build Exact Reduced MIP (eliminating apron_fixed & fixed y!)
        # ------------------------------------------------------------------
        m2 = gp.Model("metric_rlt_phase4", env=env)
        m2.Params.OutputFlag = 0
        m2.Params.Threads = threads
        m2.Params.Seed = seed
        m2.Params.MIPGap = 0.0
        m2.Params.MIPGapAbs = 0.0
        m2.Params.MIPFocus = mip_focus

        active_f = [f for f in instance.flights if f.id not in apron_fixed]
        x2: dict[tuple[str, str], Any] = {}
        # Start x2 continuous when running Dynamic Root-Separated Clique-Cut RLT!
        init_vtype = GRB.CONTINUOUS if want_clique_rlt else GRB.BINARY
        for f in active_f:
            elig = [g for g in f.eligible_gates if (g != remote or f.id in free_set)]
            for g in elig:
                v = m2.addVar(lb=0.0, ub=1.0, vtype=init_vtype, name=f"x[{f.id},{g}]")
                if not want_clique_rlt and best_assign is not None:
                    v.Start = 1.0 if best_assign.get(f.id) == g else 0.0
                x2[f.id, g] = v
            m2.addConstr(gp.quicksum(x2[f.id, g] for g in elig) == 1)

        # Cliques on active flights per terminal
        active_term_cliques: dict[str, tuple[int, list[tuple[str, ...]]]] = {}
        for term in sorted(axes):
            m_T = len(axes[term].gates)
            tfls = [f for f in active_f if str(f.terminal) == term]
            clqs = _maximal_terminal_cliques(tfls, instance.buffer)
            active_term_cliques[term] = (m_T, clqs)
            for g in axes[term].gates:
                for clq in clqs:
                    m2.addConstr(gp.quicksum(x2[fid, g] for fid in clq) <= 1)

        for term, lim in tlimits.items():
            rem_lim = rem_tlimits[term]
            t_free = free_by_term.get(term, [])
            # With no free variables a nonzero residual proves the reduced
            # problem infeasible. Retain that contradiction (0 == rem_lim).
            if t_free or rem_lim:
                m2.addConstr(gp.quicksum(x2[fid, remote] for fid in t_free) == rem_lim)
            if t_free:
                m_T, clqs = active_term_cliques[term]
                for clq in clqs:
                    if len(clq) > m_T:
                        m2.addConstr(
                            gp.quicksum(x2[fid, remote] for fid in clq if fid in free_set)
                            >= len(clq) - m_T
                        )

        # Reduced bilinear apron product y2[a, b] ONLY for pairs in free_set!
        y2: dict[tuple[str, str], Any] = {}
        for ia, a in enumerate(free_fids):
            for b in free_fids[ia + 1 :]:
                k1, k2 = (a, b) if a < b else (b, a)
                v = m2.addVar(lb=0.0, ub=1.0)
                y2[k1, k2] = v
                ra, rb = x2[k1, remote], x2[k2, remote]
                m2.addConstr(v <= ra)
                m2.addConstr(v <= rb)
                m2.addConstr(v >= ra + rb - 1.0)
        if use_apron_rlt and free_fids:
            for term, rem_lim in rem_tlimits.items():
                t_free = free_by_term.get(term, [])
                if not t_free:
                    continue
                for fid in free_fids:
                    if str(by_id[fid].terminal) == term:
                        m2.addConstr(
                            gp.quicksum(
                                y2[(fid, o) if fid < o else (o, fid)]
                                for o in t_free
                                if o != fid
                            )
                            == (rem_lim - 1) * x2[fid, remote]
                        )
                    else:
                        m2.addConstr(
                            gp.quicksum(
                                y2[(fid, o) if fid < o else (o, fid)] for o in t_free
                            )
                            == rem_lim * x2[fid, remote]
                        )
        # Carry over any Phase-1 Padberg cuts whose 3 flights are all still free!
        if free_fids and padberg_cuts_list:
            for kind, i, j, k in padberg_cuts_list:
                fi, fj, fk = fids[i], fids[j], fids[k]
                if fi in free_set and fj in free_set and fk in free_set:
                    yij = y2[(fi, fj) if fi < fj else (fj, fi)]
                    yik = y2[(fi, fk) if fi < fk else (fk, fi)]
                    yjk = y2[(fj, fk) if fj < fk else (fk, fj)]
                    if kind == 1:
                        m2.addConstr(yij + yik - yjk <= x2[fi, remote])
                    else:
                        m2.addConstr(
                            yij + yik + yjk
                            >= x2[fi, remote] + x2[fj, remote] + x2[fk, remote] - 1.0
                        )

        def r2_expr(fid: str):
            if fid in apron_fixed:
                return 1.0
            if fid in contact_fixed:
                return 0.0
            return x2[fid, remote]

        def rr2_expr(a: str, b: str):
            if a in apron_fixed and b in apron_fixed:
                return 1.0
            if a in contact_fixed or b in contact_fixed:
                return 0.0
            if a in apron_fixed:
                return x2[b, remote]
            if b in apron_fixed:
                return x2[a, remote]
            return y2[(a, b) if a < b else (b, a)]

        const2 = 0.0
        obj2 = gp.LinExpr()
        cross_pax_2 = {f.id: 0 for f in active_f}

        # Non-transfer costs
        for f in instance.flights:
            if f.id in apron_fixed:
                const2 += (
                    f.departing_passengers * instance.terminal_to_gate[remote]
                    + f.arriving_passengers * instance.gate_to_terminal[remote]
                )

        # Build cumulative right-side indicators R_cum[fid, cut] when clique RLT is active
        R_cum: dict[tuple[str, int], Any] = {}
        z_cut: dict[tuple[str, str, int], Any] = {}
        overlap_pairs: set[tuple[str, str]] = set()
        if want_clique_rlt:
            for term, (m_T, clqs) in active_term_cliques.items():
                for clq in clqs:
                    for ia, a in enumerate(clq):
                        for b in clq[ia + 1 :]:
                            overlap_pairs.add((a, b) if a < b else (b, a))
            for f in active_f:
                ax = axes[str(f.terminal)]
                for cut in range(len(ax.heights) - 1):
                    rv = m2.addVar(lb=0.0, ub=1.0)
                    m2.addConstr(
                        rv == gp.quicksum(x2[f.id, g] for g in ax.gates[cut + 1 :])
                    )
                    R_cum[f.id, cut] = rv

        def get_z2(a: str, b: str, cut: int):
            if a > b:
                a, b = b, a
            if (a, b, cut) not in z_cut:
                zv = m2.addVar(lb=0.0, ub=1.0)
                m2.addConstr(zv <= R_cum[a, cut])
                m2.addConstr(zv <= R_cum[b, cut])
                m2.addConstr(zv >= R_cum[a, cut] + R_cum[b, cut] - 1.0)
                z_cut[a, b, cut] = zv
            return z_cut[a, b, cut]

        cc_flow_transfers: list[tuple[str, str, int]] = []
        free_spine_transfers: list[tuple[str, str, int]] = []

        max_cuts_per_arm = max(len(ax.heights) - 1 for ax in layout.axes)
        disagg_nonov_ok = len(p_map) * max_cuts_per_arm <= 10000

        for (i, j), p in p_map.items():
            fi, fj = fids[i], fids[j]
            ti, tj = str(by_id[fi].terminal), str(by_id[fj].terminal)
            same_t = ti == tj

            if mode == "opposed-arm":
                # In opposed-arm, cross-terminal and apron-contact heights are ALWAYS purely linear!
                if not same_t:
                    if fi not in apron_fixed:
                        cross_pax_2[fi] += p
                    if fj not in apron_fixed:
                        cross_pax_2[fj] += p
                elif fi in apron_fixed and fj not in apron_fixed:
                    cross_pax_2[fj] += p
                elif fj in apron_fixed and fi not in apron_fixed:
                    cross_pax_2[fi] += p

                c0, c1, c2, c12 = apron_pair_coeffs(fi, fj, p)
                const2 += c0
                obj2 += c1 * r2_expr(fi) + c2 * r2_expr(fj) + c12 * rr2_expr(fi, fj)

                if same_t and fi not in apron_fixed and fj not in apron_fixed:
                    k = (fi, fj) if fi < fj else (fj, fi)
                    if want_clique_rlt and (k in overlap_pairs or disagg_nonov_ok):
                        ax = axes[ti]
                        for cut in range(len(ax.heights) - 1):
                            step = ax.heights[cut + 1] - ax.heights[cut]
                            zv = get_z2(k[0], k[1], cut)
                            obj2 += p * step * (
                                R_cum[k[0], cut] + R_cum[k[1], cut] - 2.0 * zv
                            )
                    else:
                        cc_flow_transfers.append((fi, fj, p))
            else:
                # Parallel-arm!
                if fi in apron_fixed or fj in apron_fixed:
                    # One is guaranteed APRON -> exact distance is apron_base * |r_i - r_j| (ZERO spine cost!)
                    a_base = apron_base[tj] if fi in apron_fixed else apron_base[ti]
                    ra, rb, rab = r2_expr(fi), r2_expr(fj), rr2_expr(fi, fj)
                    obj2 += p * a_base * (ra + rb - 2.0 * rab)
                elif fi in contact_fixed and fj in contact_fixed:
                    if not same_t:
                        const2 += p * cross_base
                    k = (fi, fj) if fi < fj else (fj, fi)
                    if want_clique_rlt and (k in overlap_pairs or disagg_nonov_ok):
                        ax = axes[ti]
                        for cut in range(len(ax.heights) - 1):
                            step = ax.heights[cut + 1] - ax.heights[cut]
                            zv = get_z2(k[0], k[1], cut)
                            obj2 += p * step * (
                                R_cum[k[0], cut] + R_cum[k[1], cut] - 2.0 * zv
                            )
                    else:
                        cc_flow_transfers.append((fi, fj, p))
                else:
                    c0, c1, c2, c12 = apron_pair_coeffs(fi, fj, p)
                    const2 += c0
                    obj2 += c1 * r2_expr(fi) + c2 * r2_expr(fj) + c12 * rr2_expr(fi, fj)
                    free_spine_transfers.append((fi, fj, p))

        # Add linear flight costs (non-transfer + opposed-arm cross heights)
        for f in active_f:
            cp = cross_pax_2[f.id]
            for g in f.eligible_gates:
                if (f.id, g) not in x2:
                    continue
                c = (
                    f.departing_passengers * instance.terminal_to_gate[g]
                    + f.arriving_passengers * instance.gate_to_terminal[g]
                    + cp * height_of[g]
                )
                if c:
                    obj2 += c * x2[f.id, g]

        # Pure 1D-line cut flow for remaining contact/same-terminal transfers
        if cc_flow_transfers:
            out_cc: dict[str, list[tuple[str, int]]] = {}
            for a, b, p in cc_flow_transfers:
                out_cc.setdefault(a, []).append((b, p))
            for orig, dests in out_cc.items():
                ax = axes[str(by_id[orig].terminal)]
                tot = sum(p for _, p in dests)
                for cut in range(len(ax.heights) - 1):
                    step = ax.heights[cut + 1] - ax.heights[cut]
                    fp = m2.addVar(lb=0.0, ub=float(tot))
                    fm = m2.addVar(lb=0.0, ub=float(tot))
                    sup = tot * gp.quicksum(
                        x2[orig, g] for g in ax.gates[cut + 1 :] if (orig, g) in x2
                    )
                    dem = gp.quicksum(
                        p * x2[dest, g]
                        for dest, p in dests
                        for g in axes[str(by_id[dest].terminal)].gates[cut + 1 :]
                        if (dest, g) in x2
                    )
                    m2.addConstr(fp - fm == sup - dem)
                    obj2 += step * (fp + fm)

        # Spine-Star flow ONLY for parallel-arm pairs involving free_set
        if free_spine_transfers:
            sample_ax = layout.axes[0]
            num_pos = len(sample_ax.heights)
            steps = [
                sample_ax.heights[c + 1] - sample_ax.heights[c]
                for c in range(num_pos - 1)
            ]
            gate_pos = {remote: "APRON"}
            for ax in layout.axes:
                for idx, g in enumerate(ax.gates):
                    gate_pos[g] = idx
            nodes = list(range(num_pos)) + ["APRON"]
            arcs = (
                [(c, c + 1, float(steps[c])) for c in range(num_pos - 1)]
                + [(c + 1, c, float(steps[c])) for c in range(num_pos - 1)]
                + [(c, "APRON", half_span) for c in range(num_pos)]
                + [("APRON", c, half_span) for c in range(num_pos)]
            )
            out_ff: dict[str, list[tuple[str, int]]] = {}
            for a, b, p in free_spine_transfers:
                out_ff.setdefault(a, []).append((b, p))
            for orig, dests in out_ff.items():
                tot = sum(p for _, p in dests)
                fv = {(u, v): m2.addVar(lb=0.0, ub=float(tot)) for (u, v, _) in arcs}
                for (u, v, w) in arcs:
                    obj2 += w * fv[u, v]
                for node in nodes:
                    out_f = gp.quicksum(fv[u, v] for (u, v, _) in arcs if u == node)
                    in_f = gp.quicksum(fv[u, v] for (u, v, _) in arcs if v == node)
                    sup = gp.quicksum(
                        tot * x2[orig, g]
                        for g in by_id[orig].eligible_gates
                        if (orig, g) in x2 and gate_pos[g] == node
                    )
                    dem = gp.quicksum(
                        p * x2[dest, g]
                        for dest, p in dests
                        for g in by_id[dest].eligible_gates
                        if (dest, g) in x2 and gate_pos[g] == node
                    )
                    m2.addConstr(out_f - in_f == sup - dem)

        obj2 += const2
        m2.setObjective(obj2, GRB.MINIMIZE)

        # Dynamic Root-Separated Universal Left+Right Clique-Cut RLT + 2nd-Pass RC Fixing!
        if want_clique_rlt:
            sep_started = perf_counter()
            sep_budget = min(9.0, max(0.8, (hard_deadline - perf_counter()) * 0.18))
            m2.Params.TimeLimit = max(0.2, min(sep_budget, hard_deadline - perf_counter()))
            if full_y_enabled and len(free_fids) >= 70:
                m2.Params.Method = 2
            m2.optimize()

            added_clq_keys: set[tuple[str, int, int, str, str]] = set()
            if m2.Status == GRB.OPTIMAL:
                cur_m2_lp = float(m2.ObjVal)
                lp_lower = max(lp_lower, ceil(cur_m2_lp - 1e-5))
                m2.Params.Method = 1  # Fast dual-simplex warm-starts across rounds!
                for _sep_round in range(6 if use_clique_cuts_sep else 0):
                    if best_ub is not None and lp_lower >= best_ub:
                        break
                    if perf_counter() - sep_started >= sep_budget or perf_counter() >= hard_deadline:
                        break
                    R_val = {k: float(v.X) for k, v in R_cum.items()}
                    r_val = {
                        f.id: (0.0 if f.id in contact_fixed else float(x2[f.id, remote].X))
                        for f in active_f
                    }
                    y_val = {k: float(v.X) for k, v in y2.items()}
                    z_val = {k: float(v.X) for k, v in z_cut.items()}

                    def _rr_val(a: str, b: str) -> float:
                        if a in contact_fixed or b in contact_fixed:
                            return 0.0
                        return y_val[(a, b) if a < b else (b, a)]

                    def _z_lb_val(a: str, b: str, c_idx: int) -> float:
                        k_z = (a, b, c_idx) if a < b else (b, a, c_idx)
                        if k_z in z_val:
                            return z_val[k_z]
                        v_lb = R_val[a, c_idx] + R_val[b, c_idx] - 1.0
                        return v_lb if v_lb > 0.0 else 0.0

                    violated: list[tuple[float, str, str, int, tuple[str, ...], int, str, int]] = []
                    for term, (m_T, clqs) in active_term_cliques.items():
                        n_c = len(axes[term].heights) - 1
                        for clq_idx, clq in enumerate(clqs):
                            q_sz = len(clq)
                            if q_sz < 3:
                                continue
                            for cut in range(n_c):
                                right_cap = m_T - 2 - cut
                                check_r = q_sz - 1 > right_cap
                                check_l = q_sz > cut + 1
                                if not check_r and not check_l:
                                    continue
                                for fi in clq:
                                    r_fi_c = R_val[fi, cut]
                                    if check_r and r_fi_c > 1e-4:
                                        key_r = (term, clq_idx, cut, fi, "R")
                                        if key_r not in added_clq_keys:
                                            lhs_r = sum(
                                                _z_lb_val(fi, fj, cut)
                                                for fj in clq
                                                if fj != fi
                                            )
                                            viol_r = lhs_r - right_cap * r_fi_c
                                            if viol_r > 1e-2:
                                                violated.append(
                                                    (viol_r, "R", term, clq_idx, clq, cut, fi, right_cap)
                                                )
                                    if check_l:
                                        l_fi_c = 1.0 - r_fi_c - r_val[fi]
                                        if l_fi_c > 1e-4:
                                            key_l = (term, clq_idx, cut, fi, "L")
                                            if key_l not in added_clq_keys:
                                                lhs_l = sum(
                                                    _z_lb_val(fi, fj, cut)
                                                    + _rr_val(fi, fj)
                                                    - R_val[fj, cut]
                                                    - r_val[fj]
                                                    for fj in clq
                                                    if fj != fi
                                                )
                                                rhs_l = (cut + 1 - q_sz) * l_fi_c
                                                viol_l = lhs_l - rhs_l
                                                if viol_l > 1e-2:
                                                    violated.append(
                                                        (viol_l, "L", term, clq_idx, clq, cut, fi, right_cap)
                                                    )
                    if not violated:
                        break
                    violated.sort(key=lambda item: item[0], reverse=True)
                    for _, side, term, clq_idx, clq, cut, fi, right_cap in violated[:350]:
                        added_clq_keys.add((term, clq_idx, cut, fi, side))
                        others = [fj for fj in clq if fj != fi]
                        if side == "R":
                            m2.addConstr(
                                gp.quicksum(get_z2(fi, fj, cut) for fj in others)
                                <= right_cap * R_cum[fi, cut]
                            )
                        else:
                            q_sz = len(clq)
                            m2.addConstr(
                                gp.quicksum(
                                    get_z2(fi, fj, cut)
                                    + rr2_expr(fi, fj)
                                    - R_cum[fj, cut]
                                    - r2_expr(fj)
                                    for fj in others
                                )
                                <= (cut + 1 - q_sz) * (1.0 - R_cum[fi, cut] - r2_expr(fi))
                            )
                    rem_sep = min(
                        sep_budget - (perf_counter() - sep_started) + 1.0,
                        hard_deadline - perf_counter(),
                    )
                    if rem_sep <= 0.1:
                        break
                    m2.Params.TimeLimit = rem_sep
                    m2.optimize()
                    if m2.Status != GRB.OPTIMAL:
                        break
                    prev_m2_lp = cur_m2_lp
                    cur_m2_lp = float(m2.ObjVal)
                    lp_lower = max(lp_lower, ceil(cur_m2_lp - 1e-5))
                    if cur_m2_lp - prev_m2_lp < max(0.5, 1e-4 * abs(cur_m2_lp)):
                        break

                # Second-pass zero-cost reduced-cost fixing on individual gate binaries x2[fid, g]!
                # Uses strict > best_ub + 1e-3 so best_assign stays feasible as MIPStart.
                if m2.Status == GRB.OPTIMAL and best_ub is not None and lp_lower < best_ub:
                    lp_m2_final = float(m2.ObjVal)
                    for (fid, g), v in x2.items():
                        if best_assign is not None and best_assign.get(fid) == g:
                            continue
                        if v.X < 1e-6 and lp_m2_final + v.RC > best_ub + 1e-3:
                            v.UB = 0.0
                            if g == remote:
                                rc_apron_p2_fixed += 1
                            else:
                                rc_gate_fixed += 1

            # Check if dynamic Clique-Cut RLT proved optimality right at Root LP (or via infeasibility after UB-1 probing)!
            if best_ub is not None and (lp_lower >= best_ub or m2.Status == GRB.INFEASIBLE):
                if not _is_feasible(instance, best_assign) or _terminal_remote_counts(instance, best_assign) != tlimits:
                    raise RuntimeError("Root-proof incumbent failed feasibility or terminal quota validation")
                elapsed = perf_counter() - started
                obj_bd = ev.evaluate(best_assign)
                fix_bd = {
                    "zero_quota": zero_quota_fixed,
                    "rc_apron": rc_apron_fixed,
                    "probe_apron": probe_apron_fixed,
                    "rc_gate": rc_gate_fixed,
                    "rc_apron_p2": rc_apron_p2_fixed,
                }
                return MIPSolution(
                    status="OPTIMUM",
                    objective=obj_bd,
                    assignments=best_assign,
                    lower_bound=best_ub,
                    upper_bound=best_ub,
                    variables=m2.NumVars,
                    constraints=m2.NumConstrs,
                    time_to_best=time_to_best,
                    time_to_proof=elapsed,
                    gurobi_time=elapsed,
                    remote_optimum=instance.remote_limit,
                    mip_gap=0.0,
                    remote_lower_bound=instance.remote_limit,
                    remote_upper_bound=instance.remote_limit,
                    heuristic_method=heuristic_method,
                    heuristic_time=heuristic_time,
                    preprocess_time=elapsed,
                    mip_formulation=f"metric-rlt-{mode}",
                    conflict_form="clique",
                    clique_count=clique_count,
                    model_build_time=model_build_time,
                    root_relaxation_time=perf_counter() - sep_started,
                    fixing_count=fixing_count,
                    selected_route=f"metric-rlt-{mode}-clqrlt-rootproof",
                    primal_integral=0.0,
                    dual_integral=0.0,
                    termination_reason=(
                        "INFEASIBILITY_CERTIFIED_OPTIMUM"
                        if m2.Status == GRB.INFEASIBLE
                        else "ROOT_CLQ_RLT_PROOF"
                    ),
                    raw_obj_bound=(
                        float(m2.ObjVal)
                        if m2.Status == GRB.OPTIMAL
                        else float(lp_lower)
                    ),
                    fixing_breakdown=fix_bd,
                    bound_trace=[(round(elapsed, 3), float(best_ub), float(best_ub))],
                    terminal_residual_quotas=term_quota_diag,
                    model_fingerprint=compute_model_fingerprint(m2),
                )

            # Convert x2 to binary and load warm-start before Branch-and-Bound!
            for (fid, g), v in x2.items():
                v.VType = GRB.BINARY
                if best_assign is not None:
                    v.Start = 1.0 if best_assign.get(fid) == g else 0.0

        m2.addConstr(obj2 >= lp_lower, name="phase1_lp_lb")

        route_label = (
            f"metric-rlt-{mode}-clqrlt" if want_clique_rlt else f"metric-rlt-{mode}-flow"
        )
        preprocess_time = perf_counter() - started
        mip_offset = preprocess_time
        pre_mip_ub = best_ub
        pre_mip_lb = lp_lower
        sol_assign, progress, mip_best_t, mip_root_t = run_mip_with_callback(
            m2, x2, apron_fixed
        )
        final_model = m2

    elapsed = perf_counter() - started
    if sol_assign is not None:
        if not _is_feasible(instance, sol_assign) or _terminal_remote_counts(instance, sol_assign) != tlimits:
            raise RuntimeError("Reduced model returned an infeasible gate plan or violated a terminal quota")
        cand_obj = ev.evaluate(sol_assign)
        if best_ub is None or cand_obj.total < best_ub:
            best_ub = cand_obj.total
            best_assign = sol_assign
            if mip_best_t is not None:
                time_to_best = mip_offset + mip_best_t
            else:
                time_to_best = elapsed

    infeasible_certified = (
        final_model.Status == GRB.INFEASIBLE and best_ub is not None
    )
    raw_obj_bound = (
        float(final_model.ObjBound)
        if not infeasible_certified and isfinite(final_model.ObjBound)
        else float(lp_lower)
    )
    solver_lb = (
        best_ub
        if infeasible_certified
        else (
            ceil(final_model.ObjBound - 1e-5)
            if isfinite(final_model.ObjBound)
            else lp_lower
        )
    )
    final_lb = max(walking_lower_bound, lp_lower, solver_lb)
    if best_ub is not None:
        final_lb = min(final_lb, best_ub)

    optimal = (
        best_ub is not None
        and (
            final_model.Status == GRB.OPTIMAL
            or infeasible_certified
            or final_lb >= best_ub
        )
    )
    status = "OPTIMUM" if optimal else "TIME_LIMIT"
    if best_assign is not None:
        if not _is_feasible(instance, best_assign) or _terminal_remote_counts(instance, best_assign) != tlimits:
            raise RuntimeError("Final gate plan failed feasibility or terminal quota validation")
    obj_final = ev.evaluate(best_assign) if best_assign else None
    primal_int, dual_int = _progress_integrals(
        progress,
        final_model.Runtime,
        float(best_ub) if best_ub is not None else float("inf"),
        float(final_lb),
    )
    # Build strictly causal timestamped bound_trace (zero look-ahead)
    trace = _build_causal_trace(
        mip_offset,
        float(pre_mip_lb),
        float(pre_mip_ub) if pre_mip_ub is not None else None,
        progress,
        elapsed,
        float(final_lb),
        float(best_ub) if best_ub is not None else None,
    )
    fix_bd = {
        "zero_quota": zero_quota_fixed,
        "rc_apron": rc_apron_fixed,
        "probe_apron": probe_apron_fixed,
        "rc_gate": rc_gate_fixed,
        "rc_apron_p2": rc_apron_p2_fixed,
    }
    term_reason = (
        "INFEASIBILITY_CERTIFIED_OPTIMUM"
        if infeasible_certified
        else ("OPTIMAL" if optimal else "TIME_LIMIT")
    )
    return MIPSolution(
        status=status,
        objective=obj_final,
        assignments=best_assign or {},
        lower_bound=final_lb,
        upper_bound=best_ub,
        variables=final_model.NumVars,
        constraints=final_model.NumConstrs,
        time_to_best=time_to_best,
        time_to_proof=(elapsed if optimal else None),
        gurobi_time=final_model.Runtime + root_lp_time,
        remote_optimum=instance.remote_limit,
        mip_gap=(
            0.0
            if optimal
            else (
                (best_ub - final_lb) / max(1, abs(best_ub))
                if best_ub is not None
                else None
            )
        ),
        remote_lower_bound=instance.remote_limit,
        remote_upper_bound=instance.remote_limit,
        heuristic_method=heuristic_method,
        heuristic_time=heuristic_time,
        preprocess_time=preprocess_time,
        mip_formulation=f"metric-rlt-{mode}",
        conflict_form="clique",
        clique_count=clique_count,
        model_build_time=model_build_time,
        root_relaxation_time=root_lp_time if mip_root_t is None else mip_root_t,
        fixing_count=fixing_count,
        selected_route=route_label,
        primal_integral=primal_int,
        dual_integral=dual_int,
        termination_reason=term_reason,
        raw_obj_bound=raw_obj_bound,
        fixing_breakdown=fix_bd,
        bound_trace=trace,
        terminal_residual_quotas=term_quota_diag,
        model_fingerprint=compute_model_fingerprint(final_model),
    )


def _decode_class_assignment(
    instance: AGAPInstance,
    gate_classes: GateClassStructure,
    class_choice: dict[str, int],
) -> dict[str, str]:
    """Exact greedy interval coloring inside each identical-gate equivalence class."""

    assign: dict[str, str] = {}
    by_class: dict[int, list[Flight]] = {}
    for f in instance.flights:
        by_class.setdefault(class_choice[f.id], []).append(f)
    unlimited = {g.id for g in instance.gates if g.unlimited}
    for c_idx, fls in by_class.items():
        gates = gate_classes.classes[c_idx]
        if len(gates) == 1 or gates[0] in unlimited:
            for f in fls:
                assign[f.id] = gates[0]
            continue
        nonempty: list[Flight] = []
        for f in fls:
            if f.departure + instance.buffer <= f.arrival:
                assign[f.id] = gates[0]
            else:
                nonempty.append(f)
        ordered = sorted(nonempty, key=lambda f: (f.arrival, f.departure, f.id))
        # Min-heap of (available_time, gate_id) gives genuine O(n log n) exact coloring!
        heap: list[tuple[int, str]] = [(-1, g) for g in gates]
        heapq.heapify(heap)
        for f in ordered:
            avail_t, chosen = heapq.heappop(heap)
            if avail_t > f.arrival:
                raise RuntimeError("class assignment violates interval capacity")
            assign[f.id] = chosen
            heapq.heappush(heap, (f.departure + instance.buffer, chosen))
    return assign


def generate_zone_warm_start(
    instance: AGAPInstance,
    structure: DistanceStructure | None = None,
    *,
    seed: int = 1,
    timeout_ifs: float = 1.0,
    timeout_ls: float = 1.5,
) -> tuple[dict[str, str] | None, int | None, float]:
    """Generate a deterministic zone-IFS + FastLocalSearch feasible schedule.

    Returns ``(assignments, objective_total, elapsed_seconds)``.
    """
    started = perf_counter()
    if structure is None:
        structure = analyze_distance_structure(instance)
    if structure.zone_structure is None:
        return None, None, perf_counter() - started
    zs = structure.zone_structure
    gc = zs.gate_classes
    n_cls = len(gc.classes)
    gp, GRB = _gurobi()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    elig_cls: dict[str, list[int]] = {}
    for f in instance.flights:
        elig_set = set(f.eligible_gates)
        elig_cls[f.id] = [
            c for c in range(n_cls) if gc.representatives[c] in elig_set
        ]
    clqs = _maximal_terminal_cliques(list(instance.flights), instance.buffer)
    inc = {f.id: 0 for f in instance.flights}
    outg = {f.id: 0 for f in instance.flights}
    for tr in instance.transfers:
        outg[tr.origin] += tr.passengers
        inc[tr.destination] += tr.passengers

    m_ifs = gp.Model("zone_ifs", env=env)
    m_ifs.Params.OutputFlag = 0
    m_ifs.Params.Threads = 1
    m_ifs.Params.Seed = seed
    m_ifs.Params.TimeLimit = max(0.1, timeout_ifs)
    xi = {
        (f.id, c): m_ifs.addVar(vtype=GRB.BINARY)
        for f in instance.flights
        for c in elig_cls[f.id]
    }
    for f in instance.flights:
        m_ifs.addConstr(gp.quicksum(xi[f.id, c] for c in elig_cls[f.id]) == 1)
    for c in range(n_cls):
        cap = gc.capacities[c]
        for clq in clqs:
            sub = [fid for fid in clq if (fid, c) in xi]
            if len(sub) > cap:
                m_ifs.addConstr(gp.quicksum(xi[fid, c] for fid in sub) <= cap)
    m_ifs.setObjective(
        gp.quicksum(
            (
                (f.departing_passengers + inc[f.id]) * zs.e_in[gc.representatives[c]]
                + (f.arriving_passengers + outg[f.id]) * zs.e_out[gc.representatives[c]]
            )
            * xi[f.id, c]
            for f in instance.flights
            for c in elig_cls[f.id]
        ),
        GRB.MINIMIZE,
    )
    m_ifs.optimize()
    if m_ifs.SolCount == 0:
        return None, None, perf_counter() - started
    cls_init = {
        f.id: next(c for c in elig_cls[f.id] if xi[f.id, c].X > 0.5)
        for f in instance.flights
    }
    raw_init = _decode_class_assignment(instance, gc, cls_init)
    warm_ub, warm_assign = _fast_local_search(
        instance,
        raw_init,
        max_time=max(0.1, timeout_ls),
    )
    return warm_assign, warm_ub, perf_counter() - started


def _solve_zone_residual_mip(
    instance: AGAPInstance,
    structure: DistanceStructure,
    *,
    timeout: float,
    threads: int,
    seed: int,
    mip_focus: int,
    walking_lower_bound: int,
    warm_start: dict[str, str] | None = None,
    hard_deadline_override: float | None = None,
) -> MIPSolution:
    """Exact Gate-Class + Zone-Residual MIP (e.g. Incheon Airport ICN)."""

    started = perf_counter()
    # Hard wall-clock deadline with generous margin for large-scale root LP/crossover teardown!
    hard_deadline = (
        hard_deadline_override
        if hard_deadline_override is not None
        else started + max(0.2, timeout - min(4.0, 0.10 * timeout))
    )
    gp, GRB = _gurobi()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    assert structure.zone_structure is not None
    zs = structure.zone_structure
    gc = zs.gate_classes
    n_cls = len(gc.classes)
    n_zones = len(zs.zones)

    m = gp.Model("zone_residual_mip", env=env)
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    m.Params.Seed = seed
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.0
    m.Params.MIPFocus = mip_focus

    # Eligible classes per flight
    elig_cls: dict[str, list[int]] = {}
    for f in instance.flights:
        elig_set = set(f.eligible_gates)
        elig_cls[f.id] = [
            c for c in range(n_cls) if gc.representatives[c] in elig_set
        ]

    x = {
        (f.id, c): m.addVar(vtype=GRB.BINARY)
        for f in instance.flights
        for c in elig_cls[f.id]
    }
    for f in instance.flights:
        m.addConstr(gp.quicksum(x[f.id, c] for c in elig_cls[f.id]) == 1)

    clqs = _maximal_terminal_cliques(list(instance.flights), instance.buffer)
    clique_count = 0
    for c in range(n_cls):
        cap = gc.capacities[c]
        for clq in clqs:
            sub = [fid for fid in clq if (fid, c) in x]
            if len(sub) > cap:
                m.addConstr(gp.quicksum(x[fid, c] for fid in sub) <= cap)
                clique_count += 1

    # Zone indicators Z[f, z]
    Z = {(f.id, z): m.addVar(lb=0.0, ub=1.0) for f in instance.flights for z in range(n_zones)}
    for f in instance.flights:
        for z in range(n_zones):
            m.addConstr(
                Z[f.id, z]
                == gp.quicksum(x[f.id, c] for c in zs.zones[z] if (f.id, c) in x)
            )

    inc = {f.id: 0 for f in instance.flights}
    outg = {f.id: 0 for f in instance.flights}
    out_map: dict[str, list[tuple[str, int]]] = {}
    for tr in instance.transfers:
        outg[tr.origin] += tr.passengers
        inc[tr.destination] += tr.passengers
        out_map.setdefault(tr.origin, []).append((tr.destination, tr.passengers))

    obj = gp.LinExpr()
    for f in instance.flights:
        for c in elig_cls[f.id]:
            rep = gc.representatives[c]
            cost = (
                (f.departing_passengers + inc[f.id]) * zs.e_in[rep]
                + (f.arriving_passengers + outg[f.id]) * zs.e_out[rep]
            )
            if cost:
                obj += cost * x[f.id, c]

    # Compact n_zones x n_zones passenger flow per origin flight!
    for orig, dests in out_map.items():
        tot = sum(p for _, p in dests)
        w = {
            (z1, z2): m.addVar(lb=0.0, ub=float(tot))
            for z1 in range(n_zones)
            for z2 in range(n_zones)
        }
        for z1 in range(n_zones):
            for z2 in range(n_zones):
                r_cost = zs.residual[z1][z2]
                if r_cost:
                    obj += r_cost * w[z1, z2]
        for z1 in range(n_zones):
            m.addConstr(
                gp.quicksum(w[z1, z2] for z2 in range(n_zones)) == tot * Z[orig, z1]
            )
        for z2 in range(n_zones):
            m.addConstr(
                gp.quicksum(w[z1, z2] for z1 in range(n_zones))
                == gp.quicksum(p * Z[dest, z2] for dest, p in dests)
            )

    if walking_lower_bound > 0:
        m.addConstr(obj >= walking_lower_bound, name="analytical_lb")
    m.setObjective(obj, GRB.MINIMIZE)

    # Fast IFS' + incremental local search warm start on gate classes (< 1.5s)
    ev = MaxSATModel(instance)
    warm_assign: dict[str, str] | None = None
    warm_ub: int | None = None
    h_started = perf_counter()
    if warm_start is not None:
        warm_assign = dict(warm_start)
        warm_ub = ev.evaluate(warm_assign).total
        for f in instance.flights:
            wc = gc.gate_to_class[warm_assign[f.id]]
            for c in elig_cls[f.id]:
                x[f.id, c].Start = 1.0 if c == wc else 0.0
    elif hard_deadline - perf_counter() > 1.0:
        m_ifs = gp.Model("zone_ifs", env=env)
        m_ifs.Params.OutputFlag = 0
        m_ifs.Params.Threads = 1
        m_ifs.Params.Seed = seed
        m_ifs.Params.TimeLimit = min(1.0, max(0.2, (hard_deadline - perf_counter()) * 0.05))
        xi = {
            (f.id, c): m_ifs.addVar(vtype=GRB.BINARY)
            for f in instance.flights
            for c in elig_cls[f.id]
        }
        for f in instance.flights:
            m_ifs.addConstr(gp.quicksum(xi[f.id, c] for c in elig_cls[f.id]) == 1)
        for c in range(n_cls):
            cap = gc.capacities[c]
            for clq in clqs:
                sub = [fid for fid in clq if (fid, c) in xi]
                if len(sub) > cap:
                    m_ifs.addConstr(gp.quicksum(xi[fid, c] for fid in sub) <= cap)
        m_ifs.setObjective(
            gp.quicksum(
                (
                    (f.departing_passengers + inc[f.id]) * zs.e_in[gc.representatives[c]]
                    + (f.arriving_passengers + outg[f.id]) * zs.e_out[gc.representatives[c]]
                )
                * xi[f.id, c]
                for f in instance.flights
                for c in elig_cls[f.id]
            ),
            GRB.MINIMIZE,
        )
        m_ifs.optimize()
        if m_ifs.SolCount > 0:
            cls_init = {
                f.id: next(c for c in elig_cls[f.id] if xi[f.id, c].X > 0.5)
                for f in instance.flights
            }
            raw_init = _decode_class_assignment(instance, gc, cls_init)
            warm_ub, warm_assign = _fast_local_search(
                instance,
                raw_init,
                max_time=min(1.5, max(0.2, (hard_deadline - perf_counter()) * 0.05)),
            )
            for f in instance.flights:
                wc = gc.gate_to_class[warm_assign[f.id]]
                for c in elig_cls[f.id]:
                    x[f.id, c].Start = 1.0 if c == wc else 0.0
    heuristic_time = perf_counter() - h_started
    model_fp = compute_model_fingerprint(m)
    build_t = perf_counter() - started

    progress: list[tuple[float, float, float]] = []
    best_cb = {"obj": float("inf"), "t": None}
    root_cb = {"t": None}

    def cb(cb_model, where):
        if perf_counter() >= hard_deadline:
            cb_model.terminate()
            return
        if where == GRB.Callback.MIP:
            rt = cb_model.cbGet(GRB.Callback.RUNTIME)
            inc_v = cb_model.cbGet(GRB.Callback.MIP_OBJBST)
            bnd_v = cb_model.cbGet(GRB.Callback.MIP_OBJBND)
            if not progress or (inc_v != progress[-1][1] or bnd_v != progress[-1][2]):
                progress.append((rt, inc_v, bnd_v))
        elif where == GRB.Callback.MIPNODE and root_cb["t"] is None:
            if cb_model.cbGet(GRB.Callback.MIPNODE_NODCNT) <= 0.5:
                root_cb["t"] = cb_model.cbGet(GRB.Callback.RUNTIME)
        elif where == GRB.Callback.MIPSOL:
            val = cb_model.cbGet(GRB.Callback.MIPSOL_OBJ)
            rt = cb_model.cbGet(GRB.Callback.RUNTIME)
            bnd = cb_model.cbGet(GRB.Callback.MIPSOL_OBJBND)
            if val < best_cb["obj"] - 1e-9:
                best_cb["obj"] = val
                best_cb["t"] = rt
                progress.append((rt, val, bnd))

    m.Params.TimeLimit = max(0.05, hard_deadline - perf_counter())
    if perf_counter() < hard_deadline:
        m.optimize(cb)
    elapsed = perf_counter() - started
    first_lp_bound_time: float | None = None
    for rt, _, bnd_v in progress:
        if isfinite(bnd_v) and float(bnd_v) > walking_lower_bound + 1e-6:
            first_lp_bound_time = round(build_t + max(0.0, float(rt)), 4)
            break

    def _safe_obj_bound(m_obj: Any) -> float:
        try:
            val = float(m_obj.ObjBound)
            return val if isfinite(val) else float("-inf")
        except Exception:
            return float("-inf")

    assign: dict[str, str] = dict(warm_assign) if warm_assign is not None else {}
    objective = ev.evaluate(assign) if assign else None
    ub = objective.total if objective is not None else None
    if m.SolCount > 0:
        cls_choice = {
            f.id: next(c for c in elig_cls[f.id] if x[f.id, c].X > 0.5)
            for f in instance.flights
        }
        cand = _decode_class_assignment(instance, gc, cls_choice)
        cand_obj = ev.evaluate(cand)
        if ub is None or cand_obj.total < ub:
            assign = cand
            objective = cand_obj
            ub = cand_obj.total

    obj_bnd = _safe_obj_bound(m)
    raw_obj_bound = (
        obj_bnd if isfinite(obj_bnd) else float(walking_lower_bound)
    )
    lb = (
        max(walking_lower_bound, ceil(obj_bnd - 1e-5))
        if isfinite(obj_bnd)
        else walking_lower_bound
    )
    if ub is not None:
        lb = min(lb, ub)
    optimal = ub is not None and (m.Status == GRB.OPTIMAL or lb >= ub)
    grb_rt = float(getattr(m, "Runtime", 0.0) or 0.0)
    primal_int, dual_int = _progress_integrals(
        progress, grb_rt, float(ub) if ub is not None else float("inf"), float(lb)
    )
    trace = _build_causal_trace(
        build_t,
        float(walking_lower_bound),
        float(warm_ub) if warm_ub is not None else None,
        progress,
        elapsed,
        float(lb),
        float(ub) if ub is not None else None,
    )
    term_reason = (
        "OPTIMAL"
        if optimal
        else ("INTERRUPTED" if m.Status == GRB.INTERRUPTED else "TIME_LIMIT")
    )
    return MIPSolution(
        status="OPTIMUM" if optimal else "TIME_LIMIT",
        objective=objective,
        assignments=assign,
        lower_bound=lb,
        upper_bound=ub,
        variables=m.NumVars,
        constraints=m.NumConstrs,
        time_to_best=(
            build_t
            if (best_cb["t"] is None and warm_ub is not None)
            else (None if best_cb["t"] is None else build_t + best_cb["t"])
        ),
        time_to_proof=(elapsed if optimal else None),
        gurobi_time=grb_rt,
        remote_optimum=instance.remote_limit,
        mip_gap=(0.0 if optimal else ((ub - lb) / max(1, abs(ub)) if ub else None)),
        remote_lower_bound=instance.remote_limit,
        remote_upper_bound=instance.remote_limit,
        heuristic_method=(
            "external-warm-start"
            if warm_start is not None
            else ("zone-ifs+fast-ls" if warm_ub is not None else None)
        ),
        heuristic_time=heuristic_time,
        preprocess_time=build_t,
        mip_formulation="metric-rlt-zone-residual",
        conflict_form="clique",
        clique_count=clique_count,
        model_build_time=build_t,
        root_relaxation_time=root_cb["t"],
        selected_route="metric-rlt-zone-residual",
        primal_integral=primal_int,
        dual_integral=dual_int,
        termination_reason=term_reason,
        raw_obj_bound=raw_obj_bound,
        bound_trace=trace,
        model_fingerprint=model_fp,
        first_lp_bound_time=first_lp_bound_time,
    )


def solve_gate_class_flow_mip(
    instance: AGAPInstance,
    *,
    timeout: float = 60.0,
    threads: int = 1,
    seed: int = 1,
    mip_focus: int = 0,
    walking_lower_bound: int | None = None,
    warm_start: dict[str, str] | None = None,
    hard_deadline_override: float | None = None,
) -> MIPSolution:
    """Exact Gate-Class-Only Flow MIP (q-class binaries + q x q class-pair flows, NO zone contraction).

    Used as the intermediate causal control between physical-gate FC (m^2 flows/origin)
    and Zone-Residual MD-RLT (Z^2 flows/origin) on zero-apron unit-capacity networks.
    """

    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if (
        instance.remote_gates
        or instance.forbidden_pairs
        or any(g.unlimited for g in instance.gates)
    ):
        raise ValueError(
            "solve_gate_class_flow_mip requires zero remote gates, no forbidden pairs, "
            "and unit-capacity contact gates"
        )
    if walking_lower_bound is None:
        walking_lower_bound = compute_bound_report(instance).walking_lb

    started = perf_counter()
    hard_deadline = (
        hard_deadline_override
        if hard_deadline_override is not None
        else started + max(0.2, timeout - min(4.0, 0.10 * timeout))
    )
    gp, GRB = _gurobi()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    gc = compute_gate_classes(instance)
    n_cls = len(gc.classes)
    reps = gc.representatives

    m = gp.Model("gate_class_flow_mip", env=env)
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    m.Params.Seed = seed
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.0
    m.Params.MIPFocus = mip_focus

    elig_cls: dict[str, list[int]] = {}
    for f in instance.flights:
        elig_set = set(f.eligible_gates)
        elig_cls[f.id] = [c for c in range(n_cls) if reps[c] in elig_set]

    x = {
        (f.id, c): m.addVar(vtype=GRB.BINARY)
        for f in instance.flights
        for c in elig_cls[f.id]
    }
    for f in instance.flights:
        m.addConstr(gp.quicksum(x[f.id, c] for c in elig_cls[f.id]) == 1)

    clqs = _maximal_terminal_cliques(list(instance.flights), instance.buffer)
    clique_count = 0
    for c in range(n_cls):
        cap = gc.capacities[c]
        for clq in clqs:
            sub = [fid for fid in clq if (fid, c) in x]
            if len(sub) > cap:
                m.addConstr(gp.quicksum(x[fid, c] for fid in sub) <= cap)
                clique_count += 1

    out_map: dict[str, list[tuple[str, int]]] = {}
    for tr in instance.transfers:
        out_map.setdefault(tr.origin, []).append((tr.destination, tr.passengers))

    obj = gp.LinExpr()
    for f in instance.flights:
        for c in elig_cls[f.id]:
            rep = reps[c]
            cost = (
                f.departing_passengers * instance.terminal_to_gate[rep]
                + f.arriving_passengers * instance.gate_to_terminal[rep]
            )
            if cost:
                obj += cost * x[f.id, c]

    # Full q x q class-to-class passenger flow per origin (no zone-residual contraction)
    for orig, dests in out_map.items():
        tot = sum(p for _, p in dests)
        src_cls = elig_cls[orig]
        dst_cls = sorted({c for dest, _ in dests for c in elig_cls[dest]})
        w = {
            (c1, c2): m.addVar(lb=0.0, ub=float(tot))
            for c1 in src_cls
            for c2 in dst_cls
        }
        for c1 in src_cls:
            r1 = reps[c1]
            for c2 in dst_cls:
                d_val = instance.gate_to_gate[r1][reps[c2]]
                if d_val:
                    obj += d_val * w[c1, c2]
        for c1 in src_cls:
            m.addConstr(
                gp.quicksum(w[c1, c2] for c2 in dst_cls) == tot * x[orig, c1]
            )
        for c2 in dst_cls:
            m.addConstr(
                gp.quicksum(w[c1, c2] for c1 in src_cls)
                == gp.quicksum(
                    p * x[dest, c2] for dest, p in dests if (dest, c2) in x
                )
            )

    if walking_lower_bound > 0:
        m.addConstr(obj >= walking_lower_bound, name="analytical_lb")
    m.setObjective(obj, GRB.MINIMIZE)

    ev = MaxSATModel(instance)
    warm_assign: dict[str, str] | None = None
    warm_ub: int | None = None
    h_started = perf_counter()
    if warm_start is not None:
        warm_assign = dict(warm_start)
        warm_ub = ev.evaluate(warm_assign).total
        for f in instance.flights:
            wc = gc.gate_to_class[warm_assign[f.id]]
            for c in elig_cls[f.id]:
                x[f.id, c].Start = 1.0 if c == wc else 0.0
    heuristic_time = perf_counter() - h_started
    model_fp = compute_model_fingerprint(m)
    build_t = perf_counter() - started

    progress: list[tuple[float, float, float]] = []
    best_cb = {"obj": float("inf"), "t": None}
    root_cb = {"t": None}

    def cb(cb_model, where):
        if perf_counter() >= hard_deadline:
            cb_model.terminate()
            return
        if where == GRB.Callback.MIP:
            rt = cb_model.cbGet(GRB.Callback.RUNTIME)
            inc_v = cb_model.cbGet(GRB.Callback.MIP_OBJBST)
            bnd_v = cb_model.cbGet(GRB.Callback.MIP_OBJBND)
            if not progress or (inc_v != progress[-1][1] or bnd_v != progress[-1][2]):
                progress.append((rt, inc_v, bnd_v))
        elif where == GRB.Callback.MIPNODE and root_cb["t"] is None:
            if cb_model.cbGet(GRB.Callback.MIPNODE_NODCNT) <= 0.5:
                root_cb["t"] = cb_model.cbGet(GRB.Callback.RUNTIME)
        elif where == GRB.Callback.MIPSOL:
            val = cb_model.cbGet(GRB.Callback.MIPSOL_OBJ)
            rt = cb_model.cbGet(GRB.Callback.RUNTIME)
            bnd = cb_model.cbGet(GRB.Callback.MIPSOL_OBJBND)
            if val < best_cb["obj"] - 1e-9:
                best_cb["obj"] = val
                best_cb["t"] = rt
                progress.append((rt, val, bnd))

    m.Params.TimeLimit = max(0.05, hard_deadline - perf_counter())
    if perf_counter() < hard_deadline:
        m.optimize(cb)
    elapsed = perf_counter() - started
    first_lp_bound_time: float | None = None
    for rt, _, bnd_v in progress:
        if isfinite(bnd_v) and float(bnd_v) > walking_lower_bound + 1e-6:
            first_lp_bound_time = round(build_t + max(0.0, float(rt)), 4)
            break

    def _safe_obj_bound(m_obj: Any) -> float:
        try:
            val = float(m_obj.ObjBound)
            return val if isfinite(val) else float("-inf")
        except Exception:
            return float("-inf")

    assign: dict[str, str] = dict(warm_assign) if warm_assign is not None else {}
    objective = ev.evaluate(assign) if assign else None
    ub = objective.total if objective is not None else None
    if m.SolCount > 0:
        cls_choice = {
            f.id: next(c for c in elig_cls[f.id] if x[f.id, c].X > 0.5)
            for f in instance.flights
        }
        cand = _decode_class_assignment(instance, gc, cls_choice)
        cand_obj = ev.evaluate(cand)
        if ub is None or cand_obj.total < ub:
            assign = cand
            objective = cand_obj
            ub = cand_obj.total

    obj_bnd = _safe_obj_bound(m)
    raw_obj_bound = obj_bnd if isfinite(obj_bnd) else float(walking_lower_bound)
    lb = (
        max(walking_lower_bound, ceil(obj_bnd - 1e-5))
        if isfinite(obj_bnd)
        else walking_lower_bound
    )
    if ub is not None:
        lb = min(lb, ub)
    optimal = ub is not None and (m.Status == GRB.OPTIMAL or lb >= ub)
    grb_rt = float(getattr(m, "Runtime", 0.0) or 0.0)
    primal_int, dual_int = _progress_integrals(
        progress, grb_rt, float(ub) if ub is not None else float("inf"), float(lb)
    )
    trace = _build_causal_trace(
        build_t,
        float(walking_lower_bound),
        float(warm_ub) if warm_ub is not None else None,
        progress,
        elapsed,
        float(lb),
        float(ub) if ub is not None else None,
    )
    term_reason = (
        "OPTIMAL"
        if optimal
        else ("INTERRUPTED" if m.Status == GRB.INTERRUPTED else "TIME_LIMIT")
    )
    return MIPSolution(
        status="OPTIMUM" if optimal else "TIME_LIMIT",
        objective=objective,
        assignments=assign,
        lower_bound=lb,
        upper_bound=ub,
        variables=m.NumVars,
        constraints=m.NumConstrs,
        time_to_best=(
            build_t
            if (best_cb["t"] is None and warm_ub is not None)
            else (None if best_cb["t"] is None else build_t + best_cb["t"])
        ),
        time_to_proof=(elapsed if optimal else None),
        gurobi_time=grb_rt,
        remote_optimum=instance.remote_limit,
        mip_gap=(0.0 if optimal else ((ub - lb) / max(1, abs(ub)) if ub else None)),
        remote_lower_bound=instance.remote_limit,
        remote_upper_bound=instance.remote_limit,
        heuristic_method=("external-warm-start" if warm_start is not None else None),
        heuristic_time=heuristic_time,
        preprocess_time=build_t,
        mip_formulation="gate-class-flow",
        conflict_form="clique",
        clique_count=clique_count,
        model_build_time=build_t,
        root_relaxation_time=root_cb["t"],
        selected_route="gate-class-flow",
        primal_integral=primal_int,
        dual_integral=dual_int,
        termination_reason=term_reason,
        raw_obj_bound=raw_obj_bound,
        bound_trace=trace,
        model_fingerprint=model_fp,
        first_lp_bound_time=first_lp_bound_time,
    )


def _solve_metric_backbone_mip(
    instance: AGAPInstance,
    structure: DistanceStructure,
    *,
    timeout: float,
    threads: int,
    seed: int,
    use_apron_rlt: bool,
    mip_focus: int,
    walking_lower_bound: int,
    warm_start: dict[str, str] | None = None,
    hard_deadline_override: float | None = None,
) -> MIPSolution:
    """Universal exact fallback: Gate-Class + Apron-RLT + Minimal Metric-Backbone Flow."""

    assert structure.backbone is not None
    bb = structure.backbone
    if not bb.is_metric or instance.profile != "karsu2021":
        # Non-metric or generalized fallback: standard compact passenger-flow MIP!
        return GurobiMIPModel(instance).solve(
            timeout=timeout,
            threads=threads,
            seed=seed,
            flow_fixed=(instance.profile == "karsu2021"),
            mip_focus=mip_focus,
            walking_lower_bound=walking_lower_bound,
            formulation="passenger-flow",
            conflict_form="clique",
            warm_start=warm_start,
            hard_deadline_override=hard_deadline_override,
        )

    started = perf_counter()
    # Hard wall-clock deadline with generous margin for large-scale root LP/crossover teardown!
    hard_deadline = (
        hard_deadline_override
        if hard_deadline_override is not None
        else started + max(0.2, timeout - min(4.0, 0.10 * timeout))
    )
    gp, GRB = _gurobi()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    gc = bb.gate_classes
    n_cls = len(gc.classes)
    remote = instance.remote_gates[0]
    apron_cls = bb.apron_class
    assert apron_cls is not None
    by_id = {f.id: f for f in instance.flights}
    fids = [f.id for f in instance.flights]
    n = len(fids)
    idx_of = {fid: i for i, fid in enumerate(fids)}
    tlimits = compute_karsu_terminal_remote_optima(instance)
    total_remote = sum(tlimits.values())

    m = gp.Model("metric_backbone_mip", env=env)
    m.Params.OutputFlag = 0
    m.Params.Threads = threads
    m.Params.Seed = seed
    m.Params.MIPGap = 0.0
    m.Params.MIPGapAbs = 0.0
    m.Params.MIPFocus = mip_focus

    elig_cls = {
        f.id: [c for c in range(n_cls) if gc.representatives[c] in set(f.eligible_gates)]
        for f in instance.flights
    }
    x = {
        (f.id, c): m.addVar(vtype=GRB.BINARY)
        for f in instance.flights
        for c in elig_cls[f.id]
    }
    heur = karsu_upper_bound(instance)
    if heur is not None:
        for f in instance.flights:
            hc = gc.gate_to_class[heur.assignments[f.id]]
            for c in elig_cls[f.id]:
                x[f.id, c].Start = 1.0 if c == hc else 0.0
    for f in instance.flights:
        m.addConstr(gp.quicksum(x[f.id, c] for c in elig_cls[f.id]) == 1)

    by_term: dict[str, list[Flight]] = {}
    for f in instance.flights:
        by_term.setdefault(str(f.terminal), []).append(f)

    clique_count = 0
    for term, tfls in by_term.items():
        clqs = _maximal_terminal_cliques(tfls, instance.buffer)
        term_cls = [
            c for c in range(n_cls)
            if c != apron_cls and str(next(g for g in instance.gates if g.id == gc.representatives[c]).terminal) == term
        ]
        m_T = sum(gc.capacities[c] for c in term_cls)
        for c in term_cls:
            cap = gc.capacities[c]
            for clq in clqs:
                if len(clq) > cap:
                    m.addConstr(gp.quicksum(x[fid, c] for fid in clq) <= cap)
                    clique_count += 1
        m.addConstr(
            gp.quicksum(x[f.id, apron_cls] for f in tfls) == tlimits[term]
        )
        for clq in clqs:
            if len(clq) > m_T:
                m.addConstr(
                    gp.quicksum(x[fid, apron_cls] for fid in clq) >= len(clq) - m_T
                )

    obj = gp.LinExpr()
    for f in instance.flights:
        for c in elig_cls[f.id]:
            rep = gc.representatives[c]
            cost = (
                f.departing_passengers * instance.terminal_to_gate[rep]
                + f.arriving_passengers * instance.gate_to_terminal[rep]
            )
            if cost:
                obj += cost * x[f.id, c]

    # Apron star-cut + Apron-RLT
    p_map: dict[tuple[int, int], int] = {}
    for tr in instance.transfers:
        a, b = idx_of[tr.origin], idx_of[tr.destination]
        if a > b:
            a, b = b, a
        p_map[a, b] = p_map.get((a, b), 0) + tr.passengers

    if bb.apron_star_weight > 0 and total_remote > 0:
        y: dict[tuple[int, int], Any] = {}
        pairs_to_create = (
            [(i, j) for i in range(n) for j in range(i + 1, n)]
            if use_apron_rlt
            else list(p_map.keys())
        )
        for i, j in pairs_to_create:
            v = m.addVar(lb=0.0, ub=1.0)
            y[i, j] = v
            ri, rj = x[fids[i], apron_cls], x[fids[j], apron_cls]
            m.addConstr(v <= ri)
            m.addConstr(v <= rj)
            if use_apron_rlt:
                m.addConstr(v >= ri + rj - 1.0)
        if use_apron_rlt:
            for term, lim in tlimits.items():
                t_idx = [idx_of[f.id] for f in by_term[term]]
                for i in range(n):
                    if str(by_id[fids[i]].terminal) == term:
                        m.addConstr(
                            gp.quicksum(y[(i, j) if i < j else (j, i)] for j in t_idx if j != i)
                            == (lim - 1) * x[fids[i], apron_cls]
                        )
                    else:
                        m.addConstr(
                            gp.quicksum(y[(i, j) if i < j else (j, i)] for j in t_idx)
                            == lim * x[fids[i], apron_cls]
                        )
        for (i, j), p in p_map.items():
            obj += p * bb.apron_star_weight * (
                x[fids[i], apron_cls] + x[fids[j], apron_cls] - 2.0 * y[i, j]
            )

    # Minimal Metric-Backbone Graph Flow: ONLY 2 * |E_H| arcs per origin flight!
    arcs = [(u, v, w) for u, v, w in bb.edges] + [(v, u, w) for u, v, w in bb.edges]
    outgoing: dict[str, list[tuple[str, int]]] = {}
    for tr in instance.transfers:
        outgoing.setdefault(tr.origin, []).append((tr.destination, tr.passengers))
    for orig, dests in outgoing.items():
        tot = sum(p for _, p in dests)
        fvars = {(u, v): m.addVar(lb=0.0, ub=float(tot)) for (u, v, _) in arcs}
        for (u, v, w) in arcs:
            if w > 0:
                obj += w * fvars[u, v]
        for c in range(n_cls):
            out_f = gp.quicksum(fvars[u, v] for (u, v, _) in arcs if u == c)
            in_f = gp.quicksum(fvars[u, v] for (u, v, _) in arcs if v == c)
            sup = tot * x[orig, c] if (orig, c) in x else 0.0
            dem = gp.quicksum(
                p * x[dest, c] for dest, p in dests if (dest, c) in x
            )
            m.addConstr(out_f - in_f == sup - dem)

    m.addConstr(obj >= walking_lower_bound, name="analytical_lb")
    m.setObjective(obj, GRB.MINIMIZE)
    build_t = perf_counter() - started
    m.Params.TimeLimit = max(0.05, hard_deadline - perf_counter())

    progress_bb: list[tuple[float, float, float]] = []

    def cb_bb(cb_model, where):
        if perf_counter() >= hard_deadline:
            cb_model.terminate()
            return
        if where == GRB.Callback.MIP:
            rt = cb_model.cbGet(GRB.Callback.RUNTIME)
            inc_v = cb_model.cbGet(GRB.Callback.MIP_OBJBST)
            bnd_v = cb_model.cbGet(GRB.Callback.MIP_OBJBND)
            if not progress_bb or (inc_v != progress_bb[-1][1] or bnd_v != progress_bb[-1][2]):
                progress_bb.append((rt, inc_v, bnd_v))

    m.optimize(cb_bb)
    elapsed = perf_counter() - started

    ev = MaxSATModel(instance)
    assign: dict[str, str] = {}
    objective = None
    ub = None
    if m.SolCount > 0:
        cls_choice = {
            f.id: next(c for c in elig_cls[f.id] if x[f.id, c].X > 0.5)
            for f in instance.flights
        }
        assign = _decode_class_assignment(instance, gc, cls_choice)
        objective = ev.evaluate(assign)
        ub = objective.total
    raw_obj_bound = (
        float(m.ObjBound) if isfinite(m.ObjBound) else float(walking_lower_bound)
    )
    lb = (
        max(walking_lower_bound, ceil(m.ObjBound - 1e-5))
        if isfinite(m.ObjBound)
        else walking_lower_bound
    )
    if ub is not None:
        lb = min(lb, ub)
    optimal = ub is not None and (m.Status == GRB.OPTIMAL or lb >= ub)
    trace_bb: list[tuple[float, float, float]] = []
    step_n = max(1, len(progress_bb) // 50)
    for rt, inc_v, bnd_v in progress_bb[::step_n]:
        lb_pt = max(float(walking_lower_bound), float(bnd_v)) if isfinite(bnd_v) else float(walking_lower_bound)
        if isfinite(inc_v):
            trace_bb.append((round(build_t + rt, 3), round(lb_pt, 2), round(float(inc_v), 2)))
    if ub is not None:
        trace_bb.append((round(elapsed, 3), float(lb), float(ub)))
    return MIPSolution(
        status="OPTIMUM" if optimal else "TIME_LIMIT",
        objective=objective,
        assignments=assign,
        lower_bound=lb,
        upper_bound=ub,
        variables=m.NumVars,
        constraints=m.NumConstrs,
        time_to_best=elapsed if ub is not None else None,
        time_to_proof=elapsed if optimal else None,
        gurobi_time=m.Runtime,
        remote_optimum=instance.remote_limit,
        mip_gap=(0.0 if optimal else ((ub - lb) / max(1, abs(ub)) if ub else None)),
        remote_lower_bound=instance.remote_limit,
        remote_upper_bound=instance.remote_limit,
        preprocess_time=build_t,
        mip_formulation="metric-rlt-backbone",
        conflict_form="clique",
        clique_count=clique_count,
        model_build_time=build_t,
        selected_route="metric-rlt-backbone",
        termination_reason="OPTIMAL" if optimal else "TIME_LIMIT",
        raw_obj_bound=raw_obj_bound,
        bound_trace=trace_bb,
        model_fingerprint=compute_model_fingerprint(m),
    )


def solve_metric_rlt_mip(
    instance: AGAPInstance,
    *,
    timeout: float = 60.0,
    threads: int = 1,
    seed: int = 1,
    use_apron_rlt: bool = True,
    use_padberg: bool = True,
    use_probing: bool = True,
    use_clique_rlt: bool = True,
    contact_mode: str = "auto",
    mip_focus: int = 0,
    walking_lower_bound: int | None = None,
    keep_full_y: bool = False,
    use_rc_apron: bool = True,
    use_clique_cuts_sep: bool = True,
    warm_start: dict[str, str] | None = None,
    hard_deadline_override: float | None = None,
) -> MIPSolution:
    """Unified Exact Metric-Decomposition & Polyhedral-RLT MIP solver for AGAP."""

    if timeout <= 0:
        raise ValueError("timeout must be positive")
    if contact_mode not in {"auto", "flow", "cuts"}:
        raise ValueError("contact_mode must be 'auto', 'flow', or 'cuts'")
    if walking_lower_bound is None:
        walking_lower_bound = compute_bound_report(instance).walking_lb

    structure = analyze_distance_structure(instance)
    if structure.mode in {"opposed-arm", "parallel-arm"}:
        return _solve_structured_k21(
            instance,
            structure,
            timeout=timeout,
            threads=threads,
            seed=seed,
            use_apron_rlt=use_apron_rlt,
            use_padberg=use_padberg,
            use_probing=use_probing,
            use_clique_rlt=use_clique_rlt,
            contact_mode=contact_mode,
            mip_focus=mip_focus,
            walking_lower_bound=walking_lower_bound,
            keep_full_y=keep_full_y,
            use_rc_apron=use_rc_apron,
            use_clique_cuts_sep=use_clique_cuts_sep,
            warm_start=warm_start,
            hard_deadline_override=hard_deadline_override,
        )
    if structure.mode == "zone-residual":
        return _solve_zone_residual_mip(
            instance,
            structure,
            timeout=timeout,
            threads=threads,
            seed=seed,
            mip_focus=mip_focus,
            walking_lower_bound=walking_lower_bound,
            warm_start=warm_start,
            hard_deadline_override=hard_deadline_override,
        )
    return _solve_metric_backbone_mip(
        instance,
        structure,
        timeout=timeout,
        threads=threads,
        seed=seed,
        use_apron_rlt=use_apron_rlt,
        mip_focus=mip_focus,
        walking_lower_bound=walking_lower_bound,
        warm_start=warm_start,
        hard_deadline_override=hard_deadline_override,
    )
