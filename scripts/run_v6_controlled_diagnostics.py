"""Controlled diagnostic benchmarks for CAIE revision (unified 60 s Section 5.1 protocol).

Runs strictly separately from the 784 historical benchmark runs with:
  - PYTHONHASHSEED=0 enforced and recorded
  - Single-threaded Gurobi (Threads=1), isolated subprocess per timed run
  - Immutable clean git commit (git_dirty=False required)
  - Unified Section 5.1 60 s wall-clock accounting: file load + analytical bound
    (+ shared warm start in expQ) + 6 s reporting reserve deducted from 60 s
  - Deterministic model fingerprints, starting assignments x_0, final assignments,
    and separated LP cuts recorded across all suites

Suites:
  expQ  : 20 converted ICN scenarios x {fc_matched, gc_flow_matched, md_rlt_matched}
          = 60 isolated subprocess runs sharing an identical archived initial schedule
          x_0, zero-remote Phase-R skipped in FC, balanced arm permutation order,
          and unified 60 s Section 5.1 budget (reporting_reserve = 6 s).
  expR1 : Exact root-LP polyhedral evaluations on the 8 ablation schedules (s3001-s3008)
          + all 48 primary K21 schedules (56 schedules total), recording separate M1
          nested ladder vs M2 disaggregated model, per-stage model fingerprints, and
          archived Padberg/Clique-Cut lists.
  expR2 : Paired multi-seed ablation on s3001-s3008 across 3 Gurobi seeds {1, 2, 3}
          x 7 ablation configs = 168 isolated CLI subprocess runs under the exact
          Section 5.1 60 s protocol (reporting_reserve = 6 s), recording full final
          assignments, model fingerprints, and mechanism activation counts.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from fractions import Fraction
import hashlib
import itertools
import json
from math import ceil, isfinite
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
from typing import Any

import numpy as np

from agap_sat.bounds import compute_bound_report, compute_karsu_terminal_remote_optima
from agap_sat.heuristics import _is_feasible, _terminal_remote_counts
from agap_sat.instance import AGAPInstance, load_instance
from agap_sat.metric_rlt import (
    _maximal_terminal_cliques,
    _separate_padberg_triangles,
    analyze_distance_structure,
    generate_zone_warm_start,
    solve_gate_class_flow_mip,
    solve_metric_rlt_mip,
)
from agap_sat.mip import GurobiMIPModel, _gurobi, compute_model_fingerprint
from agap_sat.model import MaxSATModel


ROOT = Path(__file__).resolve().parents[1]
EXPQ_ARMS = ("fc_matched", "gc_flow_matched", "md_rlt_matched")
EXPQ_PERMS = tuple(itertools.permutations(EXPQ_ARMS))


def _git_state() -> tuple[str, bool]:
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return commit, dirty


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _gurobi_version() -> str:
    gp, _ = _gurobi()
    return ".".join(str(x) for x in gp.gurobi.version())


# ============================================================================
# Suite 1: Exp Q — Controlled 3-Arm Matched-Start Incheon-20 (FC / GC-Flow / MD-RLT)
# ============================================================================

def _prepare_expQ_shared(
    path: Path,
    total_budget: float,
    seed: int,
    shared_dir: Path,
) -> Path:
    """Measure shared file load + analytical LB_ts + deterministic warm start x_0 once."""
    checksum = _sha256_file(path)
    t_l0 = perf_counter()
    load_timing: dict[str, float] = {}
    inst = load_instance(path, timing=load_timing)
    load_time = perf_counter() - t_l0
    ev = MaxSATModel(inst)
    st = analyze_distance_structure(inst)
    assert st.mode == "zone-residual", (path.name, st.mode)

    t_b0 = perf_counter()
    lb_ts = compute_bound_report(inst).walking_lb
    bound_time = perf_counter() - t_b0

    x0, init_ub, init_time = generate_zone_warm_start(
        inst, st, seed=seed, timeout_ifs=1.0, timeout_ls=1.5
    )
    assert x0 is not None and init_ub is not None
    assert _is_feasible(inst, x0)
    assert ev.evaluate(x0).total == init_ub
    x0_sha256 = hashlib.sha256(
        json.dumps(x0, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    # Exact Section 5.1 reporting reserve (10% of nominal budget, clamped to [1, 10] s)
    reporting_reserve = min(10.0, max(1.0, total_budget * 0.10))
    pre_solve_time = load_time + bound_time + init_time
    solve_timeout = max(1.0, total_budget - pre_solve_time - reporting_reserve)
    internal_margin = min(2.0, 0.05 * solve_timeout)

    shared_dir.mkdir(parents=True, exist_ok=True)
    shared_file = shared_dir / f"{path.stem}_shared_init.json"
    shared_file.write_text(
        json.dumps(
            {
                "file": path.name,
                "path": str(path),
                "instance": inst.name,
                "instance_checksum": checksum,
                "seed": seed,
                "total_budget": total_budget,
                "reporting_reserve": reporting_reserve,
                "internal_margin": internal_margin,
                "load_time": load_time,
                "bound_time": bound_time,
                "init_time": init_time,
                "pre_solve_time": pre_solve_time,
                "solve_timeout": solve_timeout,
                "LB_ts": lb_ts,
                "init_ub": init_ub,
                "init_assignments_sha256": x0_sha256,
                "init_assignments": x0,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return shared_file


def _run_expQ_worker_inside_subproc(
    shared_file: Path,
    method_tag: str,
    arm_order_slot: int,
    git_commit: str,
    git_dirty: bool,
) -> dict[str, Any]:
    """Execute exactly ONE expQ arm inside a fresh isolated subprocess."""
    shared = json.loads(shared_file.read_text(encoding="utf-8"))
    path = Path(shared["path"])
    inst = load_instance(path)
    ev = MaxSATModel(inst)
    seed = int(shared["seed"])
    total_budget = float(shared["total_budget"])
    reporting_reserve = float(shared["reporting_reserve"])
    internal_margin = float(shared["internal_margin"])
    load_time = float(shared["load_time"])
    bound_time = float(shared["bound_time"])
    init_time = float(shared["init_time"])
    pre_solve_time = float(shared["pre_solve_time"])
    solve_timeout = float(shared["solve_timeout"])
    lb_ts = int(shared["LB_ts"])
    init_ub = int(shared["init_ub"])
    x0 = dict(shared["init_assignments"])

    t0 = perf_counter()
    deadline = t0 + max(0.2, solve_timeout - internal_margin)
    if method_tag == "fc_matched":
        sol = GurobiMIPModel(inst).solve(
            timeout=solve_timeout,
            threads=1,
            seed=seed,
            flow_fixed=False,
            formulation="passenger-flow",
            conflict_form="clique",
            walking_lower_bound=lb_ts,
            warm_start=x0,
            hard_deadline_override=deadline,
        )
    elif method_tag == "gc_flow_matched":
        sol = solve_gate_class_flow_mip(
            inst,
            timeout=solve_timeout,
            threads=1,
            seed=seed,
            walking_lower_bound=lb_ts,
            warm_start=x0,
            hard_deadline_override=deadline,
        )
    elif method_tag == "md_rlt_matched":
        sol = solve_metric_rlt_mip(
            inst,
            timeout=solve_timeout,
            threads=1,
            seed=seed,
            walking_lower_bound=lb_ts,
            warm_start=x0,
            hard_deadline_override=deadline,
        )
    else:
        raise ValueError(f"unknown expQ arm: {method_tag}")
    solver_elapsed = perf_counter() - t0
    total_elapsed = pre_solve_time + solver_elapsed

    # Strict post-run validation
    assert sol.assignments and _is_feasible(inst, sol.assignments)
    eval_bd = ev.evaluate(sol.assignments)
    ub_w = eval_bd.total
    assert ub_w == sol.upper_bound, (path.name, method_tag, ub_w, sol.upper_bound)
    assert ub_w <= init_ub, (path.name, method_tag, ub_w, init_ub)
    lb_w = int(sol.lower_bound)
    assert lb_ts <= lb_w <= ub_w, (path.name, method_tag, lb_ts, lb_w, ub_w)
    assert sol.model_fingerprint is not None, (path.name, method_tag)

    gap_pct = 100.0 * float(1 - Fraction(lb_w, ub_w))
    gap_init_pct = 100.0 * float(1 - Fraction(lb_w, init_ub))
    init_gap_pct = 100.0 * float(1 - Fraction(lb_ts, init_ub))
    bound_gap_pp = init_gap_pct - gap_init_pct
    ub_gap_pp = gap_init_pct - gap_pct
    ub_reduction_pct = 100.0 * float(Fraction(init_ub - ub_w, init_ub))
    first_bound_total = (
        round(pre_solve_time + sol.first_lp_bound_time, 4)
        if sol.first_lp_bound_time is not None
        else None
    )
    root_node_total = (
        round(pre_solve_time + sol.model_build_time + sol.root_relaxation_time, 4)
        if sol.root_relaxation_time is not None
        else None
    )
    return {
        "suite": "expQ_icn20_matched",
        "instance": inst.name,
        "file": path.name,
        "instance_checksum": shared["instance_checksum"],
        "config_id": method_tag,
        "arm_order_slot": arm_order_slot,
        "seed": seed,
        "threads": 1,
        "timeout": total_budget,
        "reporting_reserve": round(reporting_reserve, 4),
        "internal_margin": round(internal_margin, 4),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "python_version": platform.python_version(),
        "gurobi_version": _gurobi_version(),
        "git_commit": git_commit[:7],
        "git_dirty": git_dirty,
        "LB_ts": lb_ts,
        "load_time": round(load_time, 4),
        "bound_time": round(bound_time, 4),
        "init_time": round(init_time, 4),
        "pre_solve_time": round(pre_solve_time, 4),
        "solve_timeout": round(solve_timeout, 4),
        "init_ub": init_ub,
        "init_assignments_sha256": shared["init_assignments_sha256"],
        "init_assignments": x0,
        "solver_elapsed": round(solver_elapsed, 4),
        "total_time": round(total_elapsed, 4),
        "gurobi_time": round(sol.gurobi_time, 4),
        "model_build_time": round(sol.model_build_time, 4),
        "root_relaxation_time": (
            round(sol.root_relaxation_time, 4)
            if sol.root_relaxation_time is not None
            else None
        ),
        "root_node_callback_time": root_node_total,
        "first_solver_bound_time": first_bound_total,
        "status": sol.status,
        "termination_reason": sol.termination_reason,
        "LB_W": lb_w,
        "UB_W": ub_w,
        "raw_obj_bound": sol.raw_obj_bound,
        "gap_pct": round(gap_pct, 6),
        "gap_on_init_ub_pct": round(gap_init_pct, 6),
        "bound_gap_pp": round(bound_gap_pp, 6),
        "ub_gap_pp": round(ub_gap_pp, 6),
        "ub_reduction_pct": round(ub_reduction_pct, 6),
        "arrival_cost": eval_bd.arrival,
        "departure_cost": eval_bd.departure,
        "transfer_cost": eval_bd.transfer,
        "variables": sol.variables,
        "constraints": sol.constraints,
        "model_fingerprint": sol.model_fingerprint,
        "assignments": sol.assignments,
        "bound_trace": sol.bound_trace,
    }


def _run_expQ_subproc(
    args: tuple[str, str, int, float, str, bool]
) -> dict[str, Any]:
    """Launch ONE isolated subprocess for a single (scenario, arm) expQ job."""
    shared_file_str, method_tag, arm_order_slot, total_budget, git_commit, git_dirty = args
    shared = json.loads(Path(shared_file_str).read_text(encoding="utf-8"))
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = str(ROOT / "src")
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--expq-worker-shared", shared_file_str,
        "--expq-worker-arm", method_tag,
        "--expq-worker-slot", str(arm_order_slot),
        "--expq-worker-commit", git_commit,
    ]
    t0 = perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=total_budget + 10.0,
        check=True,
    )
    subproc_wall = perf_counter() - t0
    rec = json.loads(proc.stdout.strip().splitlines()[-1])
    # End-to-end process wall time: bound + init + full isolated subprocess (load + solve + serialize)
    proc_wall_total = float(shared["bound_time"]) + float(shared["init_time"]) + subproc_wall
    rec["subprocess_wall_time"] = round(subproc_wall, 4)
    rec["process_wall_time"] = round(proc_wall_total, 4)
    assert rec["total_time"] <= total_budget, (rec["file"], method_tag, rec["total_time"])
    assert rec["process_wall_time"] <= total_budget, (
        rec["file"], method_tag, rec["process_wall_time"]
    )
    return rec


# ============================================================================
# Suite 2: Exp R1 — Exact Same-Model Root-LP Polyhedral Increment Ladder
# ============================================================================

def _solve_lp_ladder_one(args: tuple[str, str, str, bool]) -> dict[str, Any]:
    group_name, path_str, git_commit, git_dirty = args
    path = Path(path_str)
    checksum = _sha256_file(path)
    inst = load_instance(path)
    st = analyze_distance_structure(inst)
    assert st.mode in {"opposed-arm", "parallel-arm"} and st.layout is not None
    layout = st.layout
    mode = st.mode
    remote = inst.remote_gates[0]
    fids = [f.id for f in inst.flights]
    n = len(fids)
    by_id = {f.id: f for f in inst.flights}
    idx_of = {fid: i for i, fid in enumerate(fids)}
    axes = {ax.terminal: ax for ax in layout.axes}
    by_term: dict[str, list[Any]] = {}
    for f in inst.flights:
        by_term.setdefault(str(f.terminal), []).append(f)

    tlimits = compute_karsu_terminal_remote_optima(inst)
    total_remote = sum(tlimits.values())
    lb_an = compute_bound_report(inst).walking_lb

    gp, GRB = _gurobi()
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()

    # --- Step 0: Continuous FC LP (no LB_an) ---
    t_fc0 = perf_counter()
    fc_lp_val: float | None = None
    m_fc = gp.Model("fc_lp", env=env)
    m_fc.Params.OutputFlag = 0
    m_fc.Params.Threads = 1
    m_fc.Params.Seed = 1
    m_fc.Params.TimeLimit = 60.0
    xfc = {
        (f.id, g): m_fc.addVar(
            lb=0.0,
            ub=(0.0 if (g == remote and tlimits[str(f.terminal)] == 0) else 1.0),
        )
        for f in inst.flights
        for g in f.eligible_gates
    }
    for f in inst.flights:
        m_fc.addConstr(gp.quicksum(xfc[f.id, g] for g in f.eligible_gates) == 1.0)
    term_cliques = {
        term: (len(axes[term].gates), _maximal_terminal_cliques(by_term[term], inst.buffer))
        for term in sorted(by_term)
    }
    for term, (m_T, clqs) in term_cliques.items():
        for g in axes[term].gates:
            for clq in clqs:
                m_fc.addConstr(gp.quicksum(xfc[fid, g] for fid in clq) <= 1.0)
        m_fc.addConstr(gp.quicksum(xfc[f.id, remote] for f in by_term[term]) == tlimits[term])
        for clq in clqs:
            if len(clq) > m_T:
                m_fc.addConstr(gp.quicksum(xfc[fid, remote] for fid in clq) >= len(clq) - m_T)
    obj_fc = gp.LinExpr()
    for f in inst.flights:
        for g in f.eligible_gates:
            c = f.departing_passengers * inst.terminal_to_gate[g] + f.arriving_passengers * inst.gate_to_terminal[g]
            if c:
                obj_fc += c * xfc[f.id, g]
    out_fc: dict[str, list[tuple[str, int]]] = {}
    for tr in inst.transfers:
        out_fc.setdefault(tr.origin, []).append((tr.destination, tr.passengers))
    for orig, dests in out_fc.items():
        tot = sum(p for _, p in dests)
        dgates = sorted({g for d, _ in dests for g in by_id[d].eligible_gates})
        sgates = list(by_id[orig].eligible_gates)
        fl = {(k, l): m_fc.addVar(lb=0.0, ub=float(tot)) for k in sgates for l in dgates}
        for k in sgates:
            for l in dgates:
                dkl = inst.gate_to_gate[k][l]
                if dkl:
                    obj_fc += dkl * fl[k, l]
            m_fc.addConstr(gp.quicksum(fl[k, l] for l in dgates) == tot * xfc[orig, k])
        for l in dgates:
            m_fc.addConstr(
                gp.quicksum(fl[k, l] for k in sgates)
                == gp.quicksum(p * xfc[d, l] for d, p in dests if (d, l) in xfc)
            )
    m_fc.setObjective(obj_fc, GRB.MINIMIZE)
    fp_fc_base = compute_model_fingerprint(m_fc)
    m_fc.optimize()
    if m_fc.Status == GRB.OPTIMAL:
        fc_lp_val = float(m_fc.ObjVal)
    fc_lp_time = perf_counter() - t_fc0

    # --- Steps 1, 2, 3: Strictly nested M1 LP ladder on the EXACT SAME model ---
    cross_base = layout.cross(layout.axes[0].terminal, layout.axes[1].terminal)[1]
    apron_base = {term: layout.remote_rule(term)[1] for term in axes}
    height_of = {remote: 0}
    for ax in layout.axes:
        for g, h in zip(ax.gates, ax.heights):
            height_of[g] = h
    half_span = (
        (layout.axes[0].heights[-1] - layout.axes[0].heights[0]) / 2.0
        if mode == "parallel-arm"
        else 0.0
    )
    p_map: dict[tuple[int, int], int] = {}
    for tr in inst.transfers:
        a, b = idx_of[tr.origin], idx_of[tr.destination]
        if a > b:
            a, b = b, a
        p_map[a, b] = p_map.get((a, b), 0) + tr.passengers

    def apron_pair_coeffs(fi: str, fj: str, p: int) -> tuple[float, float, float, float]:
        ti, tj = str(by_id[fi].terminal), str(by_id[fj].terminal)
        same_t = ti == tj
        ai = apron_base[ti] - (half_span if mode == "parallel-arm" else 0.0)
        aj = apron_base[tj] - (half_span if mode == "parallel-arm" else 0.0)
        c0 = 0.0 if same_t else float(cross_base)
        c1 = float(aj) - c0
        c2 = float(ai) - c0
        c12 = c0 - float(ai) - float(aj)
        return p * c0, p * c1, p * c2, p * c12

    m1 = gp.Model("m1_ladder", env=env)
    m1.Params.OutputFlag = 0
    m1.Params.Threads = 1
    m1.Params.Seed = 1
    m1.Params.TimeLimit = 60.0

    x1 = {
        (f.id, g): m1.addVar(
            lb=0.0,
            ub=(0.0 if (g == remote and tlimits[str(f.terminal)] == 0) else 1.0),
        )
        for f in inst.flights
        for g in f.eligible_gates
    }
    for f in inst.flights:
        m1.addConstr(gp.quicksum(x1[f.id, g] for g in f.eligible_gates) == 1.0)
    for term, (m_T, clqs) in term_cliques.items():
        for g in axes[term].gates:
            for clq in clqs:
                m1.addConstr(gp.quicksum(x1[fid, g] for fid in clq) <= 1.0)
        m1.addConstr(gp.quicksum(x1[f.id, remote] for f in by_term[term]) == tlimits[term])
        for clq in clqs:
            if len(clq) > m_T:
                m1.addConstr(gp.quicksum(x1[fid, remote] for fid in clq) >= len(clq) - m_T)

    active_r_terms = {t for t, lim in tlimits.items() if lim > 0}
    active_r_idx = [i for i in range(n) if str(by_id[fids[i]].terminal) in active_r_terms]
    active_r_set = set(active_r_idx)
    y1: dict[tuple[int, int], Any] = {}
    if total_remote > 0:
        for a_pos, i in enumerate(active_r_idx):
            for j in active_r_idx[a_pos + 1 :]:
                v = m1.addVar(lb=0.0, ub=1.0)
                y1[i, j] = v
                ri, rj = x1[fids[i], remote], x1[fids[j], remote]
                m1.addConstr(v <= ri)
                m1.addConstr(v <= rj)
                m1.addConstr(v >= ri + rj - 1.0)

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

    for f in inst.flights:
        cp = cross_pax_1[f.id]
        for g in f.eligible_gates:
            c = (
                f.departing_passengers * inst.terminal_to_gate[g]
                + f.arriving_passengers * inst.gate_to_terminal[g]
                + cp * height_of[g]
            )
            if c:
                obj1 += c * x1[f.id, g]

    if mode == "opposed-arm":
        same_out: dict[str, list[tuple[str, int]]] = {}
        for tr in inst.transfers:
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
                dem = gp.quicksum(p * x1[dest, g] for dest, p in dests for g in rg)
                m1.addConstr(fp - fm == sup - dem)
                obj1 += step * (fp + fm)
    else:
        sample_ax = layout.axes[0]
        num_pos = len(sample_ax.heights)
        steps = [sample_ax.heights[c + 1] - sample_ax.heights[c] for c in range(num_pos - 1)]
        gate_pos: dict[str, Any] = {remote: "APRON"}
        for ax in layout.axes:
            for idx, g in enumerate(ax.gates):
                gate_pos[g] = idx
        nodes = list(range(num_pos)) + (["APRON"] if total_remote > 0 else [])
        arcs: list[tuple[Any, Any, float]] = []
        for c in range(num_pos - 1):
            arcs.append((c, c + 1, float(steps[c])))
            arcs.append((c + 1, c, float(steps[c])))
        if total_remote > 0:
            for c in range(num_pos):
                arcs.append((c, "APRON", half_span))
                arcs.append(("APRON", c, half_span))
        for orig, dests in out_fc.items():
            tot = sum(p for _, p in dests)
            fvars = {(u, v): m1.addVar(lb=0.0, ub=float(tot)) for (u, v, _) in arcs}
            for (u, v, w) in arcs:
                obj1 += w * fvars[u, v]
            for node in nodes:
                out_fl = gp.quicksum(fvars[u, v] for (u, v, _) in arcs if u == node)
                in_fl = gp.quicksum(fvars[u, v] for (u, v, _) in arcs if v == node)
                sup = gp.quicksum(tot * x1[orig, g] for g in by_id[orig].eligible_gates if gate_pos[g] == node)
                dem = gp.quicksum(
                    p * x1[d, g]
                    for d, p in dests
                    for g in by_id[d].eligible_gates
                    if gate_pos[g] == node
                )
                m1.addConstr(out_fl - in_fl == sup - dem)

    obj1 += const1
    m1.setObjective(obj1, GRB.MINIMIZE)
    fp_m1_base = compute_model_fingerprint(m1)

    # Stage 1: Base M1 corridor LP (McCormick only, NO Apron Card.-RLT)
    if len(active_r_idx) >= 70:
        m1.Params.Method = 2
    t1 = perf_counter()
    m1.optimize()
    assert m1.Status == GRB.OPTIMAL, (path.name, "m1_base", m1.Status)
    lp_m1_base = float(m1.ObjVal)
    t_m1_base = perf_counter() - t1

    # Stage 2: Add 2n Apron Card.-RLT equalities on the EXACT SAME model
    if total_remote > 0:
        for term in sorted(active_r_terms):
            lim = tlimits[term]
            t_idx = [idx_of[f.id] for f in by_term[term]]
            for i in active_r_idx:
                if str(by_id[fids[i]].terminal) == term:
                    m1.addConstr(
                        gp.quicksum(y1[(i, j) if i < j else (j, i)] for j in t_idx if j != i)
                        == (lim - 1) * x1[fids[i], remote]
                    )
                else:
                    m1.addConstr(
                        gp.quicksum(y1[(i, j) if i < j else (j, i)] for j in t_idx)
                        == lim * x1[fids[i], remote]
                    )
    fp_m1_rlt = compute_model_fingerprint(m1)
    t2 = perf_counter()
    m1.optimize()
    assert m1.Status == GRB.OPTIMAL, (path.name, "m1_rlt", m1.Status)
    lp_m1_rlt = float(m1.ObjVal)
    t_m1_rlt = perf_counter() - t2
    assert lp_m1_rlt >= lp_m1_base - 1e-4, (path.name, lp_m1_base, lp_m1_rlt)

    # Stage 3: Separate Padberg triangle cuts on the EXACT SAME model
    padberg_cuts_added = 0
    padberg_list: list[tuple[int, int, int, int]] = []
    lp_m1_pad = lp_m1_rlt
    t3 = perf_counter()
    if total_remote > 0:
        m1.Params.Method = 1
        max_pad_rounds = 3 if len(active_r_idx) <= 110 else 1
        pad_max_cuts = 400 if len(active_r_idx) <= 110 else 300
        for _ in range(max_pad_rounds):
            r_arr = np.array([x1[fid, remote].X for fid in fids])
            if int(np.sum((r_arr > 1e-5) & (r_arr < 1.0 - 1e-5))) == 0:
                break
            Y_mat = np.zeros((n, n))
            for (i, j), v in y1.items():
                Y_mat[i, j] = Y_mat[j, i] = v.X
            np.fill_diagonal(Y_mat, r_arr)
            cuts = _separate_padberg_triangles(r_arr, Y_mat, eps=1e-2, max_cuts=pad_max_cuts)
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
                        yij + yik + yjk >= x1[fids[i], remote] + x1[fids[j], remote] + x1[fids[k], remote] - 1.0
                    )
                padberg_list.append((kind, i, j, k))
                padberg_cuts_added += 1
            m1.optimize()
            assert m1.Status == GRB.OPTIMAL, (path.name, "m1_pad", m1.Status)
            prev = lp_m1_pad
            lp_m1_pad = float(m1.ObjVal)
            if lp_m1_pad - prev < max(1.0, 2e-4 * abs(lp_m1_pad)):
                break
    fp_m1_pad = compute_model_fingerprint(m1)
    t_m1_pad = perf_counter() - t3
    assert lp_m1_pad >= lp_m1_rlt - 1e-4, (path.name, lp_m1_rlt, lp_m1_pad)

    # --- Steps 4 & 5: Separate unfixed M2 disaggregated LP vs + Two-Sided Clique-Cut RLT (n <= 105) ---
    lp_m2_base: float | None = None
    lp_m2_clique: float | None = None
    fp_m2_base: str | None = None
    fp_m2_clique: str | None = None
    clique_cuts_added = 0
    clique_cuts_list: list[list[Any]] = []
    t_m2_base = 0.0
    t_m2_clique = 0.0
    if n <= 105:
        m2 = gp.Model("m2_ladder", env=env)
        m2.Params.OutputFlag = 0
        m2.Params.Threads = 1
        m2.Params.Seed = 1
        m2.Params.TimeLimit = 60.0
        x2 = {
            (f.id, g): m2.addVar(
                lb=0.0,
                ub=(0.0 if (g == remote and tlimits[str(f.terminal)] == 0) else 1.0),
            )
            for f in inst.flights
            for g in f.eligible_gates
        }
        for f in inst.flights:
            m2.addConstr(gp.quicksum(x2[f.id, g] for g in f.eligible_gates) == 1.0)
        for term, (m_T, clqs) in term_cliques.items():
            for g in axes[term].gates:
                for clq in clqs:
                    m2.addConstr(gp.quicksum(x2[fid, g] for fid in clq) <= 1.0)
            m2.addConstr(gp.quicksum(x2[f.id, remote] for f in by_term[term]) == tlimits[term])
            for clq in clqs:
                if len(clq) > m_T:
                    m2.addConstr(gp.quicksum(x2[fid, remote] for fid in clq) >= len(clq) - m_T)
        y2: dict[tuple[str, str], Any] = {}
        if total_remote > 0:
            active_fids = [fids[i] for i in active_r_idx]
            for a_pos, fa in enumerate(active_fids):
                for fb in active_fids[a_pos + 1 :]:
                    key = (fa, fb) if fa < fb else (fb, fa)
                    v = m2.addVar(lb=0.0, ub=1.0)
                    y2[key] = v
                    ra, rb = x2[fa, remote], x2[fb, remote]
                    m2.addConstr(v <= ra)
                    m2.addConstr(v <= rb)
                    m2.addConstr(v >= ra + rb - 1.0)
            for term in sorted(active_r_terms):
                lim = tlimits[term]
                tfids = [f.id for f in by_term[term]]
                for fa in active_fids:
                    if str(by_id[fa].terminal) == term:
                        m2.addConstr(
                            gp.quicksum(y2[(fa, fb) if fa < fb else (fb, fa)] for fb in tfids if fb != fa)
                            == (lim - 1) * x2[fa, remote]
                        )
                    else:
                        m2.addConstr(
                            gp.quicksum(y2[(fa, fb) if fa < fb else (fb, fa)] for fb in tfids)
                            == lim * x2[fa, remote]
                        )
            for kind, i, j, k in padberg_list:
                fi, fj, fk = fids[i], fids[j], fids[k]
                yij = y2[(fi, fj) if fi < fj else (fj, fi)]
                yik = y2[(fi, fk) if fi < fk else (fk, fi)]
                yjk = y2[(fj, fk) if fj < fk else (fk, fj)]
                if kind == 1:
                    m2.addConstr(yij + yik - yjk <= x2[fi, remote])
                else:
                    m2.addConstr(
                        yij + yik + yjk >= x2[fi, remote] + x2[fj, remote] + x2[fk, remote] - 1.0
                    )

        def r2_expr(fid: str):
            return 0.0 if tlimits[str(by_id[fid].terminal)] == 0 else x2[fid, remote]

        def rr2_expr(a: str, b: str):
            if tlimits[str(by_id[a].terminal)] == 0 or tlimits[str(by_id[b].terminal)] == 0:
                return 0.0
            return y2[(a, b) if a < b else (b, a)]

        R_cum: dict[tuple[str, int], Any] = {}
        z_cut: dict[tuple[str, str, int], Any] = {}
        overlap_pairs: set[tuple[str, str]] = set()
        for term, (m_T, clqs) in term_cliques.items():
            for clq in clqs:
                for ia, a in enumerate(clq):
                    for b in clq[ia + 1 :]:
                        overlap_pairs.add((a, b) if a < b else (b, a))
        for f in inst.flights:
            ax = axes[str(f.terminal)]
            for cut in range(len(ax.heights) - 1):
                rv = m2.addVar(lb=0.0, ub=1.0)
                m2.addConstr(rv == gp.quicksum(x2[f.id, g] for g in ax.gates[cut + 1 :]))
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

        obj2 = gp.LinExpr()
        const2 = 0.0
        cross_pax_2 = {fid: 0 for fid in fids}
        cc_flow: list[tuple[str, str, int]] = []
        free_spine: list[tuple[str, str, int]] = []
        max_cuts = max(len(ax.heights) - 1 for ax in layout.axes)
        disagg_nonov_ok = len(p_map) * max_cuts <= 10000

        for (i, j), p in p_map.items():
            fi, fj = fids[i], fids[j]
            ti, tj = str(by_id[fi].terminal), str(by_id[fj].terminal)
            same_t = ti == tj
            c0, c1, c2, c12 = apron_pair_coeffs(fi, fj, p)
            const2 += c0
            if c1:
                obj2 += c1 * r2_expr(fi)
            if c2:
                obj2 += c2 * r2_expr(fj)
            if c12:
                obj2 += c12 * rr2_expr(fi, fj)
            if mode == "opposed-arm":
                if not same_t:
                    cross_pax_2[fi] += p
                    cross_pax_2[fj] += p
                else:
                    ax = axes[ti]
                    pair_key = (fi, fj) if fi < fj else (fj, fi)
                    if pair_key in overlap_pairs or disagg_nonov_ok:
                        for cut in range(len(ax.heights) - 1):
                            step = ax.heights[cut + 1] - ax.heights[cut]
                            obj2 += (p * step) * (R_cum[fi, cut] + R_cum[fj, cut] - 2.0 * get_z2(fi, fj, cut))
                    else:
                        cc_flow.append((fi, fj, p))
            else:
                if tlimits[ti] == 0 and tlimits[tj] == 0:
                    ax = layout.axes[0]
                    pair_key = (fi, fj) if fi < fj else (fj, fi)
                    if (same_t and pair_key in overlap_pairs) or disagg_nonov_ok:
                        for cut in range(len(ax.heights) - 1):
                            step = ax.heights[cut + 1] - ax.heights[cut]
                            obj2 += (p * step) * (R_cum[fi, cut] + R_cum[fj, cut] - 2.0 * get_z2(fi, fj, cut))
                    else:
                        cc_flow.append((fi, fj, p))
                else:
                    free_spine.append((fi, fj, p))

        for f in inst.flights:
            cp = cross_pax_2[f.id]
            for g in f.eligible_gates:
                c = (
                    f.departing_passengers * inst.terminal_to_gate[g]
                    + f.arriving_passengers * inst.gate_to_terminal[g]
                    + cp * height_of[g]
                )
                if c:
                    obj2 += c * x2[f.id, g]

        if cc_flow:
            cc_out: dict[str, list[tuple[str, int]]] = {}
            for fa, fb, p in cc_flow:
                cc_out.setdefault(fa, []).append((fb, p))
            sample_ax = layout.axes[0]
            for orig, dests in cc_out.items():
                ax = axes[str(by_id[orig].terminal)] if mode == "opposed-arm" else sample_ax
                tot = sum(p for _, p in dests)
                for cut in range(len(ax.heights) - 1):
                    step = ax.heights[cut + 1] - ax.heights[cut]
                    fp = m2.addVar(lb=0.0, ub=float(tot))
                    fm = m2.addVar(lb=0.0, ub=float(tot))
                    m2.addConstr(fp - fm == tot * R_cum[orig, cut] - gp.quicksum(p * R_cum[d, cut] for d, p in dests))
                    obj2 += step * (fp + fm)

        if free_spine:
            sample_ax = layout.axes[0]
            num_pos = len(sample_ax.heights)
            steps = [sample_ax.heights[c + 1] - sample_ax.heights[c] for c in range(num_pos - 1)]
            gate_pos2: dict[str, Any] = {remote: "APRON"}
            for ax in layout.axes:
                for idx, g in enumerate(ax.gates):
                    gate_pos2[g] = idx
            nodes2 = list(range(num_pos)) + ["APRON"]
            arcs2: list[tuple[Any, Any, float]] = []
            for c in range(num_pos - 1):
                arcs2.append((c, c + 1, float(steps[c])))
                arcs2.append((c + 1, c, float(steps[c])))
            for c in range(num_pos):
                arcs2.append((c, "APRON", half_span))
                arcs2.append(("APRON", c, half_span))
            sp_out: dict[str, list[tuple[str, int]]] = {}
            for fa, fb, p in free_spine:
                sp_out.setdefault(fa, []).append((fb, p))
            for orig, dests in sp_out.items():
                tot = sum(p for _, p in dests)
                fvars = {(u, v): m2.addVar(lb=0.0, ub=float(tot)) for (u, v, _) in arcs2}
                for (u, v, w) in arcs2:
                    obj2 += w * fvars[u, v]
                for node in nodes2:
                    out_fl = gp.quicksum(fvars[u, v] for (u, v, _) in arcs2 if u == node)
                    in_fl = gp.quicksum(fvars[u, v] for (u, v, _) in arcs2 if v == node)
                    sup = gp.quicksum(tot * x2[orig, g] for g in by_id[orig].eligible_gates if gate_pos2[g] == node)
                    dem = gp.quicksum(
                        p * x2[d, g]
                        for d, p in dests
                        for g in by_id[d].eligible_gates
                        if gate_pos2[g] == node
                    )
                    m2.addConstr(out_fl - in_fl == sup - dem)

        obj2 += const2
        m2.setObjective(obj2, GRB.MINIMIZE)
        if len(active_r_idx) >= 70:
            m2.Params.Method = 2
        t4 = perf_counter()
        m2.optimize()
        assert m2.Status == GRB.OPTIMAL, (path.name, "m2_base", m2.Status)
        fp_m2_base = compute_model_fingerprint(m2)
        lp_m2_base = float(m2.ObjVal)
        t_m2_base = perf_counter() - t4

        # Stage 5: Separate Two-Sided Clique-Cut RLT on the EXACT SAME M2 model
        lp_m2_clique = lp_m2_base
        added_keys: set[tuple[str, int, int, str, str]] = set()
        t5 = perf_counter()
        m2.Params.Method = 1
        for _round in range(6):
            R_val = {k: float(v.X) for k, v in R_cum.items()}
            r_val = {f.id: (0.0 if tlimits[str(f.terminal)] == 0 else float(x2[f.id, remote].X)) for f in inst.flights}
            y_val = {k: float(v.X) for k, v in y2.items()}
            z_val = {k: float(v.X) for k, v in z_cut.items()}

            def _rrv(a: str, b: str) -> float:
                if tlimits[str(by_id[a].terminal)] == 0 or tlimits[str(by_id[b].terminal)] == 0:
                    return 0.0
                return y_val[(a, b) if a < b else (b, a)]

            def _zlb(a: str, b: str, c_idx: int) -> float:
                kz = (a, b, c_idx) if a < b else (b, a, c_idx)
                if kz in z_val:
                    return z_val[kz]
                v_lb = R_val[a, c_idx] + R_val[b, c_idx] - 1.0
                return v_lb if v_lb > 0.0 else 0.0

            violated = []
            for term, (m_T, clqs) in term_cliques.items():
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
                            r_fi = R_val[fi, cut]
                            if check_r and r_fi > 1e-4 and (term, clq_idx, cut, fi, "R") not in added_keys:
                                lhs_r = sum(_zlb(fi, fj, cut) for fj in clq if fj != fi)
                                viol_r = lhs_r - right_cap * r_fi
                                if viol_r > 1e-2:
                                    violated.append((viol_r, "R", term, clq_idx, clq, cut, fi, right_cap))
                            if check_l:
                                l_fi = 1.0 - r_fi - r_val[fi]
                                if l_fi > 1e-4 and (term, clq_idx, cut, fi, "L") not in added_keys:
                                    lhs_l = sum(
                                        _zlb(fi, fj, cut) + _rrv(fi, fj) - R_val[fj, cut] - r_val[fj]
                                        for fj in clq
                                        if fj != fi
                                    )
                                    rhs_l = (cut + 1 - q_sz) * l_fi
                                    viol_l = lhs_l - rhs_l
                                    if viol_l > 1e-2:
                                        violated.append((viol_l, "L", term, clq_idx, clq, cut, fi, right_cap))
            if not violated:
                break
            violated.sort(key=lambda item: item[0], reverse=True)
            for _, side, term, clq_idx, clq, cut, fi, right_cap in violated[:350]:
                added_keys.add((term, clq_idx, cut, fi, side))
                clique_cuts_list.append([term, clq_idx, cut, fi, side])
                others = [fj for fj in clq if fj != fi]
                if side == "R":
                    m2.addConstr(gp.quicksum(get_z2(fi, fj, cut) for fj in others) <= right_cap * R_cum[fi, cut])
                else:
                    q_sz = len(clq)
                    m2.addConstr(
                        gp.quicksum(
                            get_z2(fi, fj, cut) + rr2_expr(fi, fj) - R_cum[fj, cut] - r2_expr(fj)
                            for fj in others
                        )
                        <= (cut + 1 - q_sz) * (1.0 - R_cum[fi, cut] - r2_expr(fi))
                    )
                clique_cuts_added += 1
            m2.optimize()
            assert m2.Status == GRB.OPTIMAL, (path.name, "m2_clq", m2.Status)
            prev = lp_m2_clique
            lp_m2_clique = float(m2.ObjVal)
            if lp_m2_clique - prev < max(0.5, 1e-4 * abs(lp_m2_clique)):
                break
        fp_m2_clique = compute_model_fingerprint(m2)
        t_m2_clique = perf_counter() - t5
        assert lp_m2_clique >= lp_m2_base - 1e-4, (path.name, lp_m2_base, lp_m2_clique)

    pos_terminals = sum(1 for lim in tlimits.values() if lim > 0)
    return {
        "suite": "expR1_lp_ladder",
        "group": group_name,
        "instance": inst.name,
        "file": path.name,
        "instance_checksum": checksum,
        "layout": mode,
        "flights": n,
        "R_D": tlimits.get("domestic", 0),
        "R_I": tlimits.get("international", 0),
        "R_star": total_remote,
        "pos_terminals": pos_terminals,
        "LB_an": lb_an,
        "lp_fc_base": None if fc_lp_val is None else round(fc_lp_val, 4),
        "lp_m1_base": round(lp_m1_base, 4),
        "lp_m1_apron_rlt": round(lp_m1_rlt, 4),
        "lp_m1_padberg": round(lp_m1_pad, 4),
        "lp_m2_base": None if lp_m2_base is None else round(lp_m2_base, 4),
        "lp_m2_clique_rlt": None if lp_m2_clique is None else round(lp_m2_clique, 4),
        "gain_apron_rlt": round(lp_m1_rlt - lp_m1_base, 4),
        "gain_padberg": round(lp_m1_pad - lp_m1_rlt, 4),
        "gain_m2_base_over_m1_pad": (
            None if lp_m2_base is None else round(lp_m2_base - lp_m1_pad, 4)
        ),
        "gain_clique_rlt": None if (lp_m2_base is None or lp_m2_clique is None) else round(lp_m2_clique - lp_m2_base, 4),
        "padberg_cuts_added": padberg_cuts_added,
        "clique_cuts_added": clique_cuts_added,
        "fp_fc_base": fp_fc_base,
        "fp_m1_base": fp_m1_base,
        "fp_m1_apron_rlt": fp_m1_rlt,
        "fp_m1_padberg": fp_m1_pad,
        "fp_m2_base": fp_m2_base,
        "fp_m2_clique_rlt": fp_m2_clique,
        "padberg_cuts": [list(c) for c in padberg_list],
        "clique_cuts": clique_cuts_list,
        "t_fc_lp": round(fc_lp_time, 4),
        "t_m1_base": round(t_m1_base, 4),
        "t_m1_rlt": round(t_m1_rlt, 4),
        "t_m1_pad": round(t_m1_pad, 4),
        "t_m2_base": round(t_m2_base, 4),
        "t_m2_clique": round(t_m2_clique, 4),
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "python_version": platform.python_version(),
        "gurobi_version": _gurobi_version(),
        "git_commit": git_commit[:7],
        "git_dirty": git_dirty,
    }


# ============================================================================
# Suite 3: Exp R2 — Multi-Seed Ablation on s3001-s3008 (Unified Section 5.1 CLI)
# ============================================================================

ABLATION_CLI_ARGS: dict[str, tuple[str, ...]] = {
    "sf_decomp_only": (
        "--no-apron-rlt", "--no-padberg-cuts", "--no-rc-apron-fixing",
        "--no-apron-probing", "--no-clique-rlt", "--contact-mode", "flow",
    ),
    "sf_no_phase2_m2": ("--no-clique-rlt", "--contact-mode", "flow"),
    "sf_no_apron_rlt": ("--no-apron-rlt", "--keep-full-y", "--contact-mode", "auto"),
    "sf_no_clique_cuts": ("--no-clique-cuts-sep", "--contact-mode", "auto"),
    "sf_no_padberg": ("--no-padberg-cuts", "--contact-mode", "auto"),
    "sf_no_probing": ("--no-apron-probing", "--contact-mode", "auto"),
    "metric_rlt_auto": ("--contact-mode", "auto"),
}


def _run_expR2_one(args: tuple[str, str, int, float, str, bool]) -> dict[str, Any]:
    """Run one expR2 ablation job via isolated `python -m agap_sat` subprocess (exact Section 5.1 60 s protocol)."""
    path_str, cfg_id, seed, timeout, git_commit, git_dirty = args
    path = Path(path_str)
    checksum = _sha256_file(path)
    inst = load_instance(path)
    ev = MaxSATModel(inst)
    tlimits = compute_karsu_terminal_remote_optima(inst)
    lb_an = compute_bound_report(inst).walking_lb

    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "0"
    env["PYTHONPATH"] = str(ROOT / "src")
    cmd = [
        sys.executable, "-m", "agap_sat", str(path),
        "--method", "metric-rlt-mip",
        "--timeout", str(timeout),
        "--seed", str(seed),
        "--threads", "1",
        "--profile", "K21",
        "--config-id", cfg_id,
        *ABLATION_CLI_ARGS[cfg_id],
    ]
    t0 = perf_counter()
    proc = subprocess.run(
        cmd,
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout + 10.0,
        check=False,
    )
    proc_wall = perf_counter() - t0
    if proc.returncode not in (0, 2):
        raise RuntimeError(
            f"expR2 CLI failed (rc={proc.returncode}) on {path.name} {cfg_id} seed={seed}: {proc.stderr}"
        )
    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
    assert lines, (path.name, cfg_id, seed, proc.stderr)
    cli_rec = json.loads(lines[-1])

    assignments = cli_rec.get("assignments") or {}
    assert assignments and _is_feasible(inst, assignments), (path.name, cfg_id, seed)
    assert _terminal_remote_counts(inst, assignments) == tlimits, (path.name, cfg_id, seed)
    ub_w = ev.evaluate(assignments).total
    assert ub_w == int(cli_rec["UB_W"]), (path.name, cfg_id, seed, ub_w, cli_rec["UB_W"])
    lb_w = int(cli_rec["LB_W"])
    assert lb_an <= lb_w <= ub_w, (path.name, cfg_id, seed, lb_an, lb_w, ub_w)
    assert cli_rec.get("model_fingerprint") is not None, (path.name, cfg_id, seed)

    total_time = float(cli_rec["total_time"])
    status = str(cli_rec["status"])
    term_reason = str(cli_rec.get("termination_reason") or status)
    if status == "OPTIMUM" and (total_time > timeout or proc_wall > timeout):
        status = "TIME_LIMIT"
        term_reason = "LATE_PROOF_REJECTED"
    assert total_time <= timeout, (path.name, cfg_id, seed, total_time)
    assert proc_wall <= timeout, (path.name, cfg_id, seed, proc_wall)

    gap_pct = 100.0 * float(1 - Fraction(lb_w, ub_w))
    fb = cli_rec.get("fixing_breakdown") or {}
    return {
        "suite": "expR2_ablation_multiseed",
        "instance": inst.name,
        "file": path.name,
        "instance_checksum": checksum,
        "config_id": cfg_id,
        "seed": seed,
        "threads": 1,
        "timeout": timeout,
        "reporting_reserve": cli_rec.get("reporting_reserve"),
        "load_flow_time": round(float(cli_rec.get("load_flow_time") or 0.0), 4),
        "bound_preprocess_time": round(float(cli_rec.get("bound_preprocess_time") or 0.0), 4),
        "R_star": sum(tlimits.values()),
        "status": status,
        "selected_route": cli_rec.get("selected_route"),
        "termination_reason": term_reason,
        "LB_W": lb_w,
        "UB_W": ub_w,
        "gap_pct": round(gap_pct, 6),
        "total_time": round(total_time, 4),
        "process_wall_time": round(proc_wall, 4),
        "gurobi_time": round(float(cli_rec.get("gurobi_time") or 0.0), 4),
        "variables": cli_rec.get("variables"),
        "constraints": cli_rec.get("constraints"),
        "model_fingerprint": cli_rec.get("model_fingerprint"),
        "zero_quota": int(fb.get("zero_quota", 0)),
        "rc_apron": int(fb.get("rc_apron", 0)),
        "probe_apron": int(fb.get("probe_apron", 0)),
        "rc_gate": int(fb.get("rc_gate", 0)),
        "rc_apron_p2": int(fb.get("rc_apron_p2", 0)),
        "assignments": assignments,
        "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
        "python_version": platform.python_version(),
        "gurobi_version": _gurobi_version(),
        "git_commit": git_commit[:7],
        "git_dirty": git_dirty,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--suite", choices=("expQ", "expR1", "expR2", "all"), default="all")
    parser.add_argument("--data-root", type=Path, help="Directory containing data_indep/")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=60.0)
    # Internal single-arm worker mode for isolated expQ subprocesses
    parser.add_argument("--expq-worker-shared", type=Path, default=None)
    parser.add_argument("--expq-worker-arm", type=str, default=None)
    parser.add_argument("--expq-worker-slot", type=int, default=0)
    parser.add_argument("--expq-worker-commit", type=str, default="")
    args = parser.parse_args()

    if os.environ.get("PYTHONHASHSEED") != "0":
        raise SystemExit("Please run with PYTHONHASHSEED=0 for full determinism.")

    if args.expq_worker_shared is not None:
        rec = _run_expQ_worker_inside_subproc(
            args.expq_worker_shared,
            args.expq_worker_arm,
            args.expq_worker_slot,
            args.expq_worker_commit,
            False,
        )
        print(json.dumps(rec))
        return

    if args.data_root is None or args.out_dir is None:
        raise SystemExit("--data-root and --out-dir are required")

    git_commit, git_dirty = _git_state()
    if git_dirty:
        raise SystemExit("Refusing to run benchmark with dirty git tree; commit first.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[v7-unified] commit={git_commit[:7]} dirty={git_dirty} "
        f"py={platform.python_version()} grb={_gurobi_version()} workers={args.workers}",
        flush=True,
    )

    if args.suite in ("expQ", "all"):
        icn_dir = ROOT / "data" / "official" / "icn" / "instances"
        icn_files = sorted(icn_dir.glob("*.json"))
        assert len(icn_files) == 20, len(icn_files)
        q_dir = args.out_dir / "expQ_icn20_matched"
        q_dir.mkdir(parents=True, exist_ok=True)
        shared_dir = q_dir / "shared_init"
        q_out = q_dir / "all_records.jsonl"

        t0 = perf_counter()
        # Step 1: Prepare shared deterministic x_0 + LB_ts + load/bound/init timings per scenario
        shared_files: list[tuple[int, Path]] = []
        for idx, p in enumerate(icn_files):
            sf = _prepare_expQ_shared(p, args.timeout, 1, shared_dir)
            shared_files.append((idx, sf))
        print(f"[expQ] Prepared 20 shared initial schedules in {perf_counter() - t0:.1f}s", flush=True)

        # Step 2: Build balanced permutation-ordered isolated subprocess tasks (60 runs)
        q_tasks: list[tuple[str, str, int, float, str, bool]] = []
        for slot in range(len(EXPQ_ARMS)):
            for idx, sf in shared_files:
                arm = EXPQ_PERMS[idx % len(EXPQ_PERMS)][slot]
                q_tasks.append((str(sf), arm, slot, args.timeout, git_commit, git_dirty))
        assert len(q_tasks) == 60

        all_q: list[dict[str, Any]] = []
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_expQ_subproc, t) for t in q_tasks]
            for fut in as_completed(futs):
                rec = fut.result()
                all_q.append(rec)
                print(
                    f"[expQ] {rec['file']:16s} {rec['config_id']:15s} "
                    f"slot={rec['arm_order_slot']} vars={rec['variables']:9,d} "
                    f"LB={rec['LB_W']:10,d} UB={rec['UB_W']:10,d} gap={rec['gap_pct']:6.2f}% "
                    f"t1st={rec['first_solver_bound_time']} tot={rec['total_time']:.2f}s wall={rec['process_wall_time']:.2f}s",
                    flush=True,
                )
        all_q.sort(key=lambda r: (r["file"], r["config_id"]))
        q_out.write_text("\n".join(json.dumps(r) for r in all_q) + "\n", encoding="utf-8")
        print(f"[expQ] DONE {len(all_q)} records in {perf_counter() - t0:.1f}s -> {q_out}", flush=True)

    if args.suite in ("expR1", "all"):
        r1_dir = args.out_dir / "expR1_lp_ladder"
        r1_dir.mkdir(parents=True, exist_ok=True)
        r1_out = r1_dir / "all_records.jsonl"
        r1_tasks: list[tuple[str, str, str, bool]] = []
        for grp, sub in (
            ("ablation8", "k21-ablation-indep"),
            ("k21_v1_32", "k21-v1-indep"),
            ("k21_v2_16", "k21-v2-indep"),
        ):
            idir = args.data_root / "data_indep" / sub / "instances"
            files = sorted(idir.glob("*.json"))
            assert files, idir
            for p in files:
                r1_tasks.append((grp, str(p), git_commit, git_dirty))
        assert len(r1_tasks) == 56, len(r1_tasks)
        all_r1: list[dict[str, Any]] = []
        t0 = perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_solve_lp_ladder_one, t) for t in r1_tasks]
            for fut in as_completed(futs):
                rec = fut.result()
                all_r1.append(rec)
                print(
                    f"[expR1] {rec['group']:9s} {rec['file']:36s} R={rec['R_star']:3d} "
                    f"+RLT={rec['gain_apron_rlt']:9.1f} +Pad={rec['gain_padberg']:8.1f}({rec['padberg_cuts_added']}) "
                    f"+Clq={rec['gain_clique_rlt']}({rec['clique_cuts_added']})",
                    flush=True,
                )
        all_r1.sort(key=lambda r: (r["group"], r["file"]))
        r1_out.write_text("\n".join(json.dumps(r) for r in all_r1) + "\n", encoding="utf-8")
        print(f"[expR1] DONE {len(all_r1)} records in {perf_counter() - t0:.1f}s -> {r1_out}", flush=True)

    if args.suite in ("expR2", "all"):
        r2_dir = args.out_dir / "expR2_ablation_multiseed"
        r2_dir.mkdir(parents=True, exist_ok=True)
        r2_out = r2_dir / "all_records.jsonl"
        ab_files = sorted((args.data_root / "data_indep" / "k21-ablation-indep" / "instances").glob("*.json"))
        assert len(ab_files) == 8, len(ab_files)
        r2_tasks = [
            (str(p), cfg, seed, args.timeout, git_commit, git_dirty)
            for seed in (1, 2, 3)
            for p in ab_files
            for cfg in ABLATION_CLI_ARGS
        ]
        assert len(r2_tasks) == 168
        all_r2: list[dict[str, Any]] = []
        t0 = perf_counter()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_run_expR2_one, t) for t in r2_tasks]
            done = 0
            for fut in as_completed(futs):
                rec = fut.result()
                all_r2.append(rec)
                done += 1
                if done % 14 == 0 or done == len(r2_tasks):
                    print(
                        f"[expR2] progress {done}/{len(r2_tasks)} "
                        f"(max_tot={max(r['total_time'] for r in all_r2):.2f}s "
                        f"max_wall={max(r['process_wall_time'] for r in all_r2):.2f}s "
                        f"elapsed={perf_counter() - t0:.1f}s)",
                        flush=True,
                    )
        all_r2.sort(key=lambda r: (r["seed"], r["file"], r["config_id"]))
        r2_out.write_text("\n".join(json.dumps(r) for r in all_r2) + "\n", encoding="utf-8")
        print(f"[expR2] DONE {len(all_r2)} records in {perf_counter() - t0:.1f}s -> {r2_out}", flush=True)


if __name__ == "__main__":
    main()
