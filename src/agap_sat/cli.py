from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import subprocess
from pathlib import Path
from time import perf_counter

from .bounds import compute_bound_report, compute_karsu_terminal_remote_optima
from .dual_gap import (
    DualGapMaxSATModel,
    DualGapSATModel,
    solve_flow_gap_sat_mip,
)
from .incremental import IncrementalSATModel, NonIncrementalSATModel
from .instance import load_instance
from .lns import SATLNSModel
from .layout import LayoutMaxSATModel, LayoutPBModel, solve_flow_layout_sat_mip
from .lagrangian import (
    solve_karsu23_rfh,
    solve_lr_exact_mip,
    solve_okur25_lagrangian,
    solve_rfh_cutoff_mip,
    solve_routed_rfh_mip,
)
from .metric_rlt import solve_metric_rlt_mip
from .mip import GurobiMIPModel, MIPUnavailable, solve_flow_sat_mip
from .model import MaxSATModel
from .objective import objective_variable_counts


METHODS = (
    "mip",
    "flow-mip",
    "transport-mip",
    "karsu23-mip",
    "selective-mip",
    "karsu23-rfh",
    "rfh-cutoff-mip",
    "rfh-mip",
    "routed-rfh-mip",
    "okur25-mip",
    "okur25-lr",
    "lr-exact-mip",
    "proposed-exact-v1",
    "metric-rlt-mip",
    "maxsat",
    "incremental",
    "nonincremental",
    "sat-lns",
    "flow-sat-mip",
    "lp-gap-sat",
    "lp-gap-maxsat",
    "flow-gap-sat-mip",
    "layout-maxsat",
    "layout-pb",
    "flow-layout-sat-mip",
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="agap-sat",
        description="Solve lexicographic AGAP and emit one reproducible JSONL record.",
    )
    parser.add_argument("instance", type=Path, help="input instance in JSON format")
    parser.add_argument("--method", choices=METHODS, default="maxsat")
    parser.add_argument(
        "--preset",
        choices=(
            "k21-hard-v1", "k21-layout-v2", "karsu23-paper",
            "okur25-paper", "proposed-exact-v1",
        ),
    )
    parser.add_argument(
        "--objective-encoding",
        choices=("auto", "distance-level", "layout-rect"), default="auto",
    )
    parser.add_argument(
        "--pb-engine", choices=("pysat", "exact", "uwrmaxsat"), default="pysat"
    )
    parser.add_argument("--exact-bin", default="exact")
    parser.add_argument("--uwrmaxsat-bin", default="uwrmaxsat")
    parser.add_argument("--maxpre-bin")
    parser.add_argument("--maxpre-time", type=float, default=0.0)
    parser.add_argument(
        "--search", choices=("binary", "linear", "adaptive"), default="adaptive"
    )
    parser.add_argument(
        "--encoder", choices=("gte", "bdd", "pb-amo-mdd", "pb-amo-adder"),
        default="pb-amo-adder",
    )
    parser.add_argument(
        "--maxsat-engine", choices=("rc2", "stratified"), default="rc2"
    )
    parser.add_argument("--solver", default=None, help="PySAT backend")
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument(
        "--mip-focus", type=int, choices=(0, 1, 2, 3), default=0,
        help="Gurobi search focus; 3 emphasizes lower bounds/proof",
    )
    parser.add_argument(
        "--mip-formulation",
        choices=("transportation", "passenger-flow", "selective-flow", "okur25"),
    )
    parser.add_argument(
        "--disaggregate-ratio", type=float,
        choices=(0.01, 0.05, 0.10, 0.25, 0.50),
        default=0.10,
    )
    parser.add_argument(
        "--lower-bound", choices=("analytical", "lp", "lagrangian"),
        default="analytical",
    )
    parser.add_argument(
        "--primal-heuristic", choices=("karsu23", "sat-lns", "both"),
        default="karsu23",
    )
    parser.add_argument(
        "--conflict-form", choices=("pairwise", "clique"), default="clique"
    )
    parser.add_argument(
        "--lr-update", choices=("subgradient", "bundle"), default="subgradient"
    )
    parser.add_argument(
        "--lr-budget-ratio", type=float, choices=(0.10, 0.25, 0.50), default=0.25
    )
    parser.add_argument(
        "--rfh-budget-ratio", type=float, choices=(0.05, 0.10), default=0.10
    )
    parser.add_argument("--rfh-initial-beta", type=int, default=6)
    parser.add_argument(
        "--direct-okur25-columns", type=int, choices=(0, 30000, 100000),
        default=30000,
    )
    parser.add_argument("--hybrid-min-columns", type=int, default=0)
    parser.add_argument("--hybrid-max-columns", type=int, default=0)
    parser.add_argument(
        "--apron-rlt", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--keep-full-y", action=argparse.BooleanOptionalAction, default=False
    )
    parser.add_argument(
        "--padberg-cuts", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--rc-apron-fixing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--apron-probing", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--clique-rlt", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--clique-cuts-sep", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--contact-mode", choices=("auto", "flow", "cuts"), default="auto"
    )
    parser.add_argument("--config-id")
    parser.add_argument("--dataset-id")
    parser.add_argument("--split-label")
    parser.add_argument("--profile", choices=("K21", "EXT"))
    parser.add_argument(
        "--preprocess", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--strong-bounds", action="store_true",
        help="also compute the optional four-index LP lower bound",
    )
    parser.add_argument("--symmetry", action="store_true")
    parser.add_argument(
        "--lns-budget-ratio", type=float, choices=(0.0, 0.10, 0.25, 0.50),
        default=None,
    )
    parser.add_argument(
        "--hybrid-policy", choices=("fixed", "adaptive"), default=None
    )
    parser.add_argument(
        "--dual-gap", choices=("rounded", "polished"), default="rounded"
    )
    parser.add_argument(
        "--mip-polish-time", type=float, choices=(0.0, 2.0, 5.0), default=0.0
    )
    parser.add_argument(
        "--sat-budget-ratio", type=float, choices=(0.10, 0.25, 0.50),
        default=None,
    )
    parser.add_argument(
        "--gap-engine", choices=("incremental", "maxsat", "roundingsat"),
        default="incremental",
    )
    parser.add_argument(
        "--channeling", choices=("levels", "transportation", "and"),
        default="levels",
    )
    parser.add_argument("--output", type=Path, help="write one JSONL record")
    parser.add_argument("--append", action="store_true", help="append to --output")
    parser.add_argument("--export-wcnf", type=Path)
    return parser


def _peak_memory_mb() -> float:
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system() == "Darwin":
        return value / (1024 * 1024)
    return value / 1024


def _system_memory_mb() -> float | None:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        return pages * page_size / (1024 * 1024)
    except (AttributeError, OSError, ValueError):
        return None


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=Path(__file__).resolve().parents[2],
            check=True, capture_output=True, text=True, timeout=2,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _git_dirty() -> bool | None:
    try:
        output = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=Path(__file__).resolve().parents[2], check=True,
            capture_output=True, text=True, timeout=2,
        ).stdout
        return bool(output.strip())
    except (OSError, subprocess.SubprocessError):
        return None


def _gap(lower: int | None, upper: int | None) -> float | None:
    if lower is None or upper is None:
        return None
    if upper == 0:
        return 0.0 if lower == 0 else None
    return max(0.0, (upper - lower) / abs(upper))


def _profile(instance) -> str:
    return "K21" if instance.profile == "karsu2021" else "EXT"


def _estimated_okur25_columns(instance) -> int:
    by_id = {flight.id: flight for flight in instance.flights}
    return sum(
        len(by_id[transfer.origin].eligible_gates)
        * len(by_id[transfer.destination].eligible_gates)
        for transfer in instance.transfers
    ) + sum(len(flight.eligible_gates) for flight in instance.flights)


def _result_record(
    args, instance, solution, elapsed: float, bound_components: dict
) -> dict:
    bound_components = dict(bound_components)
    lagrangian_bound = getattr(solution, "lagrangian_bound", None)
    if lagrangian_bound is not None:
        bound_components["walking_lagrangian_lb"] = lagrangian_bound
        bound_components["walking_lb"] = max(
            bound_components.get("walking_lb", lagrangian_bound),
            lagrangian_bound,
        )
    assignments = getattr(solution, "assignments", {})
    objective = getattr(solution, "objective", None)
    remote = (
        sum(gate in instance.remote_gates for gate in assignments.values())
        if assignments else None
    )
    exact_remote = bound_components["remote_exact_karsu"]
    reported_lower_r = getattr(solution, "remote_lower_bound", None)
    reported_upper_r = getattr(solution, "remote_upper_bound", None)
    lower_r = reported_lower_r if reported_lower_r is not None else (
        exact_remote if exact_remote is not None else max(
            bound_components["remote_demand_lb"],
            bound_components["remote_matching_lb"],
        )
    )
    upper_r = reported_upper_r if reported_upper_r is not None else remote
    lower_w = getattr(solution, "lower_bound", None)
    analytical_lower_w = bound_components.get("walking_lb")
    lower_candidates = [
        value for value in (lower_w, analytical_lower_w) if value is not None
    ]
    lower_w = max(lower_candidates) if lower_candidates else None
    upper_w = objective.total if objective else None
    if lower_w is not None and upper_w is not None:
        lower_w = min(lower_w, upper_w)
    sat_clause_parts = [
        getattr(solution, "hard_clauses", 0),
        getattr(solution, "soft_clauses", 0),
        getattr(solution, "base_clauses", 0),
        getattr(solution, "pb_clauses", 0),
    ]
    clauses = sum(sat_clause_parts) if any(sat_clause_parts) else None
    constraints = getattr(solution, "constraints", None)
    try:
        pysat_version = importlib.metadata.version("python-sat")
    except importlib.metadata.PackageNotFoundError:
        pysat_version = "unknown"
    try:
        gurobi_version = importlib.metadata.version("gurobipy")
    except importlib.metadata.PackageNotFoundError:
        gurobi_version = "unavailable"
    terminal_remote = (
        compute_karsu_terminal_remote_optima(instance)
        if instance.profile == "karsu2021" else {}
    )
    objective_representation = getattr(solution, "objective_encoding", None) or (
        (
            "lp-dual-gap-levels" if args.channeling == "levels"
            else "lp-dual-gap+transport-z"
        ) if args.method in {
            "lp-gap-sat", "lp-gap-maxsat", "flow-gap-sat-mip"
        }
        else "distance-level+transport-z" if args.method == "flow-sat-mip"
        else "distance-level" if args.method in {
            "incremental", "nonincremental", "sat-lns"
        }
        else "passenger-flow" if args.method in {
            "karsu23-mip", "karsu23-rfh", "lr-exact-mip",
            "proposed-exact-v1", "rfh-cutoff-mip", "rfh-mip", "routed-rfh-mip",
        }
        else "selective-flow" if args.method == "selective-mip"
        else "okur25-four-index" if args.method in {"okur25-mip", "okur25-lr"}
        else "metric-rlt" if args.method == "metric-rlt-mip"
        else "soft-pair" if args.method == "maxsat"
        else "transport-z"
    )
    if args.method == "metric-rlt-mip" or (
        args.method in {"mip", "karsu23-rfh"} and len(instance.flights) * len(instance.gates) > 5000
    ):
        x_only = sum(len(f.eligible_gates) for f in instance.flights)
        variables_before = x_only + len(instance.flights) * len(instance.gates) * len(instance.gates)
        variables_after = getattr(solution, "variables", x_only)
    else:
        variables_before, variables_after = objective_variable_counts(
            instance, objective_representation
        )
    return {
        "instance": instance.name,
        "instance_checksum": hashlib.sha256(args.instance.read_bytes()).hexdigest(),
        "profile": _profile(instance),
        "dataset_id": args.dataset_id,
        "split": args.split_label,
        "config_id": args.config_id,
        "method": args.method,
        "solver_version": (
            (
                f"{getattr(solution, 'external_solver_version')}"
                f"+gurobi/{gurobi_version}"
                if getattr(solution, "external_solver_version", None)
                and getattr(solution, "gurobi_time", 0.0) > 0
                else getattr(solution, "external_solver_version", None)
            )
            or (
                f"python-sat/{pysat_version}:{args.solver}+gurobi/{gurobi_version}"
                if args.method in {
                    "flow-sat-mip", "flow-gap-sat-mip", "flow-layout-sat-mip"
                }
                else f"gurobi/{gurobi_version}"
                if args.method in {
                    "mip", "flow-mip", "transport-mip", "karsu23-mip",
                    "selective-mip", "karsu23-rfh", "okur25-mip", "okur25-lr",
                    "lr-exact-mip", "proposed-exact-v1", "rfh-cutoff-mip", "rfh-mip",
                    "routed-rfh-mip", "metric-rlt-mip",
                }
                else f"python-sat/{pysat_version}:{args.solver}"
            )
        ),
        "solver": args.solver,
        "preset": args.preset,
        "seed": args.seed,
        "threads": args.threads,
        "git_commit": _git_commit(),
        "git_dirty": _git_dirty(),
        "os": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        "system_memory_mb": _system_memory_mb(),
        "mip_focus": args.mip_focus,
        "requested_mip_formulation": args.mip_formulation,
        "disaggregate_ratio": args.disaggregate_ratio,
        "disaggregated_origins": getattr(solution, "disaggregated_origins", 0),
        "requested_lower_bound": args.lower_bound,
        "lower_bound_method": (
            "lagrangian"
            if args.method in {"okur25-lr", "lr-exact-mip", "proposed-exact-v1"}
            else args.lower_bound
        ),
        "primal_heuristic": args.primal_heuristic,
        "conflict_form": getattr(solution, "conflict_form", args.conflict_form),
        "clique_count": getattr(solution, "clique_count", None),
        "timeout": args.timeout,
        "timeout_enforced": args.method in {
            "maxsat", "incremental", "nonincremental", "sat-lns", "mip",
            "flow-mip", "transport-mip", "karsu23-mip", "okur25-mip",
            "selective-mip",
            "karsu23-rfh", "okur25-lr", "lr-exact-mip",
            "proposed-exact-v1", "rfh-cutoff-mip", "rfh-mip", "routed-rfh-mip",
            "metric-rlt-mip",
            "flow-sat-mip", "lp-gap-sat",
            "lp-gap-maxsat", "flow-gap-sat-mip", "layout-maxsat",
            "layout-pb", "flow-layout-sat-mip",
        },
        "encoder": args.encoder if args.method in {
            "incremental", "nonincremental", "sat-lns", "flow-sat-mip",
            "lp-gap-sat", "flow-gap-sat-mip",
        } else None,
        "maxsat_engine": (
            args.maxsat_engine
            if args.method in {"maxsat", "lp-gap-maxsat", "layout-maxsat"} else None
        ),
        "pb_engine": args.pb_engine if args.method in {
            "layout-pb", "flow-layout-sat-mip"
        } else None,
        "lns_budget_ratio": (
            args.lns_budget_ratio if args.method == "flow-sat-mip" else None
        ),
        "hybrid_policy": (
            args.hybrid_policy if args.method in {
                "flow-sat-mip", "flow-layout-sat-mip"
            } else None
        ),
        "dual_gap_mode": (
            args.dual_gap if args.method in {
                "lp-gap-sat", "lp-gap-maxsat", "flow-gap-sat-mip"
            } else None
        ),
        "gap_engine": (
            args.gap_engine if args.method == "flow-gap-sat-mip"
            else "incremental" if args.method == "lp-gap-sat"
            else "maxsat" if args.method == "lp-gap-maxsat" else None
        ),
        "mip_polish_time": getattr(solution, "mip_polish_time", None),
        "sat_budget_ratio": (
            args.sat_budget_ratio if args.method in {
                "flow-gap-sat-mip", "flow-layout-sat-mip"
            } else None
        ),
        "channeling": (
            args.channeling if args.method in {
                "lp-gap-sat", "lp-gap-maxsat", "flow-gap-sat-mip"
            } else None
        ),
        "search": args.search if args.method in {
            "incremental", "nonincremental", "lp-gap-sat",
        } else None,
        "preprocess": args.preprocess,
        "symmetry": args.symmetry,
        "status": solution.status,
        "R": remote,
        "R_D_star": terminal_remote.get("domestic"),
        "R_I_star": terminal_remote.get("international"),
        "R_star_by_terminal": terminal_remote,
        "W": upper_w,
        "LB_R": lower_r,
        "UB_R": upper_r,
        "LB_W": lower_w,
        "UB_W": upper_w,
        "raw_obj_bound": getattr(solution, "raw_obj_bound", None),
        "fixing_breakdown": getattr(solution, "fixing_breakdown", None),
        "terminal_residual_quotas": getattr(solution, "terminal_residual_quotas", None),
        "bound_trace": getattr(solution, "bound_trace", None),
        "gap": _gap(lower_w, upper_w),
        "time_to_best": getattr(solution, "time_to_best", elapsed if objective else None),
        "time_to_proof": getattr(
            solution, "time_to_proof", elapsed if solution.status == "OPTIMUM" else None
        ),
        "total_time": elapsed,
        "reporting_reserve": getattr(args, "reporting_reserve", None),
        "sat_calls": getattr(solution, "solve_calls", None),
        "variables": getattr(solution, "variables", None),
        "variables_before_preprocess": variables_before,
        "variables_after_preprocess": variables_after,
        "objective_encoding": objective_representation,
        "requested_objective_encoding": args.objective_encoding,
        "objective_representation": objective_representation,
        "mip_formulation": getattr(solution, "mip_formulation", None) or (
            "transportation-continuous-z" if args.method in {
                "mip", "flow-mip", "flow-sat-mip", "flow-gap-sat-mip",
                "flow-layout-sat-mip",
            } else None
        ),
        "clauses": clauses,
        "constraints": constraints,
        "peak_memory_mb": _peak_memory_mb(),
        "gurobi_time": getattr(solution, "gurobi_time", 0.0),
        "model_build_time": getattr(solution, "model_build_time", None),
        "root_relaxation_time": getattr(solution, "root_relaxation_time", None),
        "sat_time": getattr(solution, "sat_time", 0.0),
        "load_time": getattr(args, "load_time", None),
        "flow_time": getattr(args, "flow_time", None),
        "load_flow_time": getattr(args, "load_flow_time", None),
        "bound_preprocess_time": getattr(args, "bound_preprocess_time", None),
        "solve_time": getattr(args, "solve_time", elapsed),
        "preprocess_time": (
            getattr(solution, "preprocess_time", 0.0)
            + getattr(args, "bound_preprocess_time", 0.0)
        ),
        "heuristic_method": getattr(solution, "heuristic_method", None),
        "heuristic_time": getattr(solution, "heuristic_time", 0.0),
        "ub_time": getattr(solution, "time_to_best", None),
        "proof_time": getattr(solution, "time_to_proof", None),
        "lp_bound": getattr(solution, "lp_bound", None),
        "integer_dual_bound": getattr(solution, "integer_dual_bound", None),
        "dual_gap": getattr(solution, "dual_gap", None),
        "dual_certificate_valid": getattr(
            solution, "dual_certificate_valid", None
        ),
        "dual_certificate_hash": getattr(
            solution, "dual_certificate_hash", None
        ),
        "gap_terms_before": getattr(solution, "gap_terms_before", None),
        "gap_terms_after": getattr(solution, "gap_terms_after", None),
        "x_hardened": getattr(solution, "x_hardened", None),
        "z_hardened": getattr(solution, "z_hardened", None),
        "cliques_forced": getattr(solution, "cliques_forced", None),
        "gap_encoding_time": getattr(solution, "gap_encoding_time", None),
        "gap_sat_time": getattr(solution, "gap_sat_time", None),
        "selected_route": getattr(solution, "selected_route", None),
        "layout_mode": getattr(solution, "layout_mode", None),
        "distance_reconstruction_valid": getattr(
            solution, "distance_reconstruction_valid", None
        ),
        "membership_variables": getattr(solution, "membership_variables", None),
        "rectangle_terms": getattr(solution, "rectangle_terms", None),
        "distinct_soft_clauses": getattr(solution, "distinct_soft_clauses", None),
        "maxpre_time": getattr(solution, "maxpre_time", None),
        "external_solver": getattr(solution, "external_solver", None),
        "external_solver_version": getattr(
            solution, "external_solver_version", None
        ),
        "external_lower_bound": getattr(solution, "external_lower_bound", None),
        "lagrangian_bound": getattr(solution, "lagrangian_bound", None),
        "lagrangian_iterations": getattr(solution, "lagrangian_iterations", None),
        "lagrangian_time": getattr(solution, "lagrangian_time", None),
        "lagrangian_update": getattr(solution, "lagrangian_update", None),
        "lagrangian_certificate_valid": getattr(
            solution, "lagrangian_certificate_valid", None
        ),
        "lr_budget_ratio": args.lr_budget_ratio,
        "bound_certificate_hash": getattr(
            solution, "bound_certificate_hash", None
        ),
        "model_fingerprint": getattr(solution, "model_fingerprint", None),
        "first_lp_bound_time": getattr(solution, "first_lp_bound_time", None),
        "fixing_count": getattr(solution, "fixing_count", None),
        "rfh_budget_ratio": args.rfh_budget_ratio,
        "rfh_initial_beta": args.rfh_initial_beta,
        "direct_okur25_columns": args.direct_okur25_columns,
        "hybrid_min_columns": args.hybrid_min_columns,
        "hybrid_max_columns": args.hybrid_max_columns,
        "estimated_okur25_columns": _estimated_okur25_columns(instance),
        "primal_integral": getattr(solution, "primal_integral", None),
        "dual_integral": getattr(solution, "dual_integral", None),
        "termination_reason": getattr(
            solution, "termination_reason", None
        ) or solution.status,
        "objective": None if objective is None else {
            "transfer": objective.transfer,
            "departure": objective.departure,
            "arrival": objective.arrival,
            "total": objective.total,
        },
        "assignments": assignments,
        "bound_components": bound_components,
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.preset == "karsu23-paper":
        args.conflict_form = "clique"
        args.mip_formulation = "passenger-flow"
        args.primal_heuristic = "karsu23"
        args.rfh_initial_beta = 6
    elif args.preset == "okur25-paper":
        args.conflict_form = "clique"
        args.mip_formulation = "okur25"
    elif args.preset == "proposed-exact-v1":
        args.conflict_form = "clique"
        args.mip_focus = 3
    preset_enabled = args.preset in {
        "k21-hard-v1", "k21-layout-v2", "proposed-exact-v1"
    }
    if args.solver is None:
        args.solver = "cadical195" if preset_enabled else "g3"
    if args.hybrid_policy is None:
        args.hybrid_policy = "adaptive" if preset_enabled else "fixed"
    if args.lns_budget_ratio is None:
        args.lns_budget_ratio = 0.50 if preset_enabled else 0.25
    if args.sat_budget_ratio is None:
        args.sat_budget_ratio = 0.25
    if args.timeout <= 0:
        raise SystemExit("--timeout must be positive")
    if args.threads <= 0:
        raise SystemExit("--threads must be positive")
    run_started = perf_counter()
    load_timing: dict[str, float] = {}
    instance = load_instance(args.instance, timing=load_timing)
    args.load_time = load_timing.get("load_time", 0.0)
    args.flow_time = load_timing.get("flow_time", 0.0)
    args.load_flow_time = perf_counter() - run_started
    args.bound_preprocess_time = 0.0
    precomputed_bounds = None
    actual_profile = _profile(instance)
    if args.profile and args.profile != actual_profile:
        raise SystemExit(
            f"--profile {args.profile} does not match instance profile {actual_profile}"
        )

    exact_mip_methods = {
        "mip", "flow-mip", "transport-mip", "karsu23-mip", "selective-mip",
        "okur25-mip"
    }
    if args.method in exact_mip_methods or args.method == "metric-rlt-mip":
        bound_started = perf_counter()
        precomputed_bounds = compute_bound_report(
            instance, include_lp=(args.strong_bounds or args.lower_bound == "lp")
        ).to_dict()
        args.bound_preprocess_time = perf_counter() - bound_started

    started = perf_counter()
    args.reporting_reserve = min(10.0, max(1.0, args.timeout * 0.10))
    solve_timeout = max(
        0.001,
        args.timeout - args.load_flow_time - args.bound_preprocess_time
        - args.reporting_reserve,
    )
    try:
        if args.method == "maxsat":
            model = MaxSATModel(
                instance,
                use_amo_timeslot=args.preprocess,
                use_apron_lb=args.preprocess,
                use_symmetry=args.symmetry,
            )
            if args.export_wcnf:
                model.export_wcnf(args.export_wcnf)
            solution = model.solve(
                solver=args.solver,
                engine=args.maxsat_engine,
                timeout=solve_timeout,
            )
        elif args.method == "incremental":
            if args.encoder == "bdd":
                raise SystemExit("BDD is fixed-bound; use --method nonincremental")
            solution = IncrementalSATModel(
                instance, include_lp_bound=args.strong_bounds,
                use_symmetry=args.symmetry,
                use_preprocess=args.preprocess,
            ).solve(args.solver, args.search, args.encoder, timeout=solve_timeout)
        elif args.method == "nonincremental":
            solution = NonIncrementalSATModel(
                instance, include_lp_bound=args.strong_bounds,
                use_symmetry=args.symmetry,
                use_preprocess=args.preprocess,
            ).solve(args.solver, args.search, args.encoder, timeout=solve_timeout)
        elif args.method == "sat-lns":
            solution = SATLNSModel(
                instance, seed=args.seed, include_lp_bound=args.strong_bounds,
                use_symmetry=args.symmetry,
                use_preprocess=args.preprocess,
            ).solve(args.solver, solve_timeout, args.encoder)
        elif args.method == "lp-gap-sat":
            solution = DualGapSATModel(
                instance,
                dual_mode=args.dual_gap,
                channeling=args.channeling,
                use_symmetry=args.symmetry,
                use_preprocess=args.preprocess,
            ).solve(
                args.solver, args.search, args.encoder, timeout=solve_timeout
            )
        elif args.method == "lp-gap-maxsat":
            solution = DualGapMaxSATModel(
                instance,
                dual_mode=args.dual_gap,
                channeling=args.channeling,
                use_symmetry=args.symmetry,
                use_preprocess=args.preprocess,
            ).solve(
                args.solver, args.maxsat_engine, timeout=solve_timeout
            )
        elif args.method == "layout-maxsat":
            model = LayoutMaxSATModel(
                instance,
                objective_encoding=args.objective_encoding,
                use_amo_timeslot=args.preprocess,
                use_apron_lb=args.preprocess,
                use_symmetry=args.symmetry,
            )
            if args.export_wcnf:
                model.export_wcnf(args.export_wcnf)
            solution = model.solve(
                args.solver, args.maxsat_engine, timeout=solve_timeout
            )
        elif args.method == "layout-pb":
            solution = LayoutPBModel(
                instance,
                objective_encoding=args.objective_encoding,
                use_amo_timeslot=args.preprocess,
                use_apron_lb=args.preprocess,
                use_symmetry=args.symmetry,
            ).solve(
                solver=args.solver,
                timeout=solve_timeout,
                engine=args.pb_engine,
                exact_bin=args.exact_bin,
                uwrmaxsat_bin=args.uwrmaxsat_bin,
                maxpre_bin=args.maxpre_bin,
                maxpre_time=args.maxpre_time,
            )
        elif args.method in exact_mip_methods:
            if args.lower_bound == "lagrangian":
                raise SystemExit(
                    "--lower-bound lagrangian requires --method lr-exact-mip"
                )
            default_formulation = {
                "karsu23-mip": "passenger-flow",
                "selective-mip": "selective-flow",
                "okur25-mip": "okur25",
            }.get(args.method, "transportation")
            solution = GurobiMIPModel(instance).solve(
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                flow_fixed=args.method in {
                    "flow-mip", "transport-mip", "karsu23-mip", "selective-mip",
                    "okur25-mip"
                },
                mip_focus=args.mip_focus,
                walking_lower_bound=precomputed_bounds["walking_lb"],
                formulation=args.mip_formulation or default_formulation,
                conflict_form=args.conflict_form,
                disaggregate_ratio=args.disaggregate_ratio,
            )
        elif args.method == "okur25-lr":
            solution = solve_okur25_lagrangian(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                update=args.lr_update,
                conflict_form=args.conflict_form,
                primal_heuristic=args.primal_heuristic,
            ).solution
        elif args.method == "karsu23-rfh":
            solution = solve_karsu23_rfh(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                conflict_form=args.conflict_form,
                initial_beta=args.rfh_initial_beta,
            )
        elif args.method == "rfh-cutoff-mip":
            solution = solve_rfh_cutoff_mip(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                conflict_form=args.conflict_form,
                heuristic_ratio=args.rfh_budget_ratio,
                initial_beta=args.rfh_initial_beta,
            )
        elif args.method == "rfh-mip":
            solution = solve_rfh_cutoff_mip(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                conflict_form=args.conflict_form,
                heuristic_ratio=args.rfh_budget_ratio,
                initial_beta=args.rfh_initial_beta,
                strict_cutoff=False,
            )
        elif args.method == "routed-rfh-mip":
            solution = solve_routed_rfh_mip(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                conflict_form=args.conflict_form,
                heuristic_ratio=args.rfh_budget_ratio,
                initial_beta=args.rfh_initial_beta,
                hybrid_min_columns=args.hybrid_min_columns,
                hybrid_max_columns=args.hybrid_max_columns,
            )
        elif args.method == "lr-exact-mip":
            solution = solve_lr_exact_mip(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                update=args.lr_update,
                conflict_form=args.conflict_form,
                primal_heuristic=args.primal_heuristic,
                lr_ratio=args.lr_budget_ratio,
                heuristic_ratio=args.rfh_budget_ratio,
                direct_okur25_columns=0,
            )
        elif args.method == "proposed-exact-v1":
            solution = solve_lr_exact_mip(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                update=args.lr_update,
                conflict_form=args.conflict_form,
                primal_heuristic=args.primal_heuristic,
                lr_ratio=args.lr_budget_ratio,
                heuristic_ratio=args.rfh_budget_ratio,
                direct_okur25_columns=args.direct_okur25_columns,
                hybrid_min_columns=args.hybrid_min_columns,
                hybrid_max_columns=args.hybrid_max_columns,
            )
        elif args.method == "metric-rlt-mip":
            solution = solve_metric_rlt_mip(
                instance,
                timeout=solve_timeout,
                threads=args.threads,
                seed=args.seed,
                use_apron_rlt=args.apron_rlt,
                use_padberg=args.padberg_cuts,
                use_probing=args.apron_probing,
                use_clique_rlt=args.clique_rlt,
                contact_mode=args.contact_mode,
                mip_focus=args.mip_focus,
                walking_lower_bound=precomputed_bounds["walking_lb"],
                keep_full_y=args.keep_full_y,
                use_rc_apron=args.rc_apron_fixing,
                use_clique_cuts_sep=args.clique_cuts_sep,
            )
        elif args.method == "flow-sat-mip":
            solution = solve_flow_sat_mip(
                instance,
                timeout=solve_timeout,
                sat_ratio=args.lns_budget_ratio,
                solver=args.solver,
                encoder=args.encoder,
                seed=args.seed,
                threads=args.threads,
                include_lp_bound=args.strong_bounds,
                use_symmetry=args.symmetry,
                use_preprocess=args.preprocess,
                hybrid_policy=args.hybrid_policy,
            )
        elif args.method == "flow-layout-sat-mip":
            solution = solve_flow_layout_sat_mip(
                instance,
                timeout=solve_timeout,
                sat_ratio=args.sat_budget_ratio,
                solver=args.solver,
                pb_engine=args.pb_engine,
                exact_bin=args.exact_bin,
                uwrmaxsat_bin=args.uwrmaxsat_bin,
                maxpre_bin=args.maxpre_bin,
                maxpre_time=args.maxpre_time,
                objective_encoding=args.objective_encoding,
                seed=args.seed,
                threads=args.threads,
                hybrid_policy=args.hybrid_policy,
                use_preprocess=args.preprocess,
                use_symmetry=args.symmetry,
                mip_focus=args.mip_focus,
            )
        else:
            solution = solve_flow_gap_sat_mip(
                instance,
                timeout=solve_timeout,
                sat_ratio=args.sat_budget_ratio,
                solver=args.solver,
                encoder=args.encoder,
                search=args.search,
                dual_mode=args.dual_gap,
                gap_engine=args.gap_engine,
                mip_polish_time=args.mip_polish_time,
                channeling=args.channeling,
                seed=args.seed,
                threads=args.threads,
                use_symmetry=args.symmetry,
                use_preprocess=args.preprocess,
                mip_focus=args.mip_focus,
            )
    except MIPUnavailable as error:
        raise SystemExit(str(error)) from error

    bound_components = precomputed_bounds
    if bound_components is None:
        bound_components = getattr(solution, "bound_components", None)
    if bound_components is None:
        bound_components = compute_bound_report(
            instance, include_lp=args.strong_bounds
        ).to_dict()
    args.solve_time = perf_counter() - started
    elapsed = perf_counter() - run_started
    record = _result_record(
        args, instance, solution, elapsed, bound_components
    )
    rendered = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    print(rendered)
    if args.output:
        mode = "a" if args.append else "w"
        with args.output.open(mode, encoding="utf-8") as stream:
            stream.write(rendered + "\n")
    return 0 if solution.status in {"OPTIMUM", "FEASIBLE", "TIME_LIMIT"} else 2


if __name__ == "__main__":
    raise SystemExit(main())
