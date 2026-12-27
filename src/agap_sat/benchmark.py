from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from time import perf_counter
from pathlib import Path


def _run_key(record: dict) -> tuple[str, str, float, int]:
    return (
        str(record["instance_checksum"]),
        str(record["method"]),
        float(record["timeout"]),
        int(record["seed"]),
    )


def _configuration(
    encoder: str,
    search: str,
    lns_ratio: float,
    maxsat_engine: str,
    preprocess: bool,
    strong_bounds: bool,
    symmetry: bool,
    solver: str = "g3",
    hybrid_policy: str = "fixed",
    preset: str | None = None,
    dual_gap: str = "rounded",
    mip_polish_time: float = 0.0,
    sat_budget_ratio: float = 0.25,
    gap_engine: str = "incremental",
    channeling: str = "levels",
    mip_focus: int = 0,
    objective_encoding: str = "auto",
    pb_engine: str = "pysat",
    exact_bin: str = "exact",
    uwrmaxsat_bin: str = "uwrmaxsat",
    maxpre_bin: str | None = None,
    maxpre_time: float = 0.0,
    mip_formulation: str | None = None,
    lower_bound: str = "analytical",
    primal_heuristic: str = "karsu23",
    conflict_form: str = "clique",
    lr_update: str = "subgradient",
    lr_budget_ratio: float = 0.25,
) -> dict:
    return {
        "encoder": encoder,
        "search": search,
        "lns_budget_ratio": lns_ratio,
        "maxsat_engine": maxsat_engine,
        "preprocess": preprocess,
        "strong_bounds": strong_bounds,
        "symmetry": symmetry,
        "solver": solver,
        "hybrid_policy": hybrid_policy,
        "preset": preset,
        "dual_gap_mode": dual_gap,
        "mip_polish_time": mip_polish_time,
        "sat_budget_ratio": sat_budget_ratio,
        "gap_engine": gap_engine,
        "channeling": channeling,
        "mip_focus": mip_focus,
        "requested_objective_encoding": objective_encoding,
        "pb_engine": pb_engine,
        "exact_bin": exact_bin,
        "uwrmaxsat_bin": uwrmaxsat_bin,
        "maxpre_bin": maxpre_bin,
        "maxpre_time": maxpre_time,
        "requested_mip_formulation": mip_formulation,
        "requested_lower_bound": lower_bound,
        "primal_heuristic": primal_heuristic,
        "conflict_form": conflict_form,
        "lagrangian_update": lr_update,
        "lr_budget_ratio": lr_budget_ratio,
    }


def _completed_runs(output: Path, configuration: dict) -> set[tuple[str, str, float, int]]:
    """Read finished runs and reject mixing two configurations in one file."""

    if not output.exists():
        return set()
    completed = set()
    for line_number, line in enumerate(
        output.read_text(encoding="utf-8").splitlines(), 1
    ):
        if not line.strip():
            continue
        record = json.loads(line)
        for field, expected in configuration.items():
            if field in record and record[field] is not None and record[field] != expected:
                raise ValueError(
                    f"{output}:{line_number}: {field}={record[field]!r} does not "
                    f"match requested {expected!r}; use a separate output file"
                )
        if record.get("status") != "ERROR":
            completed.add(_run_key(record))
    return completed


def _timeout_record(
    path: Path, profile: str, method: str, timeout: float, seed: int
) -> dict:
    return {
        "instance": path.stem,
        "instance_checksum": hashlib.sha256(path.read_bytes()).hexdigest(),
        "profile": profile,
        "method": method,
        "seed": seed,
        "threads": 1,
        "timeout": timeout,
        "status": "TIME_LIMIT",
        "R": None,
        "W": None,
        "LB_R": None,
        "UB_R": None,
        "LB_W": None,
        "UB_W": None,
        "gap": None,
        "time_to_best": None,
        "time_to_proof": None,
        "total_time": timeout,
        "sat_calls": None,
        "variables": None,
        "clauses": None,
        "constraints": None,
        "peak_memory_mb": None,
        "gurobi_time": 0.0,
        "objective": None,
        "assignments": {},
        "bound_components": {},
        "external_timeout": True,
    }


def _error_record(
    path: Path,
    profile: str,
    method: str,
    timeout: float,
    seed: int,
    message: str,
) -> dict:
    record = _timeout_record(path, profile, method, timeout, seed)
    record.update({
        "status": "ERROR",
        "total_time": 0.0,
        "external_timeout": False,
        "error": message,
    })
    return record


def run_manifest(
    manifest_path: Path,
    split: str,
    output: Path,
    methods: list[str],
    timeouts: list[float],
    seeds: list[int],
    encoder: str,
    search: str,
    lns_ratio: float,
    maxsat_engine: str = "rc2",
    preprocess: bool = True,
    strong_bounds: bool = False,
    symmetry: bool = False,
    resume: bool = True,
    solver: str = "g3",
    hybrid_policy: str = "fixed",
    preset: str | None = None,
    dual_gap: str = "rounded",
    mip_polish_time: float = 0.0,
    sat_budget_ratio: float = 0.25,
    gap_engine: str = "incremental",
    channeling: str = "levels",
    mip_focus: int = 0,
    objective_encoding: str = "auto",
    pb_engine: str = "pysat",
    exact_bin: str = "exact",
    uwrmaxsat_bin: str = "uwrmaxsat",
    maxpre_bin: str | None = None,
    maxpre_time: float = 0.0,
    mip_formulation: str | None = None,
    lower_bound: str = "analytical",
    primal_heuristic: str = "karsu23",
    conflict_form: str = "clique",
    lr_update: str = "subgradient",
    lr_budget_ratio: float = 0.25,
) -> None:
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest[split]
    configuration = _configuration(
        encoder, search, lns_ratio, maxsat_engine, preprocess,
        strong_bounds, symmetry, solver, hybrid_policy, preset,
        dual_gap, mip_polish_time, sat_budget_ratio, gap_engine, channeling,
        mip_focus, objective_encoding, pb_engine, exact_bin, uwrmaxsat_bin,
        maxpre_bin, maxpre_time, mip_formulation, lower_bound,
        primal_heuristic, conflict_form, lr_update, lr_budget_ratio,
    )
    completed_runs = _completed_runs(output, configuration) if resume else set()
    output.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "w"
    with output.open(mode, encoding="utf-8") as stream:
        for entry in entries:
            path = Path(entry["path"])
            for timeout in timeouts:
                for seed in seeds:
                    for method in methods:
                        checksum = str(entry["checksum"])
                        run_key = (checksum, method, float(timeout), int(seed))
                        if run_key in completed_runs:
                            continue
                        command = [
                            sys.executable, "-m", "agap_sat", str(path),
                            "--method", method,
                            "--timeout", str(timeout),
                            "--seed", str(seed),
                            "--threads", "1",
                            "--encoder", encoder,
                            "--search", search,
                            "--lns-budget-ratio", str(lns_ratio),
                            "--maxsat-engine", maxsat_engine,
                            "--profile", entry["profile"],
                            "--solver", solver,
                            "--hybrid-policy", hybrid_policy,
                            "--dual-gap", dual_gap,
                            "--mip-polish-time", str(mip_polish_time),
                            "--sat-budget-ratio", str(sat_budget_ratio),
                            "--gap-engine", gap_engine,
                            "--channeling", channeling,
                            "--mip-focus", str(mip_focus),
                            "--objective-encoding", objective_encoding,
                            "--pb-engine", pb_engine,
                            "--exact-bin", exact_bin,
                            "--uwrmaxsat-bin", uwrmaxsat_bin,
                            "--maxpre-time", str(maxpre_time),
                            "--lower-bound", lower_bound,
                            "--primal-heuristic", primal_heuristic,
                            "--conflict-form", conflict_form,
                            "--lr-update", lr_update,
                            "--lr-budget-ratio", str(lr_budget_ratio),
                        ]
                        if mip_formulation:
                            command.extend(["--mip-formulation", mip_formulation])
                        if maxpre_bin:
                            command.extend(["--maxpre-bin", maxpre_bin])
                        if preset:
                            command.extend(["--preset", preset])
                        if not preprocess:
                            command.append("--no-preprocess")
                        if strong_bounds:
                            command.append("--strong-bounds")
                        if symmetry:
                            command.append("--symmetry")
                        wall_started = perf_counter()
                        try:
                            completed = subprocess.run(
                                command,
                                check=False,
                                capture_output=True,
                                text=True,
                                # The external wall clock includes interpreter
                                # startup and is the final guard for methods
                                # without a native interruptible timeout.
                                timeout=timeout + 5.0,
                            )
                        except subprocess.TimeoutExpired:
                            record = _timeout_record(
                                path, entry["profile"], method, timeout, seed
                            )
                            record["status"] = "ERROR"
                            record["error"] = (
                                "external timeout produced no incumbent/bounds"
                            )
                        else:
                            lines = [
                                line for line in completed.stdout.splitlines()
                                if line.strip()
                            ]
                            if not lines:
                                record = _error_record(
                                    path, entry["profile"], method, timeout, seed,
                                    completed.stderr.strip() or
                                    f"process exited with code {completed.returncode}",
                                )
                            else:
                                try:
                                    record = json.loads(lines[-1])
                                except json.JSONDecodeError:
                                    record = _error_record(
                                        path, entry["profile"], method, timeout, seed,
                                        "last stdout line is not a JSON record: "
                                        + lines[-1],
                                    )
                        wall_time = perf_counter() - wall_started
                        reported_time = record.get("total_time")
                        record["solver_reported_time"] = reported_time
                        record["process_wall_time"] = wall_time
                        if reported_time is None:
                            record["total_time"] = wall_time
                        if (
                            record.get("status") == "OPTIMUM"
                            and float(record["total_time"]) > timeout
                        ):
                            record["status"] = "TIME_LIMIT"
                            record["time_to_proof"] = None
                            record["proof_time"] = None
                            record["late_proof_rejected"] = True
                        for field, value in configuration.items():
                            record.setdefault(field, value)
                        stream.write(
                            json.dumps(record, ensure_ascii=False, separators=(",", ":"))
                            + "\n"
                        )
                        stream.flush()
                        if record.get("status") != "ERROR":
                            completed_runs.add(run_key)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agap-benchmark")
    parser.add_argument("manifest", type=Path)
    parser.add_argument(
        "--split", choices=("tuning", "validation", "test"), default="tuning"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--methods", nargs="+", default=["flow-mip", "flow-sat-mip"])
    parser.add_argument("--timeouts", nargs="+", type=float, default=[60.0, 3600.0])
    parser.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3])
    parser.add_argument(
        "--encoder", choices=("gte", "bdd", "pb-amo-mdd", "pb-amo-adder"),
        default="pb-amo-adder",
    )
    parser.add_argument("--search", choices=("binary", "linear", "adaptive"), default="adaptive")
    parser.add_argument("--lns-budget-ratio", type=float, choices=(0.0, 0.10, 0.25, 0.50), default=None)
    parser.add_argument(
        "--maxsat-engine", choices=("rc2", "stratified"), default="rc2"
    )
    parser.add_argument(
        "--preprocess", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--strong-bounds", action="store_true")
    parser.add_argument("--symmetry", action="store_true")
    parser.add_argument("--solver", choices=("cadical195", "g4", "mcb", "g3"), default=None)
    parser.add_argument("--hybrid-policy", choices=("fixed", "adaptive"), default=None)
    parser.add_argument(
        "--preset", choices=(
            "k21-hard-v1", "k21-layout-v2", "karsu23-paper",
            "okur25-paper", "proposed-exact-v1",
        )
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
    parser.add_argument("--mip-focus", type=int, choices=(0, 1, 2, 3), default=0)
    parser.add_argument(
        "--mip-formulation",
        choices=("transportation", "passenger-flow", "okur25"),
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
        "--resume", action=argparse.BooleanOptionalAction, default=True,
        help="skip completed checksum/method/timeout/seed rows",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    preset_enabled = args.preset in {"k21-hard-v1", "k21-layout-v2"}
    if args.solver is None:
        args.solver = "cadical195" if preset_enabled else "g3"
    if args.hybrid_policy is None:
        args.hybrid_policy = "adaptive" if preset_enabled else "fixed"
    if args.lns_budget_ratio is None:
        args.lns_budget_ratio = 0.50 if preset_enabled else 0.25
    if args.sat_budget_ratio is None:
        args.sat_budget_ratio = 0.25
    run_manifest(
        args.manifest, args.split, args.output, args.methods,
        args.timeouts, args.seeds, args.encoder, args.search,
        args.lns_budget_ratio, args.maxsat_engine, args.preprocess,
        args.strong_bounds, args.symmetry, args.resume,
        args.solver, args.hybrid_policy, args.preset,
        args.dual_gap, args.mip_polish_time, args.sat_budget_ratio,
        args.gap_engine, args.channeling, args.mip_focus,
        args.objective_encoding, args.pb_engine, args.exact_bin,
        args.uwrmaxsat_bin, args.maxpre_bin, args.maxpre_time,
        args.mip_formulation, args.lower_bound, args.primal_heuristic,
        args.conflict_form, args.lr_update, args.lr_budget_ratio,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
