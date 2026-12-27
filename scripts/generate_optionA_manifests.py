#!/usr/bin/env python3
"""Generate controlled datasets for Option A (Certified Robustness & Multi-Objective Pareto Analysis):

1. ``k21-buffer-32``: 8 deterministic first-seed K21 schedules covering
   (layout in {parallel, opposed} x n in {50, 100} x load_set in {1, 2}:
   seeds 1009, 1013, 1017, 1021, 2005, 2007, 2009, 2011) under four positive
   turnaround safety buffers b in {5, 10, 15, 20} minutes (effective occupancy
   [a_i, d_i + b)), paired with the existing b = 0 baseline runs.

2. ``icn-buffer-28``: All 7 daily Incheon schedules at pi = 0.5
   (monday50..sunday50) under four positive turnaround safety buffers
   b in {10, 20, 30, 45} minutes (effective occupancy [a_i, d_i + b)),
   paired with the existing b = 0 runs.

3. ``icn-pareto-28``: All 7 daily Incheon schedules at pi = 0.5
   under four strictly positive integer weight pairs (w_loc, w_tr) in
   {(9, 1), (3, 1), (1, 3), (1, 9)} (transfer weight share alpha in
   {0.10, 0.25, 0.75, 0.90}), paired with the existing unweighted (1, 1)
   (alpha = 0.50) runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from agap_sat.bounds import compute_karsu_terminal_remote_optima
from agap_sat.generator import generate_k21_layout_replica, generate_k21_replica
from agap_sat.instance import load_instance


ICN_DAYS_50 = (
    "monday50",
    "tuesday50",
    "wednesday50",
    "thursday50",
    "friday50",
    "saturday50",
    "sunday50",
)

K21_BUFFER_SPECS = (
    ("parallel", 50, 18, 1, 1009),
    ("parallel", 50, 18, 2, 1013),
    ("parallel", 100, 18, 1, 1017),
    ("parallel", 100, 18, 2, 1021),
    ("opposed", 50, 18, 1, 2005),
    ("opposed", 50, 18, 2, 2007),
    ("opposed", 100, 18, 1, 2009),
    ("opposed", 100, 18, 2, 2011),
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _max_clique_size(flights: list[dict]) -> int:
    times = sorted({int(f["arrival"]) for f in flights})
    return max(
        sum(1 for f in flights if int(f["arrival"]) <= t < int(f["departure"]))
        for t in times
    )


def build_k21_buffer_32(out_dir: Path, buffers: tuple[int, ...] = (5, 10, 15, 20)) -> Path:
    inst_dir = out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for layout, nf, gates, lset, sd in K21_BUFFER_SPECS:
        base = (
            generate_k21_replica(nf, gates, lset, sd)
            if layout == "parallel"
            else generate_k21_layout_replica(nf, gates, lset, sd)
        )
        base_sha = hashlib.sha256(
            (json.dumps(base, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        ).hexdigest()
        for b in buffers:
            d = json.loads(json.dumps(base))
            for fl in d["flights"]:
                fl["departure"] = int(fl["departure"]) + b
            d["name"] = f"{base['name']}-buf{b}"
            d["benchmark_label"] = "K21-Buffer-32"
            gen = dict(d.get("generator") or {})
            gen["turnaround_buffer_minutes"] = b
            d["generator"] = gen
            fname = f"{layout}_m{gates}_n{nf}_set{lset}_seed{sd}_buf{b:02d}.json"
            p = inst_dir / fname
            p.write_text(
                json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            loaded = load_instance(p)
            r_opt = compute_karsu_terminal_remote_optima(loaded)
            entries.append({
                "path": str(p.resolve()),
                "checksum": _sha256_file(p),
                "base_checksum": base_sha,
                "profile": "K21",
                "layout": layout,
                "flights": nf,
                "fixed_gates": gates,
                "load_set": lset,
                "generator_seed": sd,
                "buffer_minutes": b,
                "R_star": sum(r_opt.values()),
                "R_star_by_terminal": r_opt,
                "benchmark_label": "K21-Buffer-32",
            })

    manifest = {
        "benchmark": "K21-Buffer-32",
        "description": "8 deterministic first-seed K21 schedules x 4 positive safety buffers b in {5, 10, 15, 20} min.",
        "tuning": [],
        "validation": [],
        "test": entries,
    }
    mpath = out_dir / "split.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} K21 buffer-robustness instances -> {mpath}")
    return mpath


def build_icn_buffer_28(
    icn_inst_dir: Path,
    out_dir: Path,
    buffers: tuple[int, ...] = (10, 20, 30, 45),
) -> Path:
    inst_dir = out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for day in ICN_DAYS_50:
        src = icn_inst_dir / f"{day}.json"
        base_sha = _sha256_file(src)
        base = json.loads(src.read_text(encoding="utf-8"))
        for b in buffers:
            d = json.loads(json.dumps(base))
            for fl in d["flights"]:
                fl["departure"] = int(fl["departure"]) + b
            peak = _max_clique_size(d["flights"])
            assert peak <= 74, f"{day} buf={b} peak={peak} > 74!"
            d["name"] = f"ICN-{day}-buf{b}"
            d["benchmark_label"] = "ICN-Buffer-28"
            prov = dict(d.get("provenance") or {})
            prov["turnaround_buffer_minutes"] = b
            prov["base_sha256"] = base_sha
            d["provenance"] = prov
            fname = f"{day}_buf{b:02d}.json"
            p = inst_dir / fname
            p.write_text(
                json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            loaded = load_instance(p)
            assert len(loaded.flights) == len(base["flights"])
            entries.append({
                "path": str(p.resolve()),
                "checksum": _sha256_file(p),
                "base_checksum": base_sha,
                "profile": "EXT",
                "airport": "ICN",
                "day": day,
                "flights": len(loaded.flights),
                "fixed_gates": 74,
                "buffer_minutes": b,
                "peak_occupancy": peak,
                "benchmark_label": "ICN-Buffer-28",
            })

    manifest = {
        "benchmark": "ICN-Buffer-28",
        "description": "7 daily Incheon pi=0.5 schedules x 4 positive safety buffers b in {10, 20, 30, 45} min.",
        "tuning": [],
        "validation": [],
        "test": entries,
    }
    mpath = out_dir / "split.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} ICN buffer-robustness instances -> {mpath}")
    return mpath


def build_icn_pareto_28(
    icn_inst_dir: Path,
    out_dir: Path,
    weights: tuple[tuple[int, int], ...] = ((9, 1), (3, 1), (1, 3), (1, 9)),
) -> Path:
    inst_dir = out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for day in ICN_DAYS_50:
        src = icn_inst_dir / f"{day}.json"
        base_sha = _sha256_file(src)
        base = json.loads(src.read_text(encoding="utf-8"))
        for w_loc, w_tr in weights:
            alpha = w_tr / (w_loc + w_tr)
            d = json.loads(json.dumps(base))
            for fl in d["flights"]:
                fl["departing_passengers"] = int(fl["departing_passengers"]) * w_loc
                fl["arriving_passengers"] = int(fl["arriving_passengers"]) * w_loc
            for tr in d["transfer_passengers"]:
                tr["passengers"] = int(tr["passengers"]) * w_tr
            tag = f"wl{w_loc}_wt{w_tr}"
            d["name"] = f"ICN-{day}-{tag}"
            d["benchmark_label"] = "ICN-Pareto-28"
            prov = dict(d.get("provenance") or {})
            prov["pareto_weights"] = {"w_local": w_loc, "w_transfer": w_tr, "alpha": alpha}
            prov["base_sha256"] = base_sha
            d["provenance"] = prov
            fname = f"{day}_{tag}.json"
            p = inst_dir / fname
            p.write_text(
                json.dumps(d, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf-8",
            )
            loaded = load_instance(p)
            assert len(loaded.flights) == len(base["flights"])
            entries.append({
                "path": str(p.resolve()),
                "checksum": _sha256_file(p),
                "base_checksum": base_sha,
                "profile": "EXT",
                "airport": "ICN",
                "day": day,
                "flights": len(loaded.flights),
                "fixed_gates": 74,
                "w_local": w_loc,
                "w_transfer": w_tr,
                "alpha": alpha,
                "benchmark_label": "ICN-Pareto-28",
            })

    manifest = {
        "benchmark": "ICN-Pareto-28",
        "description": "7 daily Incheon pi=0.5 schedules x 4 integer weight pairs (w_loc, w_tr) in {(9,1),(3,1),(1,3),(1,9)}.",
        "tuning": [],
        "validation": [],
        "test": entries,
    }
    mpath = out_dir / "split.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {len(entries)} ICN multi-objective Pareto instances -> {mpath}")
    return mpath


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--icn-dir", type=Path, required=True)
    ap.add_argument("--base-dir", type=Path, required=True)
    args = ap.parse_args()
    build_k21_buffer_32(args.base_dir / "k21-buffer-32")
    build_icn_buffer_28(args.icn_dir, args.base_dir / "icn-buffer-28")
    build_icn_pareto_28(args.icn_dir, args.base_dir / "icn-pareto-28")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
