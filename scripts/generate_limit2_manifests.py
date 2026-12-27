#!/usr/bin/env python3
"""Generate controlled datasets for Limit 2 robustness experiments:

1. ``k21-reversed-48``: Exact copies of all 48 primary K21 instances
   (32 parallel-arm seeds 1001--1032 + 16 opposed-arm seeds 2001--2016)
   with every chronologically reversed transfer arc (arrival[u] > departure[v])
   reoriented to (v -> u). Every feasible integer assignment has identical
   objective W(x) and identical minimum apron quotas R*_T.

2. ``k21-mct-24``: 24 fresh independent K21 schedules (unique seeds 5001--5024,
   n in {30, 50, 100}, Sets 1--2, parallel-arm and opposed-arm, 2 per cell)
   whose transfer arcs strictly satisfy a realistic connection window
   MCT <= departure[v] - arrival[u] <= MAX_CONN (default 30--180 minutes).
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from agap_sat.generator import generate_k21_layout_replica, generate_k21_replica
from agap_sat.instance import load_instance


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _reorient_reverse_transfers(data: dict) -> tuple[dict, int, int, int]:
    """Reorient every transfer (u -> v) with arrival[u] > departure[v] to (v -> u)."""
    flights_by_id = {f["id"]: f for f in data["flights"]}
    orig_undirected: Counter[tuple[str, str]] = Counter()
    new_directed: dict[tuple[str, str], int] = {}
    rev_arcs = 0
    rev_pax = 0
    tot_pax = 0

    for tr in data["transfer_passengers"]:
        u, v, p = str(tr["from"]), str(tr["to"]), int(tr["passengers"])
        tot_pax += p
        key_u = (u, v) if u < v else (v, u)
        orig_undirected[key_u] += p
        if flights_by_id[u]["arrival"] > flights_by_id[v]["departure"]:
            u, v = v, u
            rev_arcs += 1
            rev_pax += p
            assert flights_by_id[u]["arrival"] <= flights_by_id[v]["departure"]
        new_directed[(u, v)] = new_directed.get((u, v), 0) + p

    # Verify exact undirected conservation & single-arc karsu2021 compatibility
    new_undirected: Counter[tuple[str, str]] = Counter()
    for (u, v), p in new_directed.items():
        key_u = (u, v) if u < v else (v, u)
        new_undirected[key_u] += p
        assert (v, u) not in new_directed, f"bidirectional pair {(u, v)} after reversal"
        assert flights_by_id[u]["arrival"] <= flights_by_id[v]["departure"]
    assert new_undirected == orig_undirected, "undirected transfer weights changed!"

    out = json.loads(json.dumps(data))
    out["name"] = f"{data['name']}-dirrev"
    out["benchmark_label"] = "K21-reversed-48"
    out["transfer_passengers"] = [
        {"from": u, "to": v, "passengers": p}
        for (u, v), p in new_directed.items()
    ]
    gen = dict(out.get("generator") or {})
    gen["direction_reversal"] = {
        "rule": "flip (u->v) to (v->u) iff arrival[u] > departure[v]",
        "reversed_arcs": rev_arcs,
        "reversed_passengers": rev_pax,
        "total_passengers": tot_pax,
    }
    out["generator"] = gen
    return out, rev_arcs, rev_pax, tot_pax


def _build_mct_instance(
    layout: str,
    flights: int,
    gates: int,
    load_set: int,
    seed: int,
    *,
    mct: int = 30,
    max_conn: int = 180,
) -> tuple[dict, int, int]:
    """Generate a fresh K21 schedule with strictly feasible MCT transfer windows."""
    if layout == "parallel":
        data = generate_k21_replica(flights, gates, load_set, seed)
    elif layout == "opposed":
        data = generate_k21_layout_replica(flights, gates, load_set, seed)
    else:
        raise ValueError(f"unknown layout {layout}")

    fls = data["flights"]
    n = len(fls)
    rng = random.Random(seed * 10007 + mct * 1000 + max_conn)

    # Collect one valid chronological direction for every feasible unordered pair
    feasible_arcs: list[tuple[int, int]] = []
    for i in range(n):
        ai, di = int(fls[i]["arrival"]), int(fls[i]["departure"])
        for j in range(i + 1, n):
            aj, dj = int(fls[j]["arrival"]), int(fls[j]["departure"])
            ij_ok = (mct <= dj - ai <= max_conn)
            ji_ok = (mct <= di - aj <= max_conn)
            if ij_ok and ji_ok:
                if ai < aj or (ai == aj and di < dj):
                    feasible_arcs.append((i, j))
                elif aj < ai or (ai == aj and dj < di):
                    feasible_arcs.append((j, i))
                else:
                    feasible_arcs.append((i, j) if rng.random() < 0.5 else (j, i))
            elif ij_ok:
                feasible_arcs.append((i, j))
            elif ji_ok:
                feasible_arcs.append((j, i))

    rng.shuffle(feasible_arcs)
    remaining = [200] * n
    # Calibrate per-pair cap to match K21 expected total transfer volume (~50 * (n - 1))
    pair_cap = max(1, round(100 * (n - 1) / max(1, len(feasible_arcs))))
    transfers = []
    tot_pax = 0
    for i, j in feasible_arcs:
        upper = min(pair_cap, remaining[i], remaining[j])
        if upper <= 0:
            continue
        pax = rng.randint(0, upper)
        if pax > 0:
            ai, dj = int(fls[i]["arrival"]), int(fls[j]["departure"])
            assert mct <= dj - ai <= max_conn
            transfers.append({
                "from": fls[i]["id"],
                "to": fls[j]["id"],
                "passengers": pax,
            })
            remaining[i] -= pax
            remaining[j] -= pax
            tot_pax += pax

    prefix = "K21-mct-parallel" if layout == "parallel" else "K21-mct-opposed"
    data["name"] = f"{prefix}-m{gates}-n{flights}-set{load_set}-s{seed}"
    data["benchmark_label"] = "K21-MCT-24"
    data["transfer_passengers"] = transfers
    gen = dict(data.get("generator") or {})
    gen["mct_filter"] = {
        "mct_minutes": mct,
        "max_connection_minutes": max_conn,
        "feasible_pair_count": len(feasible_arcs),
        "pair_cap": pair_cap,
        "active_arcs": len(transfers),
        "total_passengers": tot_pax,
    }
    data["generator"] = gen
    return data, len(transfers), tot_pax


def build_reversed_48(out_dir: Path) -> Path:
    inst_dir = out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, int, int, int, int]] = []
    seed = 1001
    for nf in (30, 50, 100, 150):
        for lset in (1, 2):
            for _ in range(4):
                specs.append(("parallel", nf, 18, lset, seed))
                seed += 1
    seed = 2001
    for nf in (30, 50, 100, 150):
        for lset in (1, 2):
            for _ in range(2):
                specs.append(("opposed", nf, 18, lset, seed))
                seed += 1

    entries = []
    sum_rev_arcs = 0
    sum_rev_pax = 0
    sum_tot_pax = 0
    for layout, nf, gates, lset, sd in specs:
        base = (
            generate_k21_replica(nf, gates, lset, sd)
            if layout == "parallel"
            else generate_k21_layout_replica(nf, gates, lset, sd)
        )
        base_bytes = (
            json.dumps(base, ensure_ascii=False, separators=(",", ":")) + "\n"
        ).encode("utf-8")
        orig_sha = hashlib.sha256(base_bytes).hexdigest()

        rev_data, rev_arcs, rev_pax, tot_pax = _reorient_reverse_transfers(base)
        sum_rev_arcs += rev_arcs
        sum_rev_pax += rev_pax
        sum_tot_pax += tot_pax

        fname = f"{layout}_m{gates}_n{nf}_set{lset}_seed{sd}_dirrev.json"
        p = inst_dir / fname
        p.write_text(
            json.dumps(rev_data, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        # Round-trip schema & remote-optimum verification
        loaded = load_instance(p)
        assert loaded.profile == "karsu2021"
        entries.append({
            "path": str(p.resolve()),
            "checksum": _sha256_file(p),
            "original_checksum": orig_sha,
            "profile": "K21",
            "layout": layout,
            "flights": nf,
            "fixed_gates": gates,
            "load_set": lset,
            "generator_seed": sd,
            "reversed_arcs": rev_arcs,
            "reversed_passengers": rev_pax,
            "total_transfer_passengers": tot_pax,
            "benchmark_label": "K21-reversed-48",
        })

    manifest = {
        "benchmark": "K21-reversed-48",
        "description": "Exact 48 primary K21 instances with reverse-chronology arcs (arrival[u] > departure[v]) reoriented.",
        "summary": {
            "instances": len(entries),
            "total_reversed_arcs": sum_rev_arcs,
            "total_reversed_passengers": sum_rev_pax,
            "total_transfer_passengers": sum_tot_pax,
        },
        "tuning": [],
        "validation": [],
        "test": entries,
    }
    mpath = out_dir / "split.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(entries)} direction-reversed K21 instances -> {mpath} "
        f"(reversed {sum_rev_arcs} arcs, {sum_rev_pax}/{sum_tot_pax} pax)"
    )
    return mpath


def build_mct_24(out_dir: Path, *, mct: int = 30, max_conn: int = 180) -> Path:
    inst_dir = out_dir / "instances"
    inst_dir.mkdir(parents=True, exist_ok=True)
    specs: list[tuple[str, int, int, int, int]] = []
    seed = 5001
    for layout in ("parallel", "opposed"):
        for nf in (30, 50, 100):
            for lset in (1, 2):
                for _ in range(2):
                    specs.append((layout, nf, 18, lset, seed))
                    seed += 1

    entries = []
    tot_arcs = 0
    tot_pax = 0
    for layout, nf, gates, lset, sd in specs:
        data, n_arcs, n_pax = _build_mct_instance(
            layout, nf, gates, lset, sd, mct=mct, max_conn=max_conn
        )
        tot_arcs += n_arcs
        tot_pax += n_pax
        fname = f"{layout}_mct_m{gates}_n{nf}_set{lset}_seed{sd}.json"
        p = inst_dir / fname
        p.write_text(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        loaded = load_instance(p)
        assert loaded.profile == "karsu2021"
        fl_map = {f.id: f for f in loaded.flights}
        for tr in loaded.transfers:
            conn = fl_map[tr.destination].departure - fl_map[tr.origin].arrival
            assert mct <= conn <= max_conn
        entries.append({
            "path": str(p.resolve()),
            "checksum": _sha256_file(p),
            "profile": "K21",
            "layout": layout,
            "flights": nf,
            "fixed_gates": gates,
            "load_set": lset,
            "generator_seed": sd,
            "active_transfer_arcs": n_arcs,
            "total_transfer_passengers": n_pax,
            "mct_minutes": mct,
            "max_connection_minutes": max_conn,
            "benchmark_label": "K21-MCT-24",
        })

    manifest = {
        "benchmark": "K21-MCT-24",
        "description": f"24 independent K21 schedules (seeds 5001--5024) with feasible connection window [{mct}, {max_conn}] min.",
        "summary": {
            "instances": len(entries),
            "mct_minutes": mct,
            "max_connection_minutes": max_conn,
            "total_active_arcs": tot_arcs,
            "total_transfer_passengers": tot_pax,
        },
        "tuning": [],
        "validation": [],
        "test": entries,
    }
    mpath = out_dir / "split.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(
        f"Wrote {len(entries)} MCT K21 instances -> {mpath} "
        f"(total {tot_arcs} arcs, {tot_pax} transfer pax)"
    )
    return mpath


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-dir", type=Path, required=True)
    args = ap.parse_args()
    build_reversed_48(args.base_dir / "k21-reversed-48")
    build_mct_24(args.base_dir / "k21-mct-24")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
