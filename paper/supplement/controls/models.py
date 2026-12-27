"""Single-stage formulations for the 74-schedule control. Based on the original LP ladder at 4ac6809."""
from __future__ import annotations
from typing import Any
import gurobipy as gp
from gurobipy import GRB
from agap_sat.metric_rlt import _maximal_terminal_cliques,analyze_distance_structure

def base(model,inst,limits,mip):
    remote=inst.remote_gates[0]
    by_term={}
    for f in inst.flights:
        by_term.setdefault(str(f.terminal),[]).append(f)
    gates={t:sorted((g.id for g in inst.gates if str(g.terminal)==t and g.id!=remote),
                    key=lambda g:(inst.terminal_to_gate[g],g)) for t in by_term}
    assert all(set(f.eligible_gates)==set(gates[str(f.terminal)])|{remote} for f in inst.flights)
    x = {
        (f.id, g): model.addVar(
            vtype=GRB.BINARY if mip else GRB.CONTINUOUS, lb=0.0,
            ub=(0.0 if (g == remote and limits[str(f.terminal)] == 0) else 1.0),
        )
        for f in inst.flights
        for g in f.eligible_gates
    }
    for f in inst.flights:
        model.addConstr(gp.quicksum(x[f.id, g] for g in f.eligible_gates) == 1.0)
    term_cliques = {
        term: (len(gates[term]), _maximal_terminal_cliques(by_term[term], inst.buffer))
        for term in sorted(by_term)
    }
    for term, (m_T, clqs) in term_cliques.items():
        for g in gates[term]:
            for clq in clqs:
                model.addConstr(gp.quicksum(x[fid, g] for fid in clq) <= 1.0)
        model.addConstr(gp.quicksum(x[f.id, remote] for f in by_term[term]) == limits[term])
        for clq in clqs:
            if len(clq) > m_T:
                model.addConstr(gp.quicksum(x[fid, remote] for fid in clq) >= len(clq) - m_T)
    model.update()
    return x,(model.NumVars,model.NumConstrs,model.NumNZs,model.Fingerprint)

def passenger_flow(m_fc,inst,xfc):
    by_id={f.id:f for f in inst.flights}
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
    return obj_fc, 0

def corridor(m1,inst,x1,limits):
    st=analyze_distance_structure(inst)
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

    tlimits=limits
    total_remote=sum(limits.values())
    out_fc={}
    for tr in inst.transfers:
        assert tr.passengers>0 and tr.origin!=tr.destination
        out_fc.setdefault(tr.origin,[]).append((tr.destination,tr.passengers))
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
    active_r_set={idx_of[f.id] for f in inst.flights if tlimits[str(f.terminal)]>0}
    y1={}
    for (i,j),weight in sorted(p_map.items()):
        if not (weight>0 and i in active_r_set and j in active_r_set):
            continue
        ri,rj=x1[fids[i],remote],x1[fids[j],remote]
        y=m1.addVar(lb=0,ub=1)
        y1[i,j]=y
        m1.addConstr(y<=ri)
        m1.addConstr(y<=rj)
        m1.addConstr(y>=ri+rj-1)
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
    return obj1,len(y1)
