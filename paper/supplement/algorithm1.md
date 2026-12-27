# Algorithm 1 · Solver settings and implementation details

These settings describe the full MD-RLT configuration at `4ac6809` in `src/agap_sat/metric_rlt.py`. The four switches are defined in the ablation study.

## Distance checks

The solver checks corridor geometry before zone compression and the metric backbone. Contact gates within a terminal must have distinct entrance distances. If both cross-terminal formulas fit, the detector chooses parallel arms. It checks constant apron distances before affine distances. If the selected corridor fails its remaining conditions, the solver moves on to the other families. The zone-residual route requires zero apron use, unit-capacity gates, no forbidden assignment pairs and a zone count Z < min(q, floor(m/2) + 1) with q > 1 gate classes. In a standard zone run, the solver seeks a linear-cost class assignment, decodes it to physical gates and improves it by local search when available. A supplied start takes precedence. The metric-backbone route requires the `karsu2021` profile and a verified metric. If those checks fail, the solver uses FC.

## Root relaxation and first assignment

All times below are in seconds. T denotes the effective solver budget after loading, analytical bounds and the reporting reserve. The standard corridor solver reserves min(4, 0.10 T) internally, with at least 0.2 seconds allowed from solver entry. The MIP callback checks the deadline. Let t denote elapsed solver time and R the time remaining to that deadline at each decision. The matched-start comparison uses a two-second internal margin.

Let a count flights in terminals with a positive apron quota, f count unfixed apron variables and h count flights already fixed to the apron. The root relaxation M1 starts with the analytical lower bound and the apron cardinality equalities of Section 4.2. After each optimal root LP solve, update L with the larger of the current bound and ceil(z − 0.00001). Retain the previous bound if reoptimization stops before optimality. A forced branch in a probe supplies a conditional bound only.

| Operation | Settings for the full configuration |
|---|---|
| Initial M1 relaxation | Time limit max(0.5, min(0.30 T, R)). Use barrier if a ≥ 70 and the default method otherwise. |
| Padberg separation with a ≤ 110 | Up to three rounds of 400 cuts each. Check elapsed time against min(12, 0.22 T) before each round. |
| Padberg separation with a > 110 | One round of up to 300 cuts. Check elapsed time against min(10, 0.22 T). |
| Reoptimization | Use dual simplex and a separation tolerance of 0.01. For elapsed-time threshold C, allow max(0.5, C + 2 − t) for reoptimization. Stop on a nonoptimal LP, integral apron values, no cuts, or an improvement below max(1, 0.0002 × absolute LP value). |
| LP start | When the final M1 relaxation is optimal, project fractional apron values onto a feasible pattern, construct contact assignments and allow min(0.65, max(0.1, 0.03 R)) for local search. |
| Greedy start | After an optimal initial LP, also try the constructive heuristic if t < 0.40 T. Allow min(0.45, max(0.08, 0.02 R)) for its local search. If the initial LP fails to reach optimality, try the greedy heuristic directly. |
| Contact-only refinement | With an incumbent, n ≤ 120 and t < 0.35 T after the initial LP succeeds, fix the apron pattern and allow min(3, max(0.2, 0.07 R)) for the contact model. Improve a better candidate by local search for up to min(0.30, max(0.05, 0.02 R)). |

## Fixing and residual quotas

Apply the first pass when the total apron quota is positive, the current M1 relaxation is optimal, an incumbent of cost U exists and t < 0.55 T. Use the reduced-cost tests of the proposition on two-stage fixing with threshold U − 1 + 0.001. At a lower bound of zero, test the LP objective plus reduced cost. At an upper bound of one, test the LP objective minus reduced cost. Use a tolerance of 0.000001 to identify variables at bounds.

Probe the remaining variables by warm-started dual simplex in increasing order of min(r, 1 − r). The probing budget is min(5, max(0.4, 0.10 R)), with a minimum solver limit of 0.1 per branch. Stop if the first eight candidates yield no fixing. For n ≥ 120, stop once min(r, 1 − r) exceeds 0.25. Test both values for fractional candidates and the opposite value for integral candidates, using an integrality tolerance of 0.00001. Exclude a branch only after proven infeasibility or an optimal branch LP value above U − 1 + 0.001. Restore temporary bounds before applying a permanent fixing.

For each terminal, subtract the number of flights fixed to the apron from the original quota. Retain the residual equality even if no variables remain. With a feasible external incumbent, a negative residual or one larger than the number of free flights in the terminal proves optimality.

## Model selection and second pass

Use the first applicable row.

| Route | Test |
|---|---|
| Disaggregated M2 with clique cuts | n − h ≤ 105 and either opposed arms or parallel arms with f ≤ 20. |
| Restore integrality on M1 | Require h = 0 and f > floor(0.6 × max(1, a)). In addition, require at least one Padberg cut or a positive total apron quota. |
| Reduced flow | All remaining corridor cases. |

For disaggregated M2, set the separation budget B to min(9, max(0.8, 0.18 R)) and the initial root limit to max(0.2, min(B, R)). Use barrier if f ≥ 70 and the default method otherwise. Only separate cuts at optimal LP solutions. Use dual simplex for up to six rounds, selecting at most 350 of the most violated inequalities per round across both sides of the corridor. Before reoptimization, cap the remaining separation time plus one second by R. Stop if this allowance is at most 0.1, the budget expires, the bound reaches U, no violated cut remains, the LP fails to reach optimality or the LP improvement falls below max(0.5, 0.0001 × absolute LP value).

If the current M2 LP is optimal and L < U with an incumbent, test nonbasic contact and free apron variables at zero. Skip assignments used by the incumbent. Set the upper bound to zero when the LP objective plus reduced cost exceeds U + 0.001. A proven infeasible M2 relaxation or L ≥ U establishes optimality of the external incumbent.

## Integer search and reporting

Restore integrality, enforce the objective lower bound L and supply the incumbent when available. Use a MIP time limit of max(0.05, R). With f ≥ 70, the full configuration uses barrier at the root and dual simplex at the nodes. Otherwise it uses automatic method selection.

Check gate eligibility, conflicts and terminal quotas and evaluate the original walking cost before accepting an improvement. If the reduced MIP is proven infeasible and an external incumbent exists, return its cost as both bounds. Otherwise incorporate the finite dual bound, if available, using the same rounding rule as for the LP. Cap the reported global lower bound at the best feasible cost. The proposition on two-stage fixing proves validity of this cap even if the reduced domain excludes the incumbent.
