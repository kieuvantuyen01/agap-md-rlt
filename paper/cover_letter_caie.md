Dear Editor-in-Chief,

We submit our manuscript *Tighter bounds for airport gate assignment using corridor and zone flows* for consideration in *Computers & Industrial Engineering*.

When an airport must commit to a gate plan within a short planning window, a feasible assignment tells the planner how far passengers will walk. A lower bound helps the planner judge how much further optimization could save. We study how the structure of gate distances can improve both estimates.

We show how to route passengers over a corridor or between zones while preserving the cost of each assignment. On corridors, the minimum number of remote assignments and the capacity on either side of a walking segment yield inequalities that strengthen the relaxation. For Incheon, grouping gates and zones preserves the original linear programming bound while reducing the number of flow variables per origin from 5,476 to 36.

In a six-method comparison on 74 synthetic schedules with three seeds and a 60-second limit, our method certified optimality at all seeds on 22 schedules. The three-index flow formulation did so on four and the four-index model on nine. In paired tests with identical terminal quotas, the corridor LP raised the bound on 65 schedules and matched it on nine. In single-stage tests from identical starting plans and analytical bounds, changing the formulation reduced the mean gap from 14.87% to 6.47%. A full factorial study of 16 configurations separates the contributions of the quota equations, triangle inequalities, clique separation and probing. A controlled 888-run ablation of the `0000` initialization protocol shows that combining an LP-derived candidate with local search reduces final cost by 2.09% relative to the matched no-candidate ablation, mainly on 150-flight schedules. A paired 600-second sensitivity experiment on 24 larger K21 schedules reduced the MD-RLT mean gap from 2.123% to 1.057% and produced no optimality proofs, providing a direct check of budget sensitivity.

On 20 Incheon scenarios, three formulations shared the same starting assignments and bounds. Mean gaps fell from 44.81% for gate-level flows to 4.30% for zone flows. Walking cost fell by 0.60% from the common starting plan. In a separate comparison against a restricted-formulation heuristic, connecting passengers benefited at the expense of passengers entering and leaving the airport. This distinction between solution quality, certainty and passenger outcomes is relevant to readers who design optimization methods for time-sensitive operating decisions.

The supplement documents the timing audit, the complete replacement of affected experimental blocks, the paired 600-second records and the scripts for rebuilding the results. The manuscript is original, is not under consideration elsewhere and has been approved by all authors. The authors declare no competing interests.

Thank you for considering our manuscript.

Sincerely,

Khanh Van To, corresponding author
On behalf of Tuyen Van Kieu, Long Duc Nguyen and Khanh Van To
VNU University of Engineering and Technology, Hanoi, Vietnam
khanhtv@vnu.edu.vn
