"""Test the general wording of Theorem 2(3), with exact fractions.

One opposed arm. All flights overlap, r_i=0, gates have heights 0,1,2,3.
The only demand is one unit from flight A to B. No non-transfer demand.
"""
from fractions import Fraction as F
from itertools import combinations,permutations
ids='ABCD'
gates=range(4)
x={i:([0,F(1,2),F(1,2),0] if i in 'AB' else [F(1,2),0,0,F(1,2)]) for i in ids}
assert all(sum(x[i])==1 for i in ids)
assert all(sum(x[i][g] for i in ids)==1 for g in gates)
w={(g,g):x['A'][g] for g in gates}
assert all(sum(w.get((g,h),0) for h in gates)==x['A'][g] for g in gates)
assert all(sum(w.get((h,g),0) for h in gates)==x['B'][g] for g in gates)
ok=sum(abs(g-h)*v for (g,h),v in w.items())
# Each pair of subsets describes two equally likely sets to the right of a
# given cut. All three cuts have the same x and feasible local products z.
patterns=[('ABC','ABD'),('AB','CD'),('C','D')]
md=F(0)
for t,p in enumerate(patterns):
    R={i:sum(x[i][t+1:]) for i in ids}
    assert sum(R.values())==3-t and len(ids)-sum(R.values())==t+1
    assert all(len(s)==3-t for s in p)
    assert all(R[i]==F(sum(i in s for s in p),2) for i in ids)
    z={(i,j):F(sum(i in s and j in s for s in p),2) for i in ids for j in ids if i!=j}
    for i,j in combinations(ids,2):
        assert max(0,R[i]+R[j]-1)<=z[i,j]<=min(R[i],R[j]) and z[i,j]==z[j,i]
    for i in ids:
        assert sum(z[i,j] for j in ids if j!=i)<=(2-t)*R[i]
        assert sum(z[i,j]-R[j] for j in ids if j!=i)<=(t+1-4)*(1-R[i])
    md+=R['A']+R['B']-2*z['A','B']
    print('cut',t,'R',list(map(str,R.values())),'z_AB',z['A','B'],'all checks passed')
integer=min(abs(a-b) for a,b,c,d in permutations(gates))
assert ok==md==0 and integer==1
print('OK-MIP LP',ok,'MD with all two-sided clique-cut inequalities',md,'integer optimum',integer)
# The manuscript's existential example: three identical flight marginals
# on gates 0,1,2 and positive transfer on every pair. For cut 1 and Z=1/3,
# the left inequality is violated by 2/3. With all left cuts, z must be 0.
Q=3
u=F(1,3)
rhs=(2-Q)*(1-u)
assert (Q-1)*(u-u)-rhs==F(2,3)
assert rhs+(Q-1)*u==0
print('Manuscript three-flight example, left inequality violation',-rhs)

# Strengthened off-diagonal example (R3-M1 / A12): three overlapping flights on
# five equally spaced gates 0..4, r_i=0, zero diagonal mass (w_{ij,kk}=0 for
# every k). All marginals, clique capacities, and right-side clique-cut
# inequalities hold at every cut t in 0..3, yet the left-side inequality at
# t=1 is violated by +2/3.
gates5=range(5)
w5={(0,1):F(1,3),(1,0):F(1,3),(2,3):F(1,6),(3,2):F(1,6)}
assert all(k!=l for k,l in w5)
x5=[sum(v for (k,l),v in w5.items() if k==g) for g in gates5]
assert x5==[F(1,3),F(1,3),F(1,6),F(1,6),F(0)]
assert sum(x5)==1 and all(3*val<=1 for val in x5)
assert all(sum(v for (k,l),v in w5.items() if l==g)==x5[g] for g in gates5)
for t in range(4):
    R5=sum(x5[t+1:])
    z5=sum(v for (k,l),v in w5.items() if k>t and l>t)
    assert max(F(0),2*R5-1)<=z5<=R5
    # Right-side Clique-Cut RLT: (Q-1)*z5 <= (m_T - 2 - t)*R5
    assert (Q-1)*z5<=(5-2-t)*R5
    left_lhs=(Q-1)*(z5-R5)
    left_rhs=(t+1-Q)*(1-R5)
    left_viol=left_lhs-left_rhs
    if t==1:
        assert left_viol==F(2,3)
    else:
        assert left_viol<=0
print('Off-diagonal 5-gate 3-flight example: all right cuts satisfied, left cut t=1 violation 2/3')
