"""Retrospective audit. Singular readings, a branch cut and exact grid aliasing.

FRAME: calibration
CARRIER: software_orbit
REPRO: taskset -c 8-11 nice -n 14 python -B -O -W error check.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer and challenge unmeasured dilation directions across gas and space
OFF-FRAME: one exceptional prime, bounded signed real copies and a quadratic base, gas and spatial oracles
"""
from spin import vote,count
from observe import need,read,save
import sys


def controls():
    row=read("spins")[0][0]
    need(vote(row,1) is not None,"live")
    one=[10**24,0]
    i=[0,10**24]
    zero=[0,0]
    for slot in (0,1):
        damaged=[line.copy() for line in row]
        damaged[17][slot]=zero
        need(vote(damaged,1) is None,"zero")
    need(vote([[one,one],[i,one]],1) is None,"antipodal doubled phase")
    # Two successive quarter turns give an unresolved half-integer total.
    need(vote([[one,one],[[10**24,10**24],one],[i,one]],1) is None,"half turn")
    test=read("spins")[0]
    for r in (1,2):
        test[0][6][r]=zero
    need(count(test)[0]["count"] is None,"no majority")
    # On the five roots of unity z^5=z^10=1. Compare reduced polynomials exactly.
    def reduce_degree(d,n):
        a=[0]*n
        a[0]=1
        a[d%n]+=1
        return a
    need(reduce_degree(5,5)==reduce_degree(10,5) and reduce_degree(5,6)!=reduce_degree(10,6),"alias")
    return dict(zero_inputs_rejected=2,antipodal_rejected=True,half_turn_rejected=True,
                missing_majority_rejected=True,coarse_alias=[5,10])


if __name__=="__main__":
    result=controls()
    save("guards",result,"--check" in sys.argv)
    print(result)
