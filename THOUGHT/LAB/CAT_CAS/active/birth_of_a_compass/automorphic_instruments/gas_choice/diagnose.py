"""Retain failed phase certificate. Check all other claims without moving the grid.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
"""
from certify_menu import *
def cross(crit):
    # Both exceptional weights span one line. Each trace is predicted by t=2.
    # Use all seven, a single left inverse for the two-column matrix suffices.
    m=M([[crit[k][i][0] for k in (12,18)] for i in range(7)])
    left=invert(M(m.tolist()[:2]))
    bound=1/(1+2*inf(m)*inf(left))
    need(bound>0,"prefix collision")
    return bound
def collision(crit):
    best=[]
    gap=cross(crit)
    for pool in (weights,trio):
        group=[]
        for t in freq[:7]:
            values={k:ratio(k,t) for k in pool}
            choices=[(abs(values[i]-values[j])/4,i,j) for i,j in combinations(pool,2)]
            choices.sort(key=lambda a:a[0].lower())
            if pool==weights and t==4:
                v,i,j=choices.pop(0)
                need((i,j)==(12,18) and v.contains(0),"missing collision")
                need((6+4j)*(7+4j)*(8+4j)==520j,"identity")
            v,i,j=choices[0]
            need(v>0 and all(v<z for z,u,w in choices[1:]),"second collision")
            group.append([fmt(v),i,j,t])
        best.append(group)
    ranks=[]
    for k,rows in crit.items():
        d=len(rows[0])
        ranks.append([k,d,fmt(inf(invert(M(rows[:d]))))])
    return dict(ranks=ranks,radii=best,exception=[12,18,4],prefix=fmt(gap))
if __name__=="__main__":
    crit,gas=matrix_data()
    try:
        line(crit)
    except ValueError as exc:
        need(str(exc)=="line pair","failure changed")
    else:
        raise ValueError("lost falsifier")
    l=collision(crit)
    print(l["prefix"],l["radii"],flush=True)
    g=gas_check(gas)
    print(g,flush=True)
    save("result",dict(tail=fmt(tail),line=l,gas=g))
