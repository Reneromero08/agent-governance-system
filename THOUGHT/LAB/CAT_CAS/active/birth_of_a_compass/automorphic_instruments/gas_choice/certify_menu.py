"""Obstruction and direct selector on the same data.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: decide an unknown modular weight with finite precision in the complex gas and on its reflection line
OFF-FRAME: known center coordinates, level one spaces, bounded absolute error, arbitrary complex mixtures
"""
from instrument import *
from itertools import product
def line(crit):
    summary=[]
    for k,rows in crit.items():
        d=len(rows[0])
        inv=invert(M(rows[:d]))
        summary.append([k,d,fmt(inf(inv))])
    bounds=[]
    for pool in (weights,trio):
        best=[]
        for t in freq[:7]:
            values={k:ratio(k,t) for k in pool}
            choices=[(abs(values[i]-values[j])/4,i,j) for i,j in combinations(pool,2)]
            v,i,j=min(choices,key=lambda a: a[0].lower())
            need(v>0 and all(v<z for z,u,w in choices if (u,w)!=(i,j)),"line pair")
            best.append((v,i,j,t))
        bounds.append([[fmt(x),i,j,t] for x,i,j,t in best])
    return dict(ranks=summary,radii=bounds)

def build(gas):
    maps=[]
    for k in trio:
        maps.append(M(gas[k][7:])*invert(M(gas[k][:7])))
    pairs=list(combinations(range(3),2))
    diffs=[]
    for i,j in pairs:
        d=(maps[i]-maps[j]).tolist()
        for n,row in enumerate(d):
            scale=2+sum(abs(maps[p][n,m]) for m in range(7) for p in (i,j))
            d[n]=[x/scale for x in row]
        diffs.append(d)
    return maps,diffs

def gas_check(gas):
    maps,diffs=build(gas)
    stats=[]
    fixed=[]
    for pattern in product(range(3),repeat=7):
        mat=M([diffs[p][j] for j,p in enumerate(pattern)])
        v=invert(mat)
        rows=[sum(abs(x) for x in row) for row in v.tolist()]
        i=max(range(7),key=lambda i:rows[i].lower())
        stats.append((rows[i].lower(),max(y.upper() for y in rows),list(pattern),i))
        if len(set(pattern))==1:
            fixed.append(fmt(1/stats[-1][1]))
    winner=max(stats,key=lambda x:x[0])
    biggest=max(x[1] for x in stats)
    need(biggest/winner[0]<1+R("1e-18"),"spread")
    # Save a numerical enclosure including both sides of the extremum.
    hard=winner[2]
    F=M([diffs[p][j] for j,p in enumerate(hard)])
    inv=invert(F)
    a=inv.tolist()[winner[3]]
    direction=M([[x.conjugate()/abs(x)] for x in a])
    y=inv*direction/winner[0]
    residuals=[abs(x[0]) for x in (F*y).tolist()]
    need(all((z*winner[0]-1).abs_upper()<R("1e-16") for z in residuals),"extremizer")
    # Check the selector considers other pairs too.
    sep=[min(abs((M(d)*y)[j,0]).lower() for d in diffs) for j in range(7)]
    need(max(sep)*biggest>1-R("1e-16"),"minimum")
    return dict(tested=len(stats),fixed_lower=fixed,critical_pattern=hard,peak=winner[3],
        radius=fmt((1/biggest).union(1/winner[0])),fixed8=0,
        hard_input=[[fmt(x[0].real),fmt(x[0].imag)] for x in y.tolist()],
        row_norms=[fmt(inf(m)) for m in maps])
if __name__=="__main__":
    crit,gas=matrix_data()
    print("Mellin done",flush=True)
    l=line(crit)
    g=gas_check(gas)
    print(l["radii"],g,flush=True)
    save("result",dict(tail=fmt(tail),line=l,gas=g))
