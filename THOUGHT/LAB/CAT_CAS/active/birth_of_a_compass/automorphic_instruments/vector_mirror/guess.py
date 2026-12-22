"""Forecast complex reciprocals and translated waves from the learned table.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reconstruct an unknown vector reflection and test the recovered arithmetic
OFF-FRAME: integer scale window, homogeneous inversion, real orthogonal involution, optional quadratic translation prior
"""
from core import *
guard(["pilots","right","acts","mirrors"],"guess")
def recover(m,t,data,pilot):
    M=Mat([[R(a) for a in row] for row in m["matrix"]])
    opposite=[]
    for x,v in zip(queries(),data["first"]):
        z=read(v,50)
        opposite.append([pack(w*x**m["k"]) for w in spin(M,z)])
    p=t["period"]
    g=read(pilot[0],28)
    phases=[C(0,-2*R.pi()*a/p).exp() for a in range(p)]
    obs=[]
    for i,y in zip(t["queries"],read(data["side"],48)):
        a,=[a for a,z in enumerate(phases) if (z*g[i]).overlaps(y)]
        obs.append(a)
    s=len(g)
    def fill(values):
        rows=[row+[0] for row in t["rows"]]
        rows+=[[int(i==j) for j in range(s)]+[v] for i,v in zip(t["queries"],values)]
        for j in range(s):
            r=next(i for i in range(j,len(rows)) if rows[i][j]%p)
            rows[j],rows[r]=rows[r],rows[j]
            rows[j]=[(a*pow(rows[j][j],-1,p))%p for a in rows[j]]
            for l in range(len(rows)):
                if l!=j:
                    rows[l]=[(x-rows[l][j]*y)%p for x,y in zip(rows[l],rows[j])]
        need(not any(any(row) for row in rows[s:]),"not quadratic")
        return [row[-1] for row in rows[:s]]
    d=fill(obs)
    alt=fill(obs[:2]+[(obs[-1]+1)%p])
    def moved(twists):
        return [pack(phases[r]*z) for z,r in zip(g,twists)]
    print(p,"observed",obs,"wrong cross term changes",sum(x!=y for x,y in zip(d,alt))-1,"unseen")
    return dict(other=opposite,labels=d,translated=moved(d),rival=alt,contrast=moved(alt))
save("guess",[recover(*z) for z in zip(load("mirrors"),load("acts"),load("right"),load("pilots"))])
