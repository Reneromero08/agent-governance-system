"""Close the worst-case gap with pair consistency and integer scalar replies.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh adversary241.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 forecast a second gas query from independent prime contrasts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: adaptive matching on shuffled Picard split-prime measurements
OFF-FRAME: tests the supplied measurement family on numerical wave candidates
"""

from itertools import product
from bound235 import load,pins
from forecast241 import T,H,Y,AX,AY,C,E,L,I,DISTS,P,cone,pool,parity
from read235 import reverse,box
from common236 import feasible,overlap
from peel227 import need,save,encoded,mode

SRC = ("adversary241.py","forecast241.json","forecast241.py","bound235.json","bound236.json",
       "companion241.json","low_cosine239.json","high_cosine239.json","companion240.json",
       "common236.py","read235.py","read236.py","binding239.py","forecast240.py")


def apart(l,r):
    return max(0,l[0]-r[1],r[0]-l[1])


def impossible(rows,m):
    # A forced x_i to y_j edge must have an Alice row k in at least one sign.
    # Allow even the sign and k to vary independently between edges.
    for i,j in product(I,I):
        if P[m][i]==j:
            continue
        costs = []
        for k,neg in product(I,(False,True)):
            x,y = (list(map(reverse,rows[k])) if neg else rows[k])
            a = apart(rows[i][0],x)-2*(H+AX)
            b = apart(rows[j][1],y)-2*(Y+AY)
            costs.append(max(a,b))
        if min(costs)>0:
            return dict(edge=[i,j],excess=costs)
    return None


def intersection(row):
    (xl,xh),(yl,yh) = row
    return (xh-H,xl+H),(yh-Y,yl+Y),(C*xh+T*(yh-E),C*xl+T*(yl+E))


def construct(rows,m):
    # Shrink before rounding. All reports will be integer ticks with distinct
    # residues in each ranked column. M = T*(z-y), so its units agree with C*x.
    pad = 20*(C+T)
    xs,ys,zs = zip(*(intersection(r) for r in rows))
    limits = [(C*l+pad,C*h-pad) for l,h in xs]
    limits += [(u-T*h+pad,v-T*l-pad) for (l,h),(u,v) in zip(ys,zs,strict=True)]
    centers = cone(limits,DISTS[m],L-2*pad)
    if centers is None:
        return None
    def tag(a,i):
        return a+(i-a)%3
    reports = []
    for i,(l,h),(u,v) in zip(I,ys,zs,strict=True):
        p = centers[3+i]
        left,right = max(l*T,u-p),min(h*T,v-p)
        if right-left<12*T:
            return None
        x = tag(centers[i]//C,i)
        y = tag((left+right)//(2*T),i)
        z = tag(y+p//T,i)
        reports.append([x,y,z,p//C,y])
    return reports


def check(rows,m,reports):
    x,y,z,ax,ay = zip(*reports)
    need(all(len(set(v))==3 for v in (x,y,z)),"Rank ties")
    slack = []
    for i in I:
        for a,b in product(*rows[i]):
            slack.extend((C*(H-abs(x[i]-a)),T*(Y-abs(y[i]-b)),
                          C*(AX-abs(ax[i]-a)),T*(AY-abs(ay[i]-b)),
                          T*E-abs(T*(z[i]-b)-C*a)))
    need(min(slack)>=0,"Invalid true report")
    # Preserve the real y-pilot link and Alice row in both alternatives.
    edges = [(i,j) for i,j in product(I,I) if j!=P[m][i]]
    for i,j in edges:
        u = overlap(box(x[i],H),box(ax[j],AX))
        v = overlap(box(y[j],Y),box(ay[j],AY))
        need(feasible(u,v,[(C,T*(z[j]-E),T*(z[j]+E))]),"Invalid alternative")
    alts = [k for k,p in enumerate(P) if all((i,p[i]) in edges for i in I)]
    need(len(alts)==2 and parity(alts[0])==parity(alts[1]),"Parity")
    return dict(missing=m,reports=reports,perms=alts,min_scaled_slack=min(slack))


def assess(key,d):
    data = pool(key)
    yes,no,left = {},{},[]
    for i in d["alarms"]["cycles"]:
        info = d["details"][str(i)]
        r = [data[t] for t in info["triple"]]
        removed = {}
        for u,m,_ in info["cycles"]:
            bad = impossible(r,m)
            if bad:
                removed[str(u)+"."+str(m)] = bad
            elif u==0:
                reports = construct(r,m)
                if reports:
                    yes[i] = check(r,m,reports)
                    break
        if i not in yes:
            if len(removed)==len(info["cycles"]):
                no[i] = removed
            else:
                left.append(i)
    print(key,"integer witnesses",len(yes),"Alice exclusions",list(no),"open",left)
    return dict(witnesses=yes,excluded=no,open=left)


def run(write):
    groups = load("forecast241.json")["groups"]
    results = {k:assess(k,v) for k,v in groups.items()}
    save("adversary241.json",encoded(dict(inputs=pins(*SRC),results=results)),write)


if __name__=="__main__":
    run(mode())
