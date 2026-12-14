"""Independently intersect boundary lines in every decisive nominal example.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh witness236.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover associations and orientation from unlabelled Gaussian prime measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a mixed projection of two conjugate differences with shuffled rows
OFF-FRAME: calibrates row links and relative signs from supplied branch magnitudes
"""

from fractions import Fraction as Q
from itertools import combinations,permutations
from functools import lru_cache
from bound235 import load,pins
from read235 import first,diff,box,SHELL,extend,UNIT,LOG
from blind236 import packets
from peel227 import need,save,encoded,mode

PERMS = tuple(permutations(range(3)))
SRC = ("witness236.py","repeat236.json","confirm236.json","panel235.json","panel236.json",
       "bound236.json","bound235.json","read235.py","blind236.py","peel227.py")


@lru_cache(maxsize=1024)
def vertices(rect,bands):
    # Physical coordinates (X/10^12,Y/10^24). Cramer's rule on every pair of
    # boundary lines, including box endpoints. All denominators stay positive.
    (l,h),(a,b) = rect
    a,b = a*UNIT,b*UNIT
    lines = [(1,0,l),(1,0,h),(0,1,a),(0,1,b)]
    lines += [(c,1,w) for c,s,t in bands for w in (s,t)]
    good = set()
    for (p,q,r),(u,v,w) in combinations(lines,2):
        den = p*v-q*u
        if not den:
            continue
        x,y = r*v-q*w,p*w-u*r
        if den<0:
            den,x,y = -den,-x,-y
        if l*den<=x<=h*den and a*den<=y<=b*den and all(s*den<=c*x+y<=t*den for c,s,t in bands):
            good.add((Q(x,den*UNIT),Q(y,den*UNIT**2)))
    return tuple(sorted(good))


def rectangle(packet,readers,options,idx,sgn):
    a,x,y,mixed = packet
    def flip(v):
        return v if sgn==1 else (-v[1],-v[0])
    def read(row,reader):
        y = SHELL
        for k in (1,2,3):
            y = extend(row,reader,False,k,y)
        return box(*first(row,reader,False)),y
    lhs = [read(row,readers[0]) for row in a]
    rhs = [(flip(e),flip(f)) for e,f in [read(t+u,readers[1]) for t,u in zip(x,y,strict=True)]]
    obs = []
    for j in idx:
        d = options[j]
        signals = [sgn*round(Q(diff(pair,0,False)*d["q"],2*LOG)) for pair in mixed[j]]
        obs.append([(d["c"],(z-d["cap"])*UNIT,(z+d["cap"])*UNIT) for z in signals])
    def both(a,b):
        return (max(a[0],b[0]),min(a[1],b[1]))
    masks = [0]*5
    details = []
    for i,p in enumerate(PERMS):
        for j,q in enumerate(PERMS):
            r = [(both(lhs[h][0],rhs[k][0]),both(lhs[h][1],rhs[p[k]][1])) for k,h in enumerate(q)]
            if not all(vertices(b,()) for b in r):
                continue
            flag = 1<<(6*i+j)
            masks[0] |= flag
            allowed = [[f for f in PERMS if all(vertices(b,(col[n],)) for b,n in zip(r,f))]
                       for col in obs]
            for k,w in enumerate(allowed,1):
                if w:
                    masks[k] |= flag
            if not all(allowed):
                continue
            masks[3] |= flag
            for u in allowed[0]:
                for v in allowed[1]:
                    tests = [vertices(b,(obs[0][h],obs[1][g])) for b,h,g in zip(r,u,v,strict=True)]
                    if all(tests):
                        masks[4] |= flag
                    if sgn==-1:
                        for k,row in enumerate(tests):
                            if row:
                                continue
                            bands = [obs[0][u[k]],obs[1][v[k]]]
                            shapes = [vertices(r[k],(s,)) for s in bands]
                            spans = [(s[0][0],s[-1][0]) for s in shapes]
                            gap = max(a for a,b in spans)-min(b for a,b in spans)
                            details.append(dict(perms=[i,j,u,v],slot=k,rect=r[k],bands=bands,
                                                spans=[[str(a),str(b)] for a,b in spans],
                                                gap=str(gap),polygons=[[[str(x),str(y)] for x,y in s]
                                                                       for s in shapes]))
    return masks,details


def run(write):
    src = pins(*SRC)
    data,checks = load("repeat236.json"),load("confirm236.json")["stats"]
    old = list(packets(load("panel236.json"),load("panel235.json"),"replay"))
    readers = load("bound235.json")["readers"]
    options = load("bound236.json")["options"]
    cases = {}
    for k in ("replay","normal","faint"):
        batch = old if k=="replay" else data["fresh"][k]
        cases[k] = []
        for i in checks[k]["clean"]["continuous_gain"]:
            index,forecast = data["forecasts"][k]["clean"][i]
            for s,m in zip((1,-1),forecast,strict=True):
                actual,proof = rectangle(batch[i],readers,options,index,s)
                need(actual==m,"Alternate geometry")
            need(proof and actual[3] and not actual[4],"No exclusion")
            cases[k].append(dict(index=i,chosen=index,reverse=actual,proof=proof))
            for record in proof:
                print(k,i,record["slot"],record["spans"],float(Q(record["gap"])))
    save("witness236.json",encoded(dict(inputs=src,cases=cases)),write)


if __name__=="__main__":
    run(mode())
