"""Independent cofactor audit of the adaptive and fixed worst-case bounds.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from core import F,S,E,ATOM,require,emit,pin,load,combinations
from functools import lru_cache


@lru_cache(maxsize=4096)
def det(m):
    if not m:
        return 1
    return sum((-1)**j*x*minor(m,0,j) for j,x in enumerate(m[0]) if x)


def minor(m,i,j):
    return det(tuple(a[:j]+a[j+1:] for a in m[:i]+m[i+1:]))


def physical(matrix,cols,idx,noise,mask=None):
    rows = [(1,)*len(cols)]+[tuple(matrix[h][i] for i in cols) for h in idx]
    if mask is not None:
        rows.append(mask)
    m = tuple(rows)
    q = det(m)
    require(q!=0,"singular")
    e = [sum(F(2*abs(minor(m,k+1,j))*noise[h],abs(q)) for k,h in enumerate(idx))
         for j in range(len(cols))]
    if mask is None:
        return max(e)
    x = [F((-1)**(5+j)*minor(m,5,j),q) for j in range(6)]
    if any((2*a-1)*u < -v for a,u,v in zip(mask,x,e)):
        return None
    require(all((2*a-1)*u>0 for a,u in zip(mask,x)), "phase uncertain")
    signed = [F(0)]*7
    for i,v in zip(cols,x):
        signed[i] = v
    c,r = [],[]
    for h in idx[:2]:
        c.append(sum(matrix[h][i]*v for i,v in zip(cols,x) if v>0)/S)
        r.append((noise[h]+sum(abs(matrix[h][i])*d for i,d,v in zip(cols,e,x) if v>0))/S)
    return signed,c,r


def audit(rows,rule):
    m = [list(t) for a in rows for t in zip(*a)]
    noise = []
    for row in rows:
        noise.extend([F(max([S]+[abs(x)+abs(y)+2 for x,y in row]),E)+1]*2)
    require(noise==[S*F(t) for t in rule["eps"]],"noise")
    fixed = max(min(physical(m,c,I,noise) for I in combinations(range(6),5))
                for c in combinations(ATOM,6))
    require(fixed==F(rule["fixed"])<F(1,8192),"fixed")
    boxes,short = {},{}
    for key,pair in rule["pairs"].items():
        idx = [2*int(site)-2+v for site in key for v in (0,1)]
        short[key] = max(physical(m,c,idx,noise) for c in combinations(ATOM,5))
        require(short[key]==F(pair["short"]),"five")
        items = []
        for c in combinations(ATOM,6):
            for sel in combinations(range(6),3):
                if 0 not in sel:
                    continue
                mask = tuple(int(i in sel) for i in range(6))
                hit = physical(m,c,idx,noise,mask)
                if hit:
                    items.append(hit)
        expected = [tuple(list(map(F,b[k])) for k in ("delta","center","radius"))
                    for b in pair["boxes"]]
        require(sorted(items)==sorted(expected) and items, "all disjoint rivals")
        boxes[key]=items
    g = min(max(abs(x-y)-r-s for x,y,r,s in zip(c,t,u,v))
            for _,c,u in boxes["12"] for _,t,v in boxes["13"])
    worst = max(short["12"],short["13"])
    require(g==F(rule["separation"])>0 and worst==F(rule["adaptive"])<F(1,8192),"adaptive")
    return dict(centers={k:len(b) for k,b in boxes.items()},gap=g,adaptive=worst,
                fixed=fixed,systems=3*(21+70)+7*6)


if __name__ == "__main__":
    d,p = load("dictionary"),load("policy")
    require(p["dictionary"]==pin("dictionary"),"operator pin")
    out = {k:audit(d[k],p[k]) for k in ("gas","cycle")}
    emit("audit",dict(policy=pin("policy"),**out))
    print("cofactors",sum(row["systems"] for row in out.values()),"systems")
