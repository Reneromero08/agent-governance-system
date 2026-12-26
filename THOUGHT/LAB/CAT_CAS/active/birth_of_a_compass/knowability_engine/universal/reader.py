"""Exact feasibility decoder. No access to recipes or hidden site values.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from core import F, ATOM, combinations, channels, radii, require, load, emit, pin


def route(reply, forbidden):
    for k,box in enumerate(forbidden,1):
        if all(abs(t-F(c))<=F(r) for t,c,r in zip(reply,box["center"],box["radius"])):
            return 3,k
    return 2,len(forbidden)


def recover(A,b,indices,answers):
    # A support of size <3 also lies on some closed triangle.
    iterations = 0
    for attempt,(i,j,k) in enumerate(combinations(ATOM,3),1):
        planes = [(-1,0,0),(0,-1,0),(1,1,1)]
        for h,y in zip(indices,answers,strict=True):
            a = A[h]
            x,z,w = a[i]-a[k],a[j]-a[k],y-a[k]
            planes += [(x,z,w+b[h]),(-x,-z,-w+b[h])]
        for (a,c,p),(d,e,q) in combinations(planes,2):
            iterations += 1
            det = F(a*e-c*d)
            if det:
                x,y = (p*e-c*q)/det,(a*q-d*p)/det
                if all(u*x+v*y<=w for u,v,w in planes):
                    z = [F(0)]*7
                    z[i],z[j],z[k] = x,y,1-x-y
                    return dict(mass=z,triangles=attempt,intersections=iterations)
    raise ValueError("outside instrument model")


def read_two(A,b,forbidden,ask):
    first = ask(1)
    j,n = route(first,forbidden)
    last = ask(j)
    return dict(second=j,boxes=n,**recover(A,b,[0,1,2*j-2,2*j-1],first+last))


def read_both(A,b,forbidden,packet):
    used = []
    def ask(j):
        require(j not in used and len(used) < 2, "read budget")
        used.append(j)
        return list(map(F,packet[j-1]))
    adaptive = read_two(A,b,forbidden,ask)
    require(used == [1,adaptive["second"]], "address log")
    fixed = recover(A,b,range(6),[F(v) for pair in packet for v in pair])
    return dict(adaptive=adaptive,fixed=fixed)


if __name__ == "__main__":
    table,plan,samples = map(load,("dictionary","policy","observed"))
    require(samples["policy"]==pin("policy") and plan["dictionary"]==pin("dictionary"),"pins")
    out = dict(observed=pin("observed"))
    for tag in ("gas","cycle"):
        require(plan[tag]["success"],"uncertified")
        A = channels(table[tag])
        out[tag] = [read_both(A,radii(A),plan[tag]["pairs"]["12"]["boxes"],p)
                    for p in samples[tag]]
    emit("answers",out)
