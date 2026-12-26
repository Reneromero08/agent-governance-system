"""After discovery only, test the arithmetical meaning of each recovered translation.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: recover the hidden geometry of an anonymous Picard experiment and test its arithmetic
OFF-FRAME: one occupied branch, synchronized anonymous sites, projective angles, recurrence and separate prime calibration
"""
from core import *
from itertools import permutations,product
from functools import lru_cache
POINTS=[(2,1),(3,2),(4,1),(5,2)]
Q=[a*a+b*b for a,b in POINTS]
TESTS=[".83","3.77","-6.21"]


def rot(i,t):
    a,b=POINTS[i//2]
    p=Q[i//2]
    ray=C(a,b if i%2 else -b)**4/p**2
    return ray*C(0,-t*R(p).log()/2).exp()/R(p).sqrt()


@lru_cache(None)
def sample(i,code,offset):
    t=R(offset)+sum((1 if code>>j&1 else -1)*2*R.pi()/R(p).log() for j,p in enumerate(Q))
    return rot(i,t)


@lru_cache(None)
def angle(mid,radius):
    return C(0,-R.pi()*(R(mid)+R(0,radius))/U).exp()


def solve(row,codes,idx,offset):
    root=R(Q[idx//2]).sqrt()
    b=R(0,(root+1/root).upper())
    for code,entry in zip(codes,row,strict=True):
        if entry==FULL:
            continue
        x=sample(idx,code,offset)
        u=angle(*entry)
        top=(u*(1+x*x)).imag
        bottom=(u*x).imag
        if not (top-b*bottom).contains(0):
            return None
        if not bottom.contains(0):
            h=top/bottom
            if not b.overlaps(h):
                return None
            b=b.intersection(h)
    return b


def values(idx,c):
    if idx==-1:
        return [None for _ in TESTS]
    out=[]
    for t in TESTS:
        x=rot(idx,R(t))
        z=1+x*(x-c)
        out.append([v.str(42,more=True) for v in [z.real,z.imag]])
    return out


def enumerate_frames(panel,data,offset):
    need(len(data["real"])==1,"one reference")
    accepted=[]
    count=0
    for sys in data["systems"]:
        need(sys["complete"],"graph budget")
        need(len(sys["groups"])==4 and all(len(g)==2 for g in sys["groups"]),"paired norms")
        for candidate in sys["commuting"]:
            if not candidate["regular"]:
                continue
            for perm in permutations(range(4)):
                for origin in range(16):
                    count+=1
                    need(count<=10000,"frame budget")
                    codes=[None]*16
                    for n,site in enumerate(candidate["orbit"]):
                        codes[site]=origin^sum(1<<perm[j] for j in range(4) if n>>j&1)
                    pairs=[]
                    for j,(a,b) in enumerate(sys["groups"]):
                        options=[]
                        for side in (0,1):
                            first=2*perm[j]+side
                            c=solve(panel[a],codes,first,offset)
                            if c is None:
                                continue
                            d=solve(panel[b],codes,first^1,offset)
                            if d is not None:
                                options.append([(a,first,c),(b,first^1,d)])
                        if not options:
                            break
                        pairs.append(options)
                    if len(pairs)!=4:
                        continue
                    for mix in product(*pairs):
                        channels=[None]*len(panel)
                        channels[data["real"][0]]=dict(ideal=-1)
                        for pair in mix:
                            for col,idx,c in pair:
                                channels[col]=dict(ideal=idx,trace=c.str(42,more=True),tests=values(idx,c))
                        accepted.append(dict(codes=codes,channels=channels))
    print("frames",count,"surviving assignments",len(accepted))
    return dict(tried=count,winners=accepted)


if __name__=="__main__":
    idx=sys.argv[1]
    guard(["panel"+idx,"graph"+idx],"inferred"+idx)
    save("inferred"+idx,enumerate_frames(load("panel"+idx),load("graph"+idx),["0",".375"][int(idx)]))
