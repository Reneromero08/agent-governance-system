"""Reprice every new guarantee with separate Arb kernel sums and actual centered moments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit259.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify minimum raw precision for an unfamiliar prime direction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from bisect import bisect_left,bisect_right
from fractions import Fraction as F
from math import comb
from flint import ctx,arb
from grade254 import load
from frame257 import ball
from major259 import COORD,BASE,UNIT,EPS,price,design,build,rem,top
from peel227 import encoded,need,digest,save,lock,mode

SOURCE = ("audit259.py","clock259.json","short259.json","major259.py","thin258.json",
          "thin258.py","limits257.py","frame257.py","residual257.py","atlas256.py")


def high(a):
    return F(int((a*10**20).upper().ceil().unique_fmpz()),10**20)


def basis(v):
    ctx.prec,ctx.threads = 192,1
    rows,kind,total,tail = build(v)
    ctx.prec = 112
    log = {r:ball(r).log() for r in set().union(*[set(h) for h in rows.values()])}
    for cutoff in (F(1,10**7),F(0)):
        dropped = {}
        cache = []
        for h in rows.values():
            cells = []
            for r,a in sorted(h.items()):
                if a<cutoff:
                    dropped[r] = max(dropped.get(r,0),a)
                else:
                    cells.append((log[r],r,ball(a)))
            x = [c[0] for c in cells]
            need(all(i<j for i,j in zip(x,x[1:])),"Monotonicity")
            cache.append((x,cells))
        sources = [(m,(arb(m)/5).log(),ball(v[m]),*cache[k]) for m,k in zip(COORD,kind,strict=True)]
        gap = min(y[1]-x[1] for x,y in zip(sources,sources[1:]))
        # log(4624/10) < 7. Both periods in log units exceed 10.
        need(sources[-1][1]-sources[0][1]<7 and gap>arb(1)/1200,"Spacing")
        yield sources,ball(total),ball(tail+sum(dropped.values())),gap


def near(center,width,sources,kernel,p,remove):
    ans = arb(0)
    for m,x,v,phases,cells in sources:
        c = center-x
        lo,hi = bisect_left(phases,c-width),bisect_right(phases,c+width)
        need((not lo or phases[lo-1]<c-width) and
             (hi==len(phases) or phases[hi]>c+width),"Bisection")
        subtotal = arb(0)
        for q in range(lo,hi):
            shift,r,a = cells[q]
            if p==m and remove==r:
                need((shift-c).contains(0),"Direct component")
                continue
            subtotal += a*kernel(shift-c)
        ans += subtotal*v
    return ans


def short(p,k,d,v,data):
    sources,mass,tail,gap = data
    t = arb(87)/200
    w = (arb(p)/5).log()*t
    N = d["sites"]
    a = d["L"][COORD.index(p)]
    b = 2*N-a
    def K(x):
        u = x/2
        if u.contains(0):
            return arb(1)
        return ((a*u).sin()*(b*u).sin())/(a*b*u.sin()**2)
    def kernel(x):
        return abs(K(t*x))
    g = gap*t
    cut = arb(3)/25
    pi = arb.pi()
    need(sources[0][1]*t>cut and (sources[-1][1]+arb(900).log())*t<2*pi-cut,"Wrap")
    total = 1+(620+16*pi**2/(6*g*g))/(a*b)
    far = 2*(1/(cut/2).sin()**2+2*(cut/2).cot()/g)/(a*b)
    dc = arb(0)
    leak = arb(0)
    for h in range(1,k+1,2):
        weight = arb(comb(k,(k-h)//2))/comb(k,k//2)
        dc += 2*weight*K(w*h)
        for j in (-h,h):
            x = w*j
            c = x-2*pi*int((x/(2*pi)).floor().unique_fmpz())
            cell = near(c/t,cut/t,sources,kernel,p,1 if j==1 else 0)
            leak += weight*(cell+ball(max(v.values()))*(total*tail+far*mass))
    leak += abs(dc)*ball(max(v.values()))*total*mass
    noise = arb(0)
    for i in range(N):
        y = (2*(w*i).cos())**k/comb(k,k//2)
        noise += (1 if not i else 2)*min(N-i,a,b)*abs(y-dc)
    return noise/(a*b),leak,arb(1)


def peak(p,bid,v,data):
    sources,mass,tail,gap = data
    N = bid["side"]
    L = (arb(p)/5).log()
    pi = arb.pi()
    def K(x):
        u = pi*x/(2*L)
        if u.sin().contains(0):
            return arb(1)
        return ((N*u).sin()/(N*u.sin()))**4
    width = arb(1)/25
    need(L>5 and sources[-1][1]+arb(900).log()+28*arb(2).log()+width<7*L,"Range")
    total = 1+pi**4/45*(2*L/(gap*N))**4
    far = 1/(N*(pi*width/(2*L)).sin())**4
    noise,dc,leak = arb(0),arb(0),arb(0)
    coeff = {}
    m = bid["window"] or 2
    for i in range(1,m):
        for j in range(1,m):
            s = 2*(i-j)
            coeff[s] = coeff.get(s,0)+i*j*(m-i)*(m-j)
    gain = F(1)+F(coeff.get(-2,0),128*coeff[0])
    need(gain==F(bid["gain"]),"Gain")
    for s,z in coeff.items():
        weight = arb(z)/coeff[0]
        r = s*arb(2).log()
        dc += weight*K(r-L)
        noise += weight*K(r)
        val = mass*ball(sum(v.values()))*far+ball(max(v.values()))*tail*total
        for j in range(-7,8,2):
            c = j*L-r
            if c+width<sources[0][1] or c-width>sources[-1][1]+arb(900).log():
                continue
            remove = {0:1,-2:4}.get(s,0) if j==1 else 0
            val += near(c,width,sources,K,p,remove)
        leak += weight*val
    return noise+dc,leak+1400*dc,ball(gain)


def run():
    d,v = design()
    quick,full = basis(v)
    clocks = load("clock259.json")["rows"]
    reuse = load("short259.json")["rows"]
    out = {}
    for key,item in reuse.items():
        p,b = int(key),item["depth"]
        record = {}
        for kind in ("peak","short"):
            if kind=="short" and not item["use"]:
                continue
            for dense,data in enumerate((quick,full)):
                noise,leak,gain = (peak(p,clocks[key],v,data) if kind=="peak"
                                  else short(p,item["use"],d,v,data))
                amp = high((noise*(1+ball(rem(BASE/2**b)))+leak)/gain)
                cap = price(p,b,v,amp)
                if cap<=EPS:
                    break
            need(cap<=EPS,f"Alternate bound {kind} {p} {float(cap)}")
            record[kind] = dict(dense=dense,cap=top(cap),noise=top(high(noise)),
                                leak=top(high(leak)))
        out[p] = record
        if len(out)%20==0:
            print(len(out),flush=True)
    return dict(unit=UNIT,rows=out)


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    save("audit259.json",encoded(dict(inputs=src,**run())),write)
