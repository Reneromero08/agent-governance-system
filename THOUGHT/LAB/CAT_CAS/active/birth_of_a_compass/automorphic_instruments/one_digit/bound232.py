"""Check angular ambiguity and recovery in the full product using ball arithmetic.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh bound232.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights within a finite angular band
BRANCH_STATUS: OPEN
OFF_MOONSHOT: height limits and finite angular resolution in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""

import json
from flint import arb,acb,ctx
from budget229 import representatives
from height231 import slope,above,below,U
from peel227 import HERE,digest,encoded,need,mode,save
from search232 import CASES,SCALE,HEIGHT,ITER

HIDE = 36
NOISE = 99999


def split(H):
    return [(a,b) for a,b in representatives(H) if a>1 and b>0]


def witness(item):
    # Full continuum in t. Bound the odd log half difference using an
    # endpoint polynomial, a cubic interpolation cost and a uniform tail.
    L = item["hidden"]
    T = arb(item["through"])/HEIGHT
    weights = item["weights"]
    need(0<L<item["cap"] and item["through"]>=item["height"]>0,"Range")
    need(weights[0]*100>3*SCALE and all(abs(i)<=2*SCALE for i in weights),"Witness")
    endpoint = [arb(0) for i in range(L)]
    cubic = remainder = arb(0)
    for (a,b),w in zip(split(HIDE),weights,strict=True):
        y = arb(w)/SCALE
        r = arb(a*a+b*b)**-3
        delta = T*arb(a*a+b*b).log()/2
        phase = (acb(a,b)/arb(a*a+b*b).sqrt())**4
        value = 1
        h1 = 2*r*y
        h3 = 2*r**3*(y**3/3-y)
        one,three = h1*delta.sin(),h3*(3*delta).sin()
        for i in range(L):
            value = value*phase
            s = value.imag
            endpoint[i] += s*one+(3*s-4*s**3)*three
        cubic += (abs(h1)*delta**3+abs(h3)*(3*delta)**3)/6
        remainder += 4*r**5/(5*(1-r*r))
    edge = max(abs(x).upper() for x in endpoint)
    # With v=|t|/T in [0,1], v*edge+v*(1-v^2)*cubic <= edge.
    need(edge>=2*cubic,"Endpoint envelope")
    err = (edge+remainder).exp()-1
    need(err<arb(1)/100000,"Collision missing")
    return dict(hidden=L,through=item["through"],edge=above(edge),floor=below(edge),
                cubic=above(cubic),tail=above(remainder),relative=above(err),
                gap=below(2*arb(weights[0])/SCALE))


def unpack(item):
    M = item["cap"]
    q = dict(item["row"])
    need(len(q)==len(item["row"]) and all(q.values()),"Repeated or zero coefficient")
    need(max(map(abs,q))==M and all(sum(v for k,v in q.items() if k%2==e)==0
                                   for e in (0,1)),"Unbalanced parity")
    sites = sorted(set(q)|{-m for m in q})
    i,j = item["pair"]
    need(i in sites and j in sites and i%2==0 and j%2==1,"Ramified pair")
    return sites,[arb(q.get(m,0))/SCALE for m in sites],sites.index(i),sites.index(j)


def upper(item):
    m,q,i,j = unpack(item)
    T = arb(item["height"])/HEIGHT
    H = 196 if item["cap"]>100 else 152 if item["cap"]>60 else 128 if item["cap"]>=50 else 96
    norm = sum(abs(v) for v in q)
    noise = norm/NOISE
    leak = lip = near = powers = rem = dropped = arb(0)
    K = 8
    factors = split(H)
    need(factors[0]==(2,1),"Pair convention")
    for a,b in factors:
        rho = arb(a*a+b*b)
        r = rho**-3
        v = (acb(a,b)/rho.sqrt())**4
        twist = acb(0,T*rho.log()/2).exp()*r
        z = [twist*v**h for h in m]
        for side in (0,1):
            if side:
                z = z[::-1]
            def proj(k):
                return sum(x*(u**k).real for x,u in zip(q,z,strict=True))
            first = sum(x*u.real for x,u in zip(q,z,strict=True))
            if a==2:
                leak += 2*abs(first-int(side==0))
                lip += sum(k*abs(proj(k)) for k in range(2,K+1))
                lip += norm*r**(K+1)*(K+1-K*r)/(1-r)**2
            else:
                near += 2*abs(first)
                through = 4 if a<=16 else 1
                powers += sum(2*abs(proj(k))/k for k in range(2,through+1))
                rem += 2*r**(through+1)/((through+1)*(1-r))
                dropped += abs(z[i].real-z[j].real)+r*r/(1-r)
    beyond = 1/(arb(H)**4*(1-arb(H+1)**-6))
    costs = [noise,leak,near,powers,norm*rem,norm*beyond]
    need(0<lip<1,"Correction slope")
    # Round every term out before iterating. Same bound on the reflected row.
    base = sum(map(above,costs))
    slope_ticks = above(lip)
    history = [2*U]
    for _ in range(ITER):
        history.append(base+(history[-1]*slope_ticks+U-1)//U)
    r = arb(1)/125
    loss = 2*r/(1-r)**2
    s = (arb(2).log()*T/2).cos()
    d = slope(arb(1)/8,s)
    need(0<s<1 and d>0,"Ramified slope")
    ram_base = above(dropped+beyond+arb(1)/NOISE)
    ram_slope = below(d)
    ram_num = ram_base+(history[-1]*above(loss)+U-1)//U
    ram = (ram_num*U+ram_slope-1)//ram_slope
    need(history[-1]*100<3*U and ram*100<3*U,"Does not certify")
    return dict(cap=item["cap"],height=item["height"],readings=len(m),H=H,
                retained_pairs=len(factors),norm=above(norm),costs=list(map(above,costs)),
                lip=slope_ticks,history=history,ram_base=ram_base,loss=above(loss),
                ram_slope=ram_slope,ram=ram)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {s:digest((HERE/s).read_bytes()) for s in
           ("bound232.py","search232.py","search232.json","height231.py","budget229.py","peel227.py")}
    designs = json.loads((HERE/"search232.json").read_bytes())
    need(designs["scale"]==SCALE,"Unit")
    rows = []
    for item,(M,T,L,W) in zip(designs["rows"],CASES,strict=True):
        need([item[k] for k in ("cap","height","hidden","through")]==[M,T,L,W],"Layout")
        lo = witness(item)
        hi = upper(item)
        print(M,T,lo["relative"]/1e12,hi["readings"],hi["history"][-1]/U,hi["ram"]/U,flush=True)
        rows.append(dict(lower=lo,upper=hi))
    save("bound232.json",encoded(dict(inputs=src,unit=U,rows=rows)),write)


if __name__=="__main__":
    run(mode())
