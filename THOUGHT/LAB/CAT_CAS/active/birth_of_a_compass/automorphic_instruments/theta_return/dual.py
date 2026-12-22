"""Two independent forecasts. One uses high spatial modes, one uses only gas.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: infer the obstruction to reflection from odd theta observations and transfer to complex gas
OFF-FRAME: signed unit residues, reciprocal heights, discrete exponent family, later odd character probes
"""
from common import *
from flint import dirichlet_char
from math import gcd

def characters(q):
    for j in range(1,q):
        if gcd(j,q)==1:
            c=dirichlet_char(q,j)
            if c.parity():
                yield j,c

def upper(q,r,s):
    # Integral of the high half from y=1. Charge all terms beyond 60.
    half=(s+1)/2
    a=pi/q
    u=[acb(0) for _ in r]
    for n in range(1,61):
        j=n%q
        sign=1
        if j>q//2:
            j=q-j
            sign=-1
        if j in r:
            t=acb(a*n*n)
            u[r.index(j)]+=sign*n*t.gamma_upper(half)*t**(-half)
    tail=(-a*61**2).exp()/(a*61*(1-(-a*123).exp()))
    need(0<half.real<1 and tail<arb("1e-100"),"integral")
    e=arb(0,tail.upper())
    return acb_mat([[x+acb(e,e)] for x in u])

def physics(row,label):
    q,r=label
    T=acb_mat(unpackmat(row["T"]))
    V=acb_mat(unpackmat(row["V"])) if row["ask"] else None
    h=[]
    for s in points():
        a,b=upper(q,r,s),upper(q,r,1-s)
        factor=acb(q/pi)**((s+1)/2)*((s+1)/2).gamma()
        h.append((a,b,factor))
    cases=[]
    for j,c in characters(q):
        x=acb_mat([[c(n) for n in r]])
        dual=acb_mat([[c(n).conjugate() for n in r]])
        loss=maximum(x*V) if V is not None else arb(0)
        closes=bool(loss<tol)
        if not closes:
            need(any(abs(t)>tol for t in (x*V).entries()),"ambiguous character")
        action=x*T
        phase=action[0,r.index(1)]
        vals=[]
        for a,b,scale in h:
            def out(y):
                return complex_box(((x*a)[0,0]+y)/scale)
            vals.append(dict(full=out((action*b)[0,0]),self=out(phase*(x*b)[0,0])))
        cases.append(dict(id=j,closed=closes,root=complex_box(phase),
                          dual=bool(maximum(action-phase*dual)<tol),
                          self=bool(maximum(action-phase*x)<tol),values=vals))
    return cases

def gas(row,packet):
    out=[]
    for x,z in packet:
        a=acb_mat([[value(t)] for t in x])
        b=acb_mat([[value(t)] for t in z]) if z else None
        corrected=infer(row,a,b)
        raw=acb_mat(unpackmat(row["T"]))*a
        out.append([[complex_box(t) for t in M.entries()] for M in [corrected,raw,a]])
    return out

if __name__=="__main__":
    if sys.argv[1]=="physics":
        protect(["law","decoded"],"roots")
        record("roots",[physics(r,l) for r,l in zip(get("law"),get("decoded"),strict=True)])
    elif sys.argv[1]=="gas":
        protect(["law","offer"],"gas")
        record("gas",[gas(r,l) for r,l in zip(get("law"),get("offer"),strict=True)])
    else:
        raise ValueError("stage")
