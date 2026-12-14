"""Check Neon's symmetric period schedule, including a collision when the third prime is optional.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh symmetric229.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 decide which readings identify three weights before opening the grades
BRANCH_STATUS: OPEN
OFF_MOONSHOT: angular observations of Gaussian Euler products with unknown gain
OFF-FRAME: estimates real weights from ordered log magnitudes
"""

from itertools import product
import numpy as np
from flint import arb,acb,ctx

from peel227 import HERE,need,digest,encoded,save,mode
from fault229 import read,ticks
from budget229 import basis,derivative

SITES = (0,40,-40,120)
PHASE = np.pi*np.array(SITES)/60
C = -np.cos(PHASE*np.log(2)/np.log(5))
B = 1/99999


def nuisance(d,c):
    return -.5*np.log((3969+64*d*d+256*c*c-1040*d*c)/4096)


def invert(logs):
    diff = logs[...,3]-logs[...,0]
    a,b = -2.,2.
    for _ in range(51):
        m = (a+b)/2
        keep = nuisance(m,C[3])-nuisance(m,C[0])<diff
        a,b = np.where(keep,m,a),np.where(keep,b,m)
    return (a+b)/2


def pair(y):
    x,u,v = np.moveaxis(y,-1,0)
    p = (2*x-u-v)*125/3
    q = (u-v)*125/np.sqrt(3)
    return (p*15625/11753+q*15625/10296)/2,(p*15625/11753-q*15625/10296)/2


def solve(logs):
    d = invert(logs)
    a,b = pair(logs[...,:3]-nuisance(d[...,None],C[:3]))
    return d,a,b


def sweep():
    # Direct complex multiplication at the two signed heights. The decoder
    # sees only the four logs. Reuse a fixed gain within each transcript.
    d,a,b = np.array(list(product(np.arange(-8,9)/4,repeat=3))).T
    p = np.array([1+1j,2+1j,2-1j])
    z = np.exp(-12j*np.angle(p)-(6+1j*PHASE[:,None]/np.log(np.sqrt(5)))*np.log(abs(p)))
    param = np.column_stack([d,a,b])
    Y = 2.**(np.arange(len(d))[:,None]%17-8)/abs(np.prod(1-z*param[:,None,:]+z*z,axis=2))
    result = {}
    for label,patterns in (("clean",[(0,)*4]),("endpoints",list(product((-1,1),repeat=4)))):
        worst = np.zeros(3)
        for signs in patterns:
            Z = Y/(1+np.array(signs)/1e5)
            v = np.array(solve(np.log(Z))).T
            worst = np.maximum(worst,abs(v-param).max(axis=0))
        need(worst[0]<.000264 and max(worst[1:])<.026519,"Grid loss")
        result[label] = dict(triples=len(d)*len(patterns),
                             peaks=[format(t,".12f") for t in worst])
    return result


def invisible():
    # With d free, the return can be exactly zero. With d absent the pair
    # and gain may imitate that particular three-factor world at all four sites.
    c = -(2*arb(2).log()/arb(5).log()).cos_pi()
    mid = -(2*arb(2).log()/(3*arb(5).log())).cos_pi()
    need(-1<mid and mid<c and c>arb(9)/10,"Non-nested phases")
    d = 16*(c-1)/65
    def hidden(j):
        return read((d,"0","0","0","1"),j,3)
    def plain(w,g,j):
        t = arb.pi()*j/(30*arb(5).log())
        z = (-acb(6,t)*arb(5).log()/2).exp()
        x = acb(11753,10296)/15625
        def f(v):
            return 1-w*v+v*v
        return g/abs(f(x*z)*f(x.conjugate()*z))
    A = hidden(40)/hidden(0)
    def ratio(w):
        return plain(w,1,40)/plain(w,1,0)
    need(ratio(-1)>A and ratio(arb(-99)/100)<A,"No matching weight")
    weight,gain = "-0.9974334995513814","0.9993249875880116"
    def gap(i):
        return abs(plain(arb(weight),arb(gain),i)/hidden(i)-1)
    values = [gap(i) for i in SITES]
    need(all(x<arb("1e-14") for x in values) and gap(240)>arb("0.01"),"Collision")
    return dict(c=ticks(c),mid=ticks(mid),null_weight=ticks(d),unmodeled=weight,gain=gain,
                relative=[ticks(x) for x in values],second_return=ticks(gap(240)))


def joint():
    # Separate decoder on these same signed heights. No bisection.
    L,z = basis(SITES,3)
    E = derivative(L,z,128)
    b = [sum(abs(L[i,j]) for j in range(4))/99999 for i in range(3)]
    e = [arb(2)]*3
    for _ in range(16):
        e = [(b[i]+sum(E[i,k]*e[k] for k in range(3))).upper() for i in range(3)]
    return [ticks(v)[1] for v in e]


def run(write):
    ctx.prec = 192
    ctx.threads = 1
    d = dict(conditional=sweep(),optional=invisible(),joint_upper=joint())
    print(d)
    names = ("symmetric229.py","fault229.py","budget229.py","split228.py","angular229.py")
    src = {n:digest((HERE/n).read_bytes()) for n in names}
    save("symmetric229.json",encoded(dict(inputs=src,sites=SITES,unit="1e-18",**d)),write)


if __name__=="__main__":
    run(mode())
