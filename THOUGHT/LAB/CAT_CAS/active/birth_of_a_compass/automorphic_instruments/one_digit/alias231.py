"""Check explicit full-product collisions and a height obstruction uniform in the angular index.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh alias231.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover three Gaussian weights with an uncertain sample position
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fractional clock errors and angular channels in the Gaussian gas
OFF-FRAME: estimates real weights of a supplied Hecke branch from measured magnitudes
"""


from fractions import Fraction as Q
from flint import arb,ctx

from budget229 import representatives,up,H,UNIT
from drift231 import points,column,PARTS
from peel227 import HERE,digest,encoded,mode,need,save


# Ordered as representatives(24)[3:]. All more distant coefficients vanish
# but their factors stay present. The second world reverses these signs.
CASES = {
    "scale": (1500,(1,1,1,1),("-1.93","1.93","1.93","0"),
              ("-1.932968301232","1.910775533802","1.990808118716","0.009945894319"),
              "+++--++++-+++----+--+++--+---+----------+--+-----+--++-+++--+-----++++++----+++----+-+-++++-+---++-+-++++-++-++-++-+++--+----++-+"),
    "jitter": (650,(1,-1,-1,1),("1.93","-1.93","1.93","0"),
               ("1.931290219433","-1.934969301031","1.991502162622","0.009849708220"),
               "+++---+---+++----+--+-+--+---++-+-+-----+--+-----+--++------+-----++++++-+++-+++--+--+-++++-+----+++--++--++-++-++-+++-++----+--+"),
    "scale_zero": (5000,(1,1,1,1),("-1.9","1.9","1.9","0"),
                   ("-1.90692934","1.89244396","1.97047784","0.000890016849"),""),
    "jitter_zero": (2000,(1,-1,-1,1),("1.9","-1.9","1.9","0"),
                    ("1.90274740","-1.89158098","1.97118247","-0.0000849867526"),""),
}


def response(spec,sign):
    ppb,pattern,first,second,flags = spec
    nominal,k = points("four")
    sites = [(n,t*(1+arb(e*sign*ppb)/PARTS)) for (n,t),e in zip(nominal,pattern,strict=True)]
    vals = first if sign==1 else second
    need(all(abs(Q(x))<=2 for x in vals[:k]),"Coefficient")
    costs = [arb(vals[-1]) for _ in sites]
    pts = representatives(H)
    need(pts[:len(representatives(24))]==representatives(24),"Order")
    need(not flags or (len(flags)==len(representatives(24))-k and set(flags)=={"+","-"}),"Signs")
    for j,p in enumerate(pts):
        x = arb(vals[j]) if j<k else 0
        if k<=j<k+len(flags):
            x = 2*sign*(1 if flags[j-k]=="+" else -1)
        for i,z in enumerate(column(p,sites)):
            costs[i] -= abs(1-x*z+z*z).log()
    # All remaining weights are zero. Shell m has <=2m factors,
    # each omitted log is bounded by m^-12/(1-m^-12).
    tail = 1/(5*arb(H)**10*(1-arb(H+1)**-12))
    return [v+arb(0,tail) for v in costs]


def compare(spec):
    first,second = (response(spec,s) for s in (1,-1))
    # Provide actual reproducible reports, rounded at the log midpoint.
    mid = [int((((a+b)*UNIT/2).mid()+arb(1)/2).floor().unique_fmpz())
           for a,b in zip(first,second,strict=True)]
    errors = [[up(abs((v-arb(q)/UNIT).exp()-1)) for v,q in zip(y,mid,strict=True)]
              for y in (first,second)]
    gap = abs(Q(spec[2][2])-Q(spec[3][2]))*UNIT
    need(gap.denominator==1 and gap>6*UNIT//100 and max(map(max,errors))<UNIT//100000,"No collision")
    return dict(ppb=spec[0],b_gap=int(gap),log_midpoints=mid,errors=errors)


def short():
    # Swap weights +/- .03005 on 2+i and 2-i. Any angular index is allowed.
    # Integrate the mixed derivative over width 2c and height 2|t|.
    r = arb(1)/125
    w = arb(5).log()/2
    c = arb(601)/20000
    t = arb(1)/40
    mixed = w*r*(1+r*r)/(1-r)**4
    gap = 4*c*t*mixed
    rel = (gap/2).exp()-1
    need(rel<arb(1)/100000,"Uniform height condition")
    return dict(mixed=up(mixed),log_span=up(gap),relative=up(rel),separation=601*UNIT//10000)


def run(write):
    ctx.prec,ctx.threads = 192,1
    src = {f:digest((HERE/f).read_bytes()) for f in
           ("alias231.py","drift231.py","budget229.py","clocks230.py","angular229.py","peel227.py")}
    results = {key:compare(spec) for key,spec in CASES.items()}
    wall = short()
    print(wall)
    for key,v in results.items():
        print(key,v["b_gap"],max(map(max,v["errors"])))
    save("alias231.json",encoded(dict(inputs=src,unit=UNIT,short=wall,collisions=results)),write)


if __name__=="__main__":
    run(mode())
