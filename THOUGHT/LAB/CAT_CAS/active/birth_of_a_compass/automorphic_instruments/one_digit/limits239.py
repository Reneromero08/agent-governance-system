"""Two synthetic scalar populations delimit the pair and code claims.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh limits239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""


from itertools import product,combinations
from bound235 import load,pins
from common236 import feasible,overlap
from read236 import UNIT
from review238 import band
from read239 import study,parity
from peel227 import save,mode,need,encoded

SRC = ("limits239.py","read239.py","read236.py","bound236.json","bound235.json",
       "review238.py","common236.py")


def make(ax,ay,x,y,z,w):
    # Use final scalar half-widths, in ticks. Inputs below are thousandths.
    rs = load("bound235.json")["readers"]
    def boxes(v,r,f):
        c = rs[r]["x"]["high"]["ceiling"]*10**6 if f else rs[r]["y"][-1]["cap"]
        return [(i*10**9-c,i*10**9+c) for i in v]
    a = list(zip(boxes(ax,0,True),boxes(ay,0,False),strict=True))
    paid = [(j,tuple(v*10**9 for v in t)) for j,t in [(0,z),(5,w)]]
    return (a,boxes(x,1,True),boxes(y,1,False)),paid


def run(write):
    opts = load("bound236.json")["options"]
    (a,x,y),paid = make((1000,1200,1400),(0,200,0),(1000,1200,1400),(0,100,110),
                        (512,602,657),(846,835,1045))
    # Each x has a unique Alice match. Lock the actual y-to-mixed ranks.
    need(all((i==j)==feasible(overlap(x[i],a[j][0]),(-UNIT,UNIT),())
             for i,j in product(range(3),repeat=2)),"Alice")
    T = [[int(feasible(overlap(x[i],a[i][0]),overlap(y[j],a[i][1]),
                       tuple(band(opts[k],w[j]) for k,w in paid)))
          for j in range(3)] for i in range(3)]
    need(T==[[1,1,0],[0,1,1],[1,0,1]],"Cycle")
    _,maps,_ = study((a,x,y),paid,opts)
    links = sorted(i for i,v in maps.items() if (0,2) in v)
    need(links==[0,3] and parity(0)==parity(3) and
         not any(T[i][j] and T[j][i] for i,j in combinations(range(3),2)),"Pure cycle")

    base,p = make(*[(0,1,2)]*6)
    # All six links support all 36 pairs of y-to-mixed rank permutations.
    # Verify with explicit points, avoiding duplicate enumeration of every
    # possible allocation of the interchangeable Alice packets.
    for i,j,k in product(range(3),repeat=3):
        u,v = i*10**9,j*10**9
        need(all(l<=q<=h for (l,h),q in ((base[0][i][0],u),(base[0][i][1],v),
                                         (base[1][i],u),(base[2][j],v))),"Dense axes")
        for t,z in p:
            c,l,h = band(opts[t],z[k])
            need(l<=u*c+v*UNIT<=h,"Dense pilots")
    print("Fixed y-to-pilots",links,"no pair exchange. Dense rank combinations",6**3)
    save("limits239.json",encoded(dict(inputs=pins(*SRC),cycle=dict(base=(a,x,y),paid=paid,
         mask=T,ranks=[0,2],links=links),dense=dict(base=base,paid=p,combinations=6**3))),write)


if __name__=="__main__":
    run(mode())
