"""Compare actual exposure choices and add the previously isolated cross-block edges.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh review239.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an association code to higher Picard wave levels
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bind split-prime contrasts from reconstructed Gaussian lifts
OFF-FRAME: tests a supplied instrument and supplied angular readings
"""

from fractions import Fraction as Q
from itertools import combinations
from graph239 import index,report,old
from read239 import rivals,CODE
from binding239 import alternatives
from bound235 import load,pins
from peel227 import need,encoded,save,mode

SRC = ("review239.py","pilot238.json","grade238.json","review238.json","colour238.json",
       "graph239.py","binding239.py","mix239.json","graph239.json","read239.py")


def exposure():
    data = load("grade238.json")
    pilot = load("pilot238.json")["calls"]
    exposed = {(k,i,j) for k,i,j,u in load("review238.json")["real"] if u}
    differences = []
    for k in ("balanced","faint"):
        q = data["outcomes"][k]["nominal"]
        for i,(h,v) in enumerate(zip(pilot[k]["nominal"],q,strict=True)):
            if "menu" not in h:
                continue
            def pick(rule):
                j = h[rule]
                t = h["menu"].index(j)
                a,b,c,d = map(Q,h["tails"][t])
                return dict(probe=j,decisive=v["wins"][t],clean_min=str(min(a,b)),
                            clean_max=str(max(a,b)),reply_min=str(min(c,d)),pruned=(k,i,j) in exposed)
            r,s = pick("clean"),pick("reply")
            if r["decisive"]!=s["decisive"]:
                differences.append(dict(group=k,case=i,clean=r,reply=s))
    return differences


def combined(k):
    g = load("graph239.json")["results"][k]
    fresh = set()
    for d in g["local"].values():
        fresh.update((u,v) for u,v,_ in d["witnesses"])
    extra = {tuple(sorted((index(u),index(v)))) for r in load("mix239.json")["detail"][k].values()
             for u,v in rivals(alternatives(r))}
    ans = {}
    for name,edges in (("mixed",extra),("new",fresh|extra),("with_old",fresh|extra|old(k))):
        r = report(edges,36)
        need(all(tuple(sorted(p)) in edges for p in combinations(r["clique"],2)),"Clique")
        r["frozen_bad"] = sum(CODE[u//6]==CODE[v//6] for u,v in edges)
        ans[name] = r
        print(k,name,r["edges"],len(r["loops"]),len(r["clique"]),r["simple_chi"])
    return ans


def run(write):
    changes = exposure()
    print([(d["group"],d["case"],d["reply"]["probe"],d["reply"]["pruned"]) for d in changes])
    save("review239.json",encoded(dict(inputs=pins(*SRC),changes=changes,
         graphs={k:combined(k) for k in ("nominal","stress")})),write)


if __name__=="__main__":
    run(mode())
