"""Lock both reader transcripts, mask tables and forecasts at two further primes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh blind235.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 orient a Gaussian catalogue from two individually balanced prime pairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed differences of two Gaussian prime pairs under independent row order
OFF-FRAME: calibrates a relative sign from measured magnitudes on a supplied branch
"""

from bound235 import load,pins
from blind233 import read_bob
from read235 import first,picard_bit,compare,primary
from peel227 import HERE,lock,digest,encoded,need,mode,save

SRC = ("panel235.py","bound235.py","read235.py","blind235.py","JOINT_PLAN235.md",
       "bound235.json","blind234.py","instrument233.json","blind233.py","peel227.py")


def frames(group):
    for s in (1,-1):
        yield [group[0],[[r[i^(s<0)] for i in range(8)] for r in group[1]]]


def trial(group,readers,stress):
    return [compare(frame,readers,stress) for frame in frames(group)]


def small(group,readers,stress):
    vals = [[first(r,d,stress) for r in tab] for d,tab in zip(readers,group,strict=True)]
    t = sum(v[0][1] for v in vals)
    x,y = [[u for u,c in v] for v in vals]
    return [primary(x,[s*w for w in y],t) for s in (1,-1)]


def waves(group,readers,stress):
    # Each table is local. Bits are indexed by local masks, not level IDs.
    out = []
    for j,(d,tab) in enumerate(zip(readers,group,strict=True)):
        obs = [first(row,d,stress)[0] for row in tab]
        need(len(obs)==12,"Wave size")
        forecast = []
        for s in ((1,) if j==0 else (1,-1)):
            forecast.append("".join("0+-"[picard_bit([s*u for i,u in enumerate(obs) if mask>>i&1])]
                                    for mask in range(1,4096)))
        out.append(dict(values=obs,by_mask=forecast))
    return out


def run(write):
    src = {k:digest(lock(k)) for k in SRC}
    src.update(pins("panel235.json"))
    panel,b = load("panel235.json"),load("bound235.json")
    need(all(src[f]==v for f,v in panel["inputs"].items() if f in src),"Plan modified")
    readers = b["readers"]
    results = {}
    for case,stress in (("clean",False),("pressure",True)):
        r = {k:[trial(g,readers,stress) for g in panel[k]] for k in ("triple","fault","twins")}
        r["retry"] = trial(panel["retry"],readers,stress)
        r["picard"] = waves(panel["picard"],readers,stress)
        r["sample"] = [small(g,readers,stress) for g in panel["sample"]]
        results[case] = r
    transfer = []
    for s in (1,-1):
        lines = []
        for row in panel["transfer"]:
            log = {(1000,m*s):z for m,z in zip(panel["transfer_sites"],row,strict=True)}
            lines.append([read_bob(log,d) for d in load("instrument233.json")["bob"][6:]])
        transfer.append(lines)
    record = encoded(dict(inputs=src,results=results,transfer=transfer))
    save("blind235.json",record,write)
    print("Forecast seal",digest(record))


if __name__=="__main__":
    run(mode())
