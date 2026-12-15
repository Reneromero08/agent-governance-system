"""Turn each leave-one-out warning into an actual pilot and a fresh adverse transcript.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh hold257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from menu257 import learn,features,splits,reach,load,check,pilots,PRIMES,N
from bank257 import point,NOISE
from grade257 import attack_basis,ARM,Instrument,score,LIMIT
from peel227 import mode,need,encoded,digest,lock,save

SOURCE = ("menu257.py","menu257.json","pilot257.json","sealed257.json",
          "settle257.json","grade257.py","cube254.py")


def run():
    sched = load("menu257.json")
    check(sched["inputs"])
    plan = sched["schedule"]
    data = load("settle257.json")["rows"]
    clean = load("pilot257.json")["tapes"]
    fresh = load("sealed257.json")["fresh"]
    by_setting = {4:clean,5:fresh["5"],6:fresh["6"]}
    z = {(i,k):features(y) for i,k,y in pilots()}
    tests = splits(plan["bounds"])
    result = {}
    for name in ("0.2","0.3"):
        entry = plan["plans"][name]
        labels = list(map(tuple,entry["assigned"]))
        cases = []
        for v in entry["hold"]:
            if v["status"]!="risk":
                continue
            i = v["id"]
            tree = learn(((1<<76)-1)^(1<<i),labels,tests)
            # Exhibit an actual prior pilot and a legal fresh error.
            witness = None
            for (j,k),x in z.items():
                if i!=j:
                    continue
                s,b = reach(tree,[(u,u) for u in x]).pop()
                for p in PRIMES:
                    cost = data[i]["cost"][str(p)][str(s)]
                    if b>=cost["lower"]:
                        continue
                    tape = by_setting[s][i]
                    attack = tape
                    direction = "clean"
                    if cost["clean"]["state"]!="miss":
                        h = cost["lower"]-1
                        w = cost["tests"][str(h)]["witness"]
                        direction = w["direction"]
                        arm = attack_basis(Instrument(tape,p,s))[ARM.index(direction)]
                        eps = F(NOISE*w["sign"],2**h)
                        attack = [u+eps*d for u,d in zip(tape,arm,strict=True)]
                        need(h>=b and max(abs(d) for d in arm)<=1,"Budget")
                    answer = point([u-attack[0] for u in attack],p,s)
                    judged = score(answer,data[i]["truth"][str(p)])
                    need(judged["best"]>LIMIT,"No failure")
                    witness = dict(level=i,pilot=k,arm=direction,prime=p,setting=s,depth=b,
                                   answer=answer,minimum_error=judged["best"])
                    break
                if witness:
                    break
            need(witness is not None,"Only a possible miss")
            cases.append(witness)
        result[name] = cases
    observed = Counter()
    for t in sched["records"]:
        observed[t["key"]] += N*t["guard"][1]
    need(max(observed.values())<=plan["conservative"],"Cost bound")
    return dict(witnesses=result,observed=dict(observed))


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    src["hold257.py"] = digest(Path(__file__).read_bytes())
    r = run()
    print([len(v) for v in r["witnesses"].values()],r["observed"])
    save("hold257.json",encoded(dict(inputs=src,**r)),write)
