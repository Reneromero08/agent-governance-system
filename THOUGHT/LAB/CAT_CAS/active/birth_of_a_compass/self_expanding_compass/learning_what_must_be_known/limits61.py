"""Post-grade bounds for the unforced answers, with every unused probe exposed.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B ledger61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter
from itertools import combinations
import sys
from source61 import HERE,fetch,seal,pin,require
from oppose61 import topology,case,MENU,BUDGET


def certify(atoms,signs,ok,m,t,k,record):
    observed = (1<<m)-1
    target = ((1<<t)-1)<<m
    options = [1<<(m+t+i) for i in range(MENU)]
    rivals = {}
    for d in range(k+1):
        for sites in combinations(range(len(atoms)),d):
            value = 0
            for j in sites:
                value ^= atoms[j]
            delta = value^signs
            if delta&observed or not delta&target:
                continue
            rivals.setdefault(delta&sum(options),[sites,value])
    for policy in ("directed","next","menu"):
        run = record[policy]
        if policy=="menu":
            released = run[0] is not None
            probes = [x for x,y in run[1]]
        else:
            released = run["certified"]
            require(run["questions"][0]==observed,"prefix")
            probes = run["questions"][1:]
        mask = sum(probes)&ok
        require(all(delta&mask for delta in rivals)==bool(released),"forced answer")
    def minimum(clear):
        # Offline lower bound. The verifier knows the actual answers and erasures.
        # Only disagreements with the true target need to be excluded here.
        live = [x for x in options if clear&x]
        for delta,witness in rivals.items():
            if not delta&clear:
                return dict(blocked=witness)
        for d in range(len(live)+1):
            for selected in combinations(live,d):
                mask = sum(selected)
                if all(delta&mask for delta in rivals):
                    return dict(minimum=d,mask=mask)
        raise AssertionError("missing cover")
    return dict(available=minimum(ok),perfect=minimum(sum(options)),
                signs=signs,ok=ok,signatures=len(rivals))


def run(mode):
    data,tag = fetch("oppose61")
    gen = topology()
    cases = []
    sums = {}
    for n,m,t,k,start in [(12,9,9,4,61206050),(16,18,14,5,61206050),
                          (14,13,10,4,61512030),(17,17,12,5,61512030)]:
        stat = Counter()
        for i,record in enumerate(data["record"][str(n)]):
            seed = start+1000*n+i
            atoms,signs,ok = case(gen,n,m,t,k,seed)
            result = certify(atoms,signs,ok,m,t,k,record)
            stat["n"] += 1
            for key in ("available","perfect"):
                cost = result[key].get("minimum")
                if cost is not None:
                    stat[key] += int(cost<=BUDGET)
                    stat[key+"_no_cap"] += 1
                    stat[key+"_within_paid"] += cost*int(cost<=BUDGET)
            if not record["directed"]["certified"] or record["menu"][0] is None:
                cases.append([n,i,seed,result])
        sums[str(n)] = stat
        print(n,dict(stat))
    print("unresolved by either",cases)
    seal("limits61",dict(source=tag,code=pin(HERE/"limits61.py"),totals=sums,cases=cases),mode)


if __name__=="__main__":
    run(sys.argv[1])
