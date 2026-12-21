"""One decision for two indistinguishable permanent copy locations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify285.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 attribute a second component with unresolved wiring
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: binary decision on signed synthetic coefficient paths
"""
from collections import Counter
from itertools import permutations
from pathlib import Path
import json

from bound285 import archive, matching, check, pin, save
from verify283 import contrasts, bench_packet, read_slot, conflict, TICK, ERROR

ORDER = (3,4,1,6,5,2,0)
COPIES = list(permutations(range(7),2))


def graph(left,right):
    return tuple(sum(1<<j for j,y in enumerate(right) if not conflict(x,y)) for x in left)


def twin_scores(main,records,program):
    # Copy the entire stream after routing. The rival interchanges just
    # these two routes and reverses which wire is faulty, for every trial.
    tape = [records[k] for k in ORDER]
    before = tuple(tape)
    decoded = {z:read_slot(z,program) for z in tape}
    g = graph(main,[decoded[t] for t in tape])
    out = []
    for a,b in COPIES:
        alt = list(before)
        alt[a],alt[b] = alt[b],alt[a]
        alt[a] = alt[b]
        tape[b] = tape[a]
        try:
            check(alt==tape,"fault locations distinguishable")
            # Update column b by copying column a. Verify against the
            # raw records on a representative copy in every presentation.
            h = tuple((r & ~(1<<b)) | (((r>>a)&1)<<b) for r in g)
            if (a,b)==COPIES[0]:
                check(graph(main,[decoded[z] for z in tape])==h,"column replacement")
            out.append(matching(h))
        finally:
            tape[b] = before[b]
            check(tuple(tape)==before,"restore")
    return out,sum((z>>i)&1 for i,z in enumerate(g))


def run():
    bank,_ = archive()
    check(6*ERROR*10000==6*TICK,"error")
    plan = json.loads(Path("access283.json").read_bytes())["design"]["answer"]
    programs = [contrasts(s,z) for s,z in zip(plan["tags"],plan["contrasts"],strict=True)]
    check(programs[0][0]==programs[1][0],"scale")
    dist = [Counter(),Counter()]
    per = [Counter() for _ in COPIES]
    groups = Counter()
    bad = []
    for trial,(i,j) in enumerate(permutations(range(76),2)):
        main,clean,inj = [],[],[]
        for k in range(7):
            a,b,c = bench_packet(100*sum(bank[i][k]),sum(bank[j][k])-sum(bank[i][k]),
                                 plan["sequence"],plan["monitor"],k,trial)
            main.append(read_slot(a,programs[0]))
            clean.append(tuple(b))
            inj.append(tuple(c))
        genuine,ordered = twin_scores(main,clean,programs[1])
        injected,_ = twin_scores(main,inj,programs[1])
        groups["positional_false_alarms_before_copy"] += ordered<6
        groups["shared_contamination_identical"] += 1  # bench_packet checks this
        dist[0].update(genuine)
        dist[1].update(injected)
        both = True
        for z,(good,local) in enumerate(zip(genuine,injected,strict=True)):
            per[z]["genuine"] += good>=6
            per[z]["injection"] += local<6
            if not good>=6>local:
                both = False
                bad.append((i,j,*COPIES[z],good,local))
        groups["all_copies_correct"] += both
        groups["first12" if max(i,j)<12 else "last64" if min(i,j)>=12 else "cross"] += both
    return dict(inputs={k:pin(k) for k in ("verify285.py","shared285.json","bound285.py","verify283.py")},
                order=ORDER,groups=dict(groups),hist=[dict(h) for h in dist],
                copies=[(pair,dict(h)) for pair,h in zip(COPIES,per,strict=True)],failures=bad)


if __name__=="__main__":
    d = run()
    print(d["groups"],d["hist"],len(d["failures"]))
    save("score285.json",d)
