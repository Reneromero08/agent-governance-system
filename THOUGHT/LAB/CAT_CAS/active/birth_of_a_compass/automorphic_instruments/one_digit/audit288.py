"""Direct episode replay from a sealed table, with a pairwise sign-mask audit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit288.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict conditional rival partitions for measurement choice
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: active interval readout on synthetic mixtures
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
import json

from design282 import check,save,pin


def read(name):
    return json.loads(Path(name+".json").read_bytes())


def run():
    seal,report = read("sealed288"),read("events288")
    check(pin("sealed288.json")==report["seal"],"joins")
    keys = list(map(tuple,seal["pairs"]))
    models = {m:dict(zip(keys,rows,strict=True)) for m,rows in seal["predictions"].items()}
    observed = dict(zip(keys,report["replies"],strict=True))
    events = {(e["primary"],e["opening"],e["letter"]):e for e in report["events"]}
    check(len(events)==len(report["events"]),"overlap")
    audits = {}
    for panel,offset,n in zip(sorted(report["panels"]),[38,47],[9,10],strict=True):
        ref = report["panels"][panel]
        first,last = range(offset,offset+n),range(offset+19,offset+19+n)
        rivals,sole,nonzero,flags = Counter(),Counter(),Counter(),Counter()
        examples = {}
        for a in (*first,*last):
            others = last if a in first else first
            truth = {b:observed[a,b] for b in others}
            for b,c in combinations(others,2):
                s = models["sign"][a,b]==models["sign"][a,c]
                t = truth[b]==truth[c]
                status = ("gained" if s else "lost") if s!=t else ("tie" if t else "split")
                flags[status] += 1
                if s!=t:
                    examples.setdefault(status,[a,b,c,models["sign"][a,b],models["sign"][a,c],truth[b],truth[c]])
            for k in range(6):
                for b in others:
                    block = [c for c in others if truth[c][k]==truth[b][k]]
                    ev = events[a,k,truth[b][k]]
                    check(block==ev["block"],"opening")
                    nonzero["episodes"] += 1
                    nonzero["first"] += len(block)-1
                    for name in [*models,"fixed","oracle"]:
                        if name=="fixed":
                            j = ref["fixed"][k]
                        else:
                            forecast = truth if name=="oracle" else {c:models[name][a,c] for c in block}
                            j = min((sum((forecast[c][u]==forecast[d][u]) for c,d in combinations(block,2)),u)
                                    for u in range(6) if u!=k)[1]
                            check(j==ev["choices"][name],"choice")
                        final = [c for c in block if truth[c][j]==truth[b][j]]
                        check(b in final,"self")
                        if name=="learner":
                            check(final in ev["final"],"reconstruction")
                        sole[name] += len(final)==1
                        rivals[name] += len(final)-1
        check(dict(rivals)==ref["losses"] and all(ref[k]==v for k,v in nonzero.items()),"score")
        check(all(sole[k]==v for k,v in ref["exact_ids"].items()),"singletons")
        check(all(flags[k]==ref["masks"][k] for k in ["gained","lost"]),"mask")
        audits[panel] = dict(status=flags,examples=examples,identifications=sole)
        print(panel,flags,sole,examples)
    save("audit288.json",audits)


if __name__=="__main__":
    run()
