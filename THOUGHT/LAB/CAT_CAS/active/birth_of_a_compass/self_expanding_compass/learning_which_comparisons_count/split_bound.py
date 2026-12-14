"""Post-score diagnostic on the sealed traces. Compare a common interruption time with a free oracle.

FRAME: readout
OFF-FRAME: independent evaluation of previously frozen search decisions
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn what makes a partial search informative and use that model to change the search order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite search orders in a binary measurement language
"""
from collections import Counter,defaultdict
import json
import sys

from inspect_transfer import ROOT,load,check
from banks import PRIMARY,tasks


def best(intervals):
    # Each pair [a,b] is the last time the shuffle still wins and
    # the first time the learned order wins, after the common prefix.
    # Score at every integer cut via the exact change points.
    changes = Counter()
    for a,b in intervals:
        if b<=a+1:
            changes[0] += 1
        else:
            if a>=0:
                changes[0] += 1
                changes[a+1] -= 1
            if b<=65536:
                changes[b] += 1
    score = 0
    peak = (0,0)
    for time,delta in sorted(changes.items()):
        score += delta
        if score>peak[0]:
            peak = (score,time)
    return list(peak)


def diagnostic():
    records = json.loads((ROOT/"results.json").read_bytes())
    groups = defaultdict(list)
    alternatives = Counter()
    half = automatic = same = 0
    for c,pin in enumerate(records["inputs"]):
        data = load(ROOT/f"answers{c}.holo",pin)
        for (group,instance),row in zip(tasks(c),data["rows"],strict=True):
            r = row["arms"]
            if group in ("early","late"):
                for label in ("learned","parent","shuffle"):
                    alternatives[(label,c,instance)] += int(bool(r[label]["mask"]))
            if group not in PRIMARY:
                continue
            if not row["state"]:
                check(r["parent"]["mask"],"Unexpected primary fallback")
                automatic += 1
                continue
            prefix = row["state"]["prefix"]
            remaining = 65536-prefix
            a,b = r["shuffle"],r["learned"]
            last = 65536-a["visits"] if a["mask"] else -1
            first = b["visits"]-prefix if b["mask"] else 65537
            groups[len(row["responses"])].append((last,first))
            half += int(last>=remaining//2 or first<=remaining//2)
            same += int(bool(a["mask"]) and bool(b["mask"]))
    all_rows = sum(groups.values(),[])
    solved,time = best(all_rows)
    left = sum(b<=65536 for a,b in all_rows)
    right = sum(a>=0 for a,b in all_rows)
    check(solved==sum(time<=a or time>=b for a,b in all_rows),"Sweep error")
    check(automatic+left==129 and automatic+right==127 and len(all_rows)==179,"Changed result")
    return dict(common=automatic,both=same+automatic,only_learned=left-same,
                only_shuffle=right-same,union=automatic+left+right-same,
                half=automatic+half,one_time=automatic+solved,visits=time,
                per_width=automatic+sum(best(v)[0] for v in groups.values()),widths=len(groups),
                solved_both_orders={label:sum(k[0]==label and v==2 for k,v in alternatives.items())
                                    for label in ("learned","parent","shuffle")})


if __name__=="__main__":
    check(sys.argv[1:] in (["record"],["check"]),"Invalid command")
    out = diagnostic()
    print(out)
    raw = (json.dumps(out,sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"split.json"
    if sys.argv[1]=="record" and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Diagnostic changed")
