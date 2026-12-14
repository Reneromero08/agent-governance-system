"""Verify the sealed families and policies including all uncompleted searches.

FRAME: readout
OFF-FRAME: independent evaluation of frozen minimum cost claims
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, model the work of repairing expensive measurements and reuse the model on unfamiliar geometry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary sensor recipes and software network transfer
"""
from collections import Counter
from hashlib import sha256
import json
import sys

from search import check,ROOT
from panels import instances,system
from independent import audit


def sha(raw):
    return sha256(raw).hexdigest()


def main(mode,pin):
    raw = (ROOT/"proposals.holo").read_bytes()
    check(mode in ("check","record") and sha(raw)==pin,"Changed input")
    data = json.loads(raw)["geometry"]["coordinates"]
    check(data["sources"]=={name:sha((ROOT/name).read_bytes())
          for name in ("panels.py","transfer.py")},"Transfer changed")
    limit = data["limit"]
    groups = {}
    outcomes = []
    policies = ["learned","translate","tabulate","coin","split","sparse"]
    for i,(task,entry) in enumerate(zip(instances(),data["rows"],strict=True)):
        x = system(i,task)
        check(sha(json.dumps(x,sort_keys=True,separators=(",",":"),
                             allow_nan=False).encode("ascii"))==entry["source"],"New inputs")
        optimum = audit(task,x,entry)
        # The generator records a different seed parity for each regime,
        # including overlapping ranks at the smallest size.
        label = task[0] if task[0]!="random" else ("low_rank" if task[3]%2 else "low_nullity")
        book = groups.setdefault(label,Counter())
        start = entry["initial"].bit_count()
        bill = entry["prices"]
        best = min(range(2),key=bill.__getitem__)
        selected = best if bill[best]<=limit else None
        check(entry["choice"]==selected,"Wrong strategy")
        st = entry["strategies"]
        check(st["learned"]==([0,None] if selected is None else
              st[["translate","tabulate"][selected]]),"Wrong output")
        check(st["coin"]==st[["translate","tabulate"][entry["coin"]]],"Coin discrepancy")
        for j,tag in enumerate(("translate","tabulate")):
            cost,mask = st[tag]
            check(cost==min(bill[j],limit) and bool(mask)==(bill[j]<=limit),"Wrong price")
        check(st["split"][0]==sum(min(z,limit//2) for z in bill)
              and bool(st["split"][1])==(min(bill)<=limit//2),"Split discrepancy")
        book.update(tasks=1,initial=start,minimum=optimum,already_minimal=int(start==optimum),
                    forecasts=2,complete_forecasts=sum(t<=limit for t in bill))
        book.update([("neither" if selected is None else ("choose_translate","choose_tabulate")[selected])])
        for policy in policies:
            cost,mask = st[policy]
            check(0<=cost<=limit,"Excess visits")
            book[policy+"_visits"] += cost
            book[policy+"_complete"] += int(mask is not None)
            book[policy+"_paid"] += start if mask is None else mask.bit_count()
        outcomes.append([label,task[1],task[2],start,optimum,selected])
    total = Counter()
    for name,counts in groups.items():
        total.update(counts)
        print(name,counts["tasks"],counts["initial"],counts["minimum"],
              [(p,counts[p+"_complete"],counts[p+"_paid"]) for p in policies])
    print(dict(total))
    result = (json.dumps(dict(input=pin,total=dict(total),groups=groups,rows=outcomes),
                         sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"scores.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(result)
    check(path.read_bytes()==result,"Audit changed")
    print(sha(result))


if __name__=="__main__":
    main(*sys.argv[1:])
