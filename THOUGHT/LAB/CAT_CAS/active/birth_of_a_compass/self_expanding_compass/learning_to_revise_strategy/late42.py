"""Post-score replay of Neon's later Wave 29C, with no adjustment to either rule.

FRAME: calibration
CONSTRUCTION INPUTS: the peer's published parameters and inherited solver
VERIFICATION INPUTS: exact agreement with the original book costs, sealed comparison, bag identities
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, detect and repair a limitation of an inherited learning rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
import json
import sys
from collections import Counter
from hashlib import sha256
from bench42 import HERE, TEST, PRIMARY, books, require, interval
from trust40 import PEER
from run import TRANSFER

MODULE = "compass_reader41_sparse_lock_probe_priced"
HASH = "028416469ea92dbb8bb73faab0266e2fcf6d9d9e3e5ba0b1c468cf53bbe5be78"


def later(code,rule):
    raw = (HERE/"transfer42.holo").read_bytes()
    require(sha256(raw).hexdigest()==TRANSFER,"transfer")
    require(sha256((PEER/(MODULE+".py")).read_bytes()).hexdigest()==HASH,"Wave 29C")
    sys.path.insert(1,str(PEER))
    from compass_reader41_sparse_lock_probe_priced import run_sparse_lock_probe_q8, run_join_trigger
    bags = json.loads(raw)["geometry"]["coordinates"]["bags"]
    totals,rows = {},[]
    for j,bag in enumerate(bags):
        combined = Counter()
        for k,_,b in books(TEST+10*j,code,rule):
            old = bag[k]["cost"]
            require(run_join_trigger(b)==old["join"] and
                    all(sum(r[2][a] for r in b)==old[str(a)] for a in (16,17)),"different book")
            z = run_sparse_lock_probe_q8(b,7)
            counts = Counter(locks=z["locks"],tested=z["total_lags_examined"],
                             wave=z["priced"],raw=z["unpriced"],learn=old["learn"],
                             join=old["join"],parent=old["parent"])
            totals.setdefault(k,Counter()).update(counts)
            if k in PRIMARY:
                combined.update(counts)
        rows.append(combined)
    primary = sum(rows,Counter())
    return dict(families=totals,combined=primary,
                saving=interval(rows,("join",),"wave"),source=HASH,transfer=TRANSFER)


if __name__=="__main__":
    from memory42 import parent
    print(json.dumps(later(*parent()[:2]),sort_keys=True))
