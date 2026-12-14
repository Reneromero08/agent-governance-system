"""Seal public decisions by position. Preserve opaque tokens only in the suite.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an affordable question and certify it despite missing calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: independent finite calibration tasks plus a separate experimenter-supplied masking model
"""
from pathlib import Path
import sys

from plan import public, translate

HERE = Path(__file__).resolve().parent
LAB = HERE.parents[4]
sys.path[:0] = [str(HERE.parent/"learning_the_hidden_sources"),
                str(HERE.parents[1]/"neon_compass_aids/blind_bridge_suite")]
import suite
from apparatus import check, digest, parcel, open_record
from ledger import pack,ident

SUITE = "ae9b16eb25596a1c8a76cf3f279b7ae08137d72f5c9bc65fffe0a1f67af00437"
PREVIOUS = "1ccf347e6379409554f8d0823eeb14565bc11328fcc0012a71e5a4b31b9e7f22"


def avoid_labels(pub):
    return {k:pub[k] for k in ("probes","public_models","gain_unknown","budget","tol","active_triple")
            if k in pub}


def save(mode,body,name,kind):
    check(mode in ('record','check'),'Use check or record')
    raw = parcel(kind,body,"preserve_calibration")
    path = HERE/name
    if mode=='record' and not path.exists():
        with path.open("xb") as handle:
            handle.write(raw)
    check(raw==path.read_bytes() and open_record(raw,digest(raw),kind)==body,'Changed packet')
    print(name,digest(raw),len(raw))


def seal(mode):
    check(digest(Path(suite.__file__).read_bytes())==SUITE and
          digest((HERE.parent/"distinguishing_the_wall/decision_span.py").read_bytes())==PREVIOUS,
          'Changed interface')
    pubs = [avoid_labels(suite.public_view(t)) for t in suite.build_all_tasks()]
    table = []
    for pub in pubs:
        rows,target,tol = translate(pub)
        answer = public(rows,target,tol,pub['budget'])
        table.append(dict(rows=ident([[str(x) for x in r] for r in rows]),
                          target=target,picks=list(answer),budget=pub["budget"]))
    data = dict(cases=table,suite=SUITE,ancestor=PREVIOUS,files={
        k:digest((HERE/k).read_bytes()) for k in ("METHOD.md","plan.py","seal.py")})
    save(mode,data,"picks.holo","compass.public_picks.v1")
    return table


if __name__=="__main__":
    seal(*sys.argv[1:])
