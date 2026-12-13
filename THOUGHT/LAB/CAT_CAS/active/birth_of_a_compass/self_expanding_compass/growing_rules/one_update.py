"""Evaluate one genuine promotion followed by a verified decision to keep it.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from collections import Counter
from functools import lru_cache
import sys

from growth import ROOT,FOUND,ancestor,check,cli,decode,digest,ident,open_packet,packet,resume,save
from expand_rules import learn
from tree_study import SIMPLE,stream,evaluate,solve,menu
from verify_growth import verify,summarize,regress

CHILD = "2b82206714284d9a773d96e9a6492da1e378fac75476cafac18e9476ec049c89"
STAY = "59af6007b9a726a5764b61f5690ab217e20a8c3f18ba65333d77db68926259c9"


def envelope():
    return dict(child=CHILD,stay=STAY,sources=[digest((ROOT/x).read_bytes())
                                        for x in ("one_update.py","ONE_UPDATE.md")])


@lru_cache(None)
def reader():
    child,programs,patterns = resume(CHILD,1)
    raw = (ROOT/"rejection2.json").read_bytes()
    check(digest(raw)==STAY,"Wrong attempted update")
    stayed,log = learn(2,programs[-1],child["weights"],patterns)
    expected = dict(stage=2,parent=CHILD,before=ident(child["weights"]),
                    attempt=log,output=ident(stayed))
    check(ident(decode(raw))==ident(expected) and stayed==programs[-1] and
          not log["admit"] and log["start"]["solved"]==log["start"]["n"]==24,
          "Changed no-edit decision")
    return child,programs,patterns


def options(phase,programs,reset):
    first,selected = programs
    previous = first if phase==1 else selected
    return dict(active=selected,previous=previous,original=first,simple=SIMPLE,
                same_options=(selected[0],previous[1]),reset=reset[0 if phase==1 else 1][0])


def plans(write):
    _,programs,patterns = reader()
    source = ancestor()[0]["weights"]
    reset = [learn(k,programs[0],source,patterns) for k in (1,2)]
    records = []
    for phase,kind,j,w in stream():
        policies = options(phase,programs,reset)
        logs = evaluate(menu(w),policies,patterns,758000000+phase*1000+j)
        records.append(dict(phase=phase,kind=kind,index=j,world=ident(vars(w)),results=logs))
    check(len(records)==len({v["world"] for v in records})==560,"Repeated device")
    data = dict(parent=envelope(),programs=ident(programs),reset=reset,records=records)
    save("trees.holo",packet(FOUND,data),write)


def read_all(pin):
    child,programs,patterns = reader()
    batch = open_packet("trees.holo",pin,FOUND)
    check(envelope()==batch["parent"] and ident(programs)==batch["programs"],"Changed inputs")
    return child,programs,patterns,batch


def cold(write,pin):
    _,_,_,batch = read_all(pin)
    uses = [solve(w,item,pin) for (_,_,_,w),item in zip(stream(),batch["records"],strict=True)]
    save("cold.json",dict(trees=pin,rows=uses),write)


def audit(write,pin,cold_pin):
    child,programs,patterns,data = read_all(pin)
    raw = (ROOT/"cold.json").read_bytes()
    check(digest(raw)==cold_pin and decode(raw)["trees"]==pin,"Wrong cold run")
    panels = {k:[] for k in range(1,5)}
    controls = Counter()
    for (k,kind,i,w),row,receipts in zip(stream(),data["records"],decode(raw)["rows"],strict=True):
        check(row["world"]==ident(vars(w)) and (k,kind,i)==(row["phase"],row["kind"],row["index"]),
              "Wrong challenge")
        expected = options(k,programs,data["reset"])
        prices,ceiling = verify(w,kind,row,receipts,pin,expected,patterns)
        if k:
            panels[k].append((row,receipts,prices,ceiling))
        else:
            controls[kind] += 1
    check(controls==dict(impossible=16,familiar=16,silent=16),"Wrong controls")
    summaries = [summarize(panels[k],k) for k in range(1,5)]
    retained = regress(dict(ancestor()[0],weights=child["weights"]))
    scores = dict(programs=programs,parents=envelope(),trees=pin,cold=cold_pin,retention=retained,
                  results=summaries,controls=dict(controls),promotions=1,
                  passed=all(x["threshold"] for x in summaries[:2]))
    save("scores.json",scores,write)


if __name__=="__main__":
    phase = sys.argv.pop(1)
    fn,arity = {"plans":(plans,0),"deploy":(cold,1),"audit":(audit,2)}[phase]
    fn(*cli(arity))
