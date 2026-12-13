"""Seal all discovery results, then deploy through the inherited phase tape.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, change the language of an acquisition policy after exhaustive failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite phase-deck control experiments with a fixed public catalogue
"""
from growth import (ROOT,FOUND,SOURCE,ancestor,check,cli,decode,digest,ident,open_packet,
                    packet,resume,save)
from expand_rules import learn
from new_worlds import generate,controls
from grow_planner import Builder,WORDS,menu
from plan_inquiry import Planner
from inquiry_trial import exact,random_order
from meter_inquiry import solve

ARMS = ("active","previous","original","same_options","reset","wider","simple","random","exact")
SIMPLE = (2,(WORDS.index((0,1,-1,0)),))


def lineage(pin):
    raw = (ROOT/"lineage.json").read_bytes()
    check(digest(raw)==pin,"Not the trained lineage")
    links = decode(raw)["links"]
    parent = SOURCE
    for j,item in enumerate(links,1):
        check(item["parent"]==parent,"Broken chain")
        reader,history,patterns = resume(item["pin"],j)
        check(reader["events"][-1]["parent"]==parent,"Wrong event parent")
        parent = item["pin"]
    check(len(history)==3,"Missing attempted generation")
    return reader,history,patterns


def stream():
    for phase in (1,2,3,4):
        for j,w in enumerate(generate(phase,20000,128)):
            yield phase,"test",j,w
    for j,(kind,w) in enumerate(controls()):
        yield 0,kind,j,w


def evaluate(d,policies,patterns,seed):
    builder = Builder(d,patterns)
    logs = {k:builder.build(p) for k,p in policies.items()}
    logs["wider"] = Planner(d).build((0,1,-2,1),patterns)
    logs["random"] = random_order(d,patterns,seed)
    logs["exact"] = exact(d,patterns)
    check(set(logs)==set(ARMS),"Incomplete arms")
    return logs


def plans(write,pin):
    reader,history,patterns = lineage(pin)
    source = ancestor()[0]["weights"]
    reset = {k:learn(k,history[0],source,patterns) for k in (1,2)}
    records = []
    for phase,kind,j,w in stream():
        jgen = 1 if phase==1 else 2
        current,previous = history[jgen],history[jgen-1]
        policies = dict(active=current,previous=previous,original=history[0],
                        same_options=(current[0],previous[1]),reset=reset[jgen][0],simple=SIMPLE)
        seed = 758000000+phase*1000+j
        logs = evaluate(menu(w),policies,patterns,seed)
        records.append(dict(phase=phase,kind=kind,index=j,world=ident(vars(w)),results=logs))
    check(len(records)==len({v["world"] for v in records})==560,"Repeated device")
    data = dict(parent=pin,programs=ident(history),reset=[reset[i] for i in (1,2)],records=records)
    save("trees.holo",packet(FOUND,data),write)


def deploy(write,pin):
    batch = open_packet("trees.holo",pin,FOUND)
    _,programs,_ = lineage(batch["parent"])
    check(ident(programs)==batch["programs"],"Changed active programs")
    rows = [solve(world,entry,pin) for (_,_,_,world),entry in zip(stream(),batch["records"],strict=True)]
    save("cold.json",dict(trees=pin,rows=rows),write)


if __name__=="__main__":
    import sys
    phase = sys.argv.pop(1)
    {"plans":plans,"deploy":deploy}[phase](*cli(1))
