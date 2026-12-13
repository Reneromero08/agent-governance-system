"""Perturb only address multiplicity after scoring and reuse unchanged sealed trees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer when to commit or defer a second question from a joint obstruction
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed public software catalogues and active programs in restored phase memory
"""
from collections import Counter
from dataclasses import replace
from itertools import islice

from run import FILES
from routing import (PLACE,TREES,Builder,check,cli,decode,digest,dispatch,ident,load,
                     menu,previous,restart,save)
from use_route import stream
from plan_inquiry import measures


def unique(d):
    # Group by equal-cost partitions, including reversed signs. This
    # quotient is used only by the decision about which planner to run.
    seen = {}
    for q in d.questions:
        names = {}
        part = tuple(names.setdefault(x,len(names)) for x in q[3])
        seen.setdefault((part,q[2]),q)
    return replace(d,questions=tuple(seen.values()))


def decisions(d,guard,patterns):
    b = Builder(d,patterns)
    opts = b.options(b.live,2,2)
    single,joint = [min(a for action,(a,_,_),price in opts if len(action)==n) for n in (1,2)]
    choice,_ = dispatch(b,guard)
    check(choice==int(2*joint>=3*single),"Misread learned comparison")
    _,same,agree = measures(d.roles,b.live)
    exact_pair = int(any(len(a)==2 and b-c==same-agree for a,(_,b,c),_ in opts))
    return b,choice,exact_pair


def run(write):
    for name,sha in FILES.items():
        check(digest((PLACE/name).read_bytes())==sha,"Changed "+name)
    sealed = load("trees.holo",TREES,FILES["trees.holo"])
    reports = decode((PLACE/"cold.json").read_bytes())["deployments"]
    _,guard = restart(sealed["parent"])
    _,archive,patterns = previous()
    counts = [Counter(),Counter()]
    rows = []
    for j,(level,i,kind,w) in enumerate(islice(stream(),256)):
        row = sealed["rows"][j]
        check(ident(vars(w))==row["world"] and level<2 and kind=="test","Drifting test")
        # Append an exact copy of public address zero. Nothing is sampled or fit.
        more = replace(w,decks=w.decks+w.decks[:1],prices=w.prices+w.prices[:1])
        d,extra = menu(w),menu(more)
        check(extra.questions[:-1]==d.questions and
              extra.questions[-1][1:]==d.questions[0][1:],"Wrong clone")
        reduced = unique(d)
        check(unique(extra)==reduced,"Partition changed")
        base,x,s = decisions(d,guard,patterns)
        added,y,t = decisions(extra,guard,patterns)
        _,z,u = decisions(reduced,guard,patterns)
        check(x==row["choices"]["route"] and s==t==u==row["choices"]["direct"],
              "Unexpected control")
        # The exact same executable trees must still work byte for byte.
        wins = []
        for p,arm in zip(archive,("wait","commit"),strict=True):
            old = row["results"][arm]
            alt = added.build(p)
            check(alt["tree"]==old["tree"]==base.build(p)["tree"] and
                  alt["success"]==old["success"]==(reports[j][arm] is not None),
                  "A changed tree would need fresh deployment")
            wins.append(int(old["success"]))
        counts[level].update(n=1,prior=wins[x],clone=wins[y],changed=int(x!=y),
                             lost=int(wins[x]>wins[y]),gained=int(wins[x]<wins[y]),
                             merged=wins[z],alias=int(len(reduced.questions)<len(d.questions)),
                             direct=wins[s],reset_disagrees=int(row["choices"]["reset"]!=x))
        rows.append([level,i,x,y,z,s,*wins])
    for k,group in enumerate(counts):
        print(k,dict(group))
    save("duplicate.json",dict(source=FILES,totals=counts,
         fields="level unit old cloned merged direct wait_ok commit_ok",choices=rows),write)


if __name__=="__main__":
    run(*cli(0))
