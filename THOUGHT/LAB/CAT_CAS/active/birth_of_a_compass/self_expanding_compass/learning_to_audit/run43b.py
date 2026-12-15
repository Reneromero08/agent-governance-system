"""Separate test of the procedure selected by generated practice disagreements.

FRAME: bridge
CONSTRUCTION INPUTS: matched paid practice, then only the chosen action's site and fee
VERIFICATION INPUTS: independent rows, unchosen outcomes, exact references and rollback
CARRIER: catalytic_tape
REPRO: python -B run43.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which evidence to discard and when to build a new clock
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows and a charged software search
"""
from collections import Counter,defaultdict
from pathlib import Path
from random import Random
import subprocess
import sys
from books43 import b,require,pin,HERE,halves,pick,historical,peers
from practice43 import RAW,RESET,SIMPLE
from challenge43 import challenge,mirror_check
from evaluate43 import audited,followup
from worlds43 import orders,PRIMARY,BAGS,PREFIX,FUTURE,external
from run43 import get_pin,sources

START = 4375200
STAGES = ("amend","apply","verify")
NAMES = ("revision43b.holo","clocks43b.holo","transfer43b.holo")


def inputs():
    names = ("challenge43.py","inherit43.py","run43b.py","followup.md")
    return {name:pin(HERE/name) for name in names}


def apply(old,new,empirical):
    code,rule,policy,params = historical()
    w30,w31 = peers()
    f,a = old[:3],old[3:]
    plans = dict(learn=(f,new),original=(f,a),onebit=(f,a[:3]+(1,)),reset=(f,RESET),
                 simple=(f,SIMPLE),enabled=(empirical,a[:3]+(1,)))
    archive = []
    for i in range(BAGS):
        seed = START+10*i
        base = halves(seed,PREFIX,code,rule)
        bag = {}
        for kind,sides in orders(seed):
            jobs,book = pick(base,sides[:PREFIX])
            fees = external(book,policy,params,w30,w31)
            trials = {}
            for k,(censor,p) in plans.items():
                fees[k],trials[k] = audited(book,censor,p,(jobs,code,rule) if k=="learn" else None)
            bag[kind] = dict(cost=fees,trials=trials)
        archive.append(bag)
    return archive


def score(archive,tax):
    code,rule,*_ = historical()
    require(len(archive)==BAGS,"missing bags")
    all_costs,counts = defaultdict(Counter),defaultdict(Counter)
    rows,prices = [],[]
    for i,bag in enumerate(archive):
        seed = START+10*i
        base = halves(seed+2,FUTURE,code,rule)
        cost,success = Counter(),Counter()
        for kind,sides in orders(seed):
            jobs,book = pick(base,sides[PREFIX:])
            results = bag[kind]
            all_costs[kind].update(results["cost"])
            if kind in PRIMARY:
                cost.update(results["cost"])
            for name,log in results["trials"].items():
                result = followup(log["program"],sides[PREFIX:],jobs,book,code,rule)
                scopes = [kind]
                if kind in PRIMARY:
                    scopes += ["primary"]
                    success[name] += result["verified"]
                for scope in scopes:
                    c = counts[scope+"/"+name]
                    c.update(result)
                    c.update(prefix=results["cost"][name],any_write=int(log["writes"]>0),
                             installs=log["writes"],drops=log["drops"])
        rows.append(dict(success))
        prices.append(cost)
    all_costs["primary"] = sum(prices,Counter())
    def expense(k):
        x = counts["primary/"+k]
        return x["prefix"]+x["cost"]
    def compare(k):
        rng = Random(4375011)
        gaps = [r["learn"]-r[k] for r in rows]
        draws = sorted(sum(rng.choices(gaps,k=BAGS)) for _ in range(2000))
        return dict(delta=sum(gaps),lo=draws[49],hi=draws[1949],
                    prefix=b.interval(prices,[k]),savings_after_tax=expense(k)-expense("learn")-tax)
    vs = {k:compare(k) for k in rows[0] if k!="learn"}
    original = vs["original"]
    return dict(follow=counts,costs=all_costs,scores=rows,comparisons=vs,extra_work=tax,
                repair=original["lo"]>0 and original["savings_after_tax"]>0 and
                       counts["fair/learn"]["any_write"]*10<=BAGS,
                stronger_than_bit=vs["onebit"]["lo"]>0 and vs["onebit"]["savings_after_tax"]>0)


def check_pin(step):
    fp = HERE/NAMES[STAGES.index(step)]
    expected = (HERE/(step+"43b.sha256")).read_text().strip()
    require(pin(fp)==expected,"changed packet")
    return expected


def stage(step,mode):
    from bank43 import fetch,seal,ancestor,recover
    from inherit43 import inherit,reload
    parent = get_pin("development")
    obj = fetch("reader43.holo",parent)
    require(obj["inputs"]==sources(),"original code drift")
    if step=="amend":
        new,log = challenge(obj["practice"]["grid"])
        prior = ancestor()
        recover(obj["writer"],*prior)
        net = inherit(obj["writer"],new,*prior)
        data = dict(parent=parent,inputs=inputs(),writer=net,practice=log,verified_rows=mirror_check())
        print("amendment",new,net["ranks"],net["changed"],log["totals"],flush=True)
    else:
        root = check_pin("amend")
        rec = fetch(NAMES[0],root)
        require(rec["parent"]==parent and inputs()==rec["inputs"],"revision drift")
        if step=="apply":
            old,new = reload(obj["writer"],rec["writer"],*ancestor())
            archive = apply(old,new,tuple(obj["practice"]["empirical"]))
            data = dict(revision=root,archive=archive)
        else:
            trial = check_pin("apply")
            cold = fetch(NAMES[1],trial)
            require(cold["revision"]==root,"wrong revision")
            total = sum(rec["practice"]["bill"].values())
            data = dict(revision=root,trial=trial,**score(cold["archive"],total))
            print(data["comparisons"],data["repair"],data["stronger_than_bit"],flush=True)
            print({k:v for k,v in data["follow"].items() if k.startswith("primary/")},flush=True)
    sha = seal(NAMES[STAGES.index(step)],mode,data)
    path = HERE/(step+"43b.sha256")
    if mode=="record" and not path.exists():
        with path.open("x") as f:
            f.write(sha+"\n")
    require(sha==check_pin(step),"digest")


if __name__=="__main__":
    if sys.argv[1:]==["check"]:
        for step in STAGES:
            subprocess.run([sys.executable,"-B",str(HERE/"run43b.py"),step,"check"],check=True)
        print("Reader 43b replayed byte for byte")
    elif sys.argv[1:] and sys.argv[1] in STAGES and sys.argv[2:] in (["record"],["check"]):
        stage(*sys.argv[1:])
    else:
        raise SystemExit("run43b.py check, or <amend|apply|verify> <record|check>")
