"""Causal evaluation against the original, unchanged Wave 26C controller.

FRAME: calibration
CONSTRUCTION INPUTS: instruction decoded from the frozen weights and its own stopping sites
VERIFICATION INPUTS: signed receipts, matched comparisons, intervention at the segment level
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when the stopping site predicts another search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from collections import Counter, defaultdict
from itertools import permutations
from random import Random
import sys
from trust40 import (HERE, LAST, PEER, ACTIONS, TERMS, compile_rule, play, update, decode,
                     encode, require, port, solve)
from reader40 import (restore, ident, load, seal, sources, digest, NEON, NEON_PIN)
from sessions39 import session, measure, reference
from grade39 import alt
from feedback39 import stream
from practice40 import blocks

MODEL = "f03a4e701a69615ada8c29a35e246c6ad9450fe092b30a6618a9ea88e6150532"
FIT = "a1f647c37fbbaadbf2dff4e68afe5e81c5ad4206690d5a8da417dabba1476f91"
NAMES = ("persistent","alternating","random")
ORDERS = list(permutations(NAMES))


def cold():
    pair,old,policy = restore(MODEL)
    record = load("fit40.holo",FIT)
    trial = record["trial"]
    require(record["reader"]==MODEL and load("reader40.holo",MODEL)["trial"]==ident(trial),"fit")
    require(encode(policy)==trial["program"] and trial["inputs"]==sources(*trial["inputs"]),"training")
    require(all(digest((LAST/n).read_bytes())==v for n,v in trial["inherited"].items()),"old")
    require(digest((PEER/NEON).read_bytes())==trial["peer"]==NEON_PIN,"peer")
    sys.path.insert(1,str(PEER))
    from compass_reader38_39_bridge import run_beta_feedback_controller
    return pair,old,policy,decode(trial["alternative"]),run_beta_feedback_controller


def flipped(item,flip):
    row,q,seed = item
    return (row[::-1] if flip else row),q,seed


def switched(seed,order,wide):
    rng = Random(seed+1)
    cut = (0,rng.randint(22,40),rng.randint(56,74),96)
    rows = session("front",seed,96,12 if wide else 7,16 if wide else 11)
    tags,jobs = [],[]
    for k,name in enumerate(order):
        side = rng.getrandbits(1)
        for i in range(cut[k+1]-cut[k]):
            if i and name=="random":
                side = rng.getrandbits(1)
            elif i and name=="alternating":
                side ^= 1
            jobs.append(flipped(next(rows),side))
            tags.append((name,k,i))
    return jobs,tags


class Bill:
    """Observe the actions the peer actually buys, without changing its code."""
    def __init__(self,fees,account):
        self.fees,self.account = fees,account

    def __getitem__(self,index):
        self.account.append(index)
        return self.fees[index]


def metered(book,actions):
    return [r[2][a]+int(i>0)+int(i>0 and a!=actions[i-1])
            for i,(r,a) in enumerate(zip(book,actions,strict=True))]


def is_additive(k):
    t = TERMS[k]
    return len(t)==3 and t[0]+t[1]+1==t[2]


class Judge:
    def __init__(self,data):
        (_,self.code),(self.rule,_,self.plan),self.policy,linear,self.peer = data
        symbols,t,terms = self.policy
        def only(criterion):
            return symbols,t,tuple((k,v) for k,v in terms if criterion(k))
        variants = dict(learned=self.policy,linear=linear,
                        drop3=only(lambda k:len(TERMS[k])==1),
                        additive=only(lambda k:len(TERMS[k])==1 or is_additive(k)),
                        drop_additive=only(lambda k:not is_additive(k)))
        self.models = {k:(p,compile_rule(p)) for k,p in variants.items()}
        self.table = self.models["learned"][1]

    def compare(self,book):
        totals = {k:play(book,p,t)[0] for k,(p,t) in self.models.items() if k!="learned"}
        totals["reset"] = play(book,self.policy,self.table,reset=1)[0]
        total,sw,trace = play(book,self.policy,self.table,True)
        totals["learned"] = total
        totals["extra_write"] = total+len(book)-1
        totals["reader39"] = stream(book,self.plan)["total"]
        totals["suppress"] = self.peer(book,17,16,False,False)["total"]
        account = []
        watched = [(n,a,Bill(b,account),s) for n,a,b,s in book]
        totals["neon"] = self.peer(watched,17,16,True,True)["total"]
        join = [17]
        for r in book[:-1]:
            a = join[-1]
            join.append(33-a if r[3][a]==3 else a)
        bills = dict(learned=metered(book,[r[0] for r in trace]),neon=metered(book,account),
                     cross=metered(book,join))
        totals["cross"] = stream(book,alt(self.plan,{3}))["total"]
        require(all(sum(v)==totals[k] for k,v in bills.items()),"charges")
        fixed = [sum(r[2][j] for r in book) for j in range(len(book[0][2])) if book[0][2][j] is not None]
        totals["oracle"] = sum(min(r[2][16:]) for r in book)
        totals["switches"] = sw
        totals["control"] = sw+len(book)-1
        return dict(cost=totals,fixed=fixed),bills,trace


def summary(records):
    result = Counter()
    for r in records:
        result.update(r["cost"])
    fixed = list(map(sum,zip(*(r["fixed"] for r in records),strict=True)))
    best = min(("cross","neon"),key=result.__getitem__)
    diffs = [r["cost"][best]-r["cost"]["learned"] for r in records]
    result.update(fixed=min(fixed))
    return dict(result,baseline=best,gain_ppm=round(1e6*sum(diffs)/result[best]),
                wins=sum(v>0 for v in diffs),losses=sum(v<0 for v in diffs),
                ties=diffs.count(0),worst=min(diffs),runs=len(records),all_fixed=fixed)


def inspect(rows,book,bills,trace,tags):
    # Attribute the transition to the following job, which benefits or pays.
    for i,(name,segment,age) in enumerate(tags):
        groups = [name]
        if segment:
            groups += ["since_"+str(min(age,10)),name+("_first5" if age<5 else "_later")]
        for group in groups:
            c = rows[group]
            c["jobs"] += 1
            for k,v in bills.items():
                c[k] += v[i]
            c["a"] += book[i][2][16]
            c["b"] += book[i][2][17]
            if i:
                last = trace[i-1]
                signal,target = last[4:6]
                kind = ("hold" if not target else "older" if not signal else
                        "follow" if signal==target else "reverse")
                c[kind] += 1
                if signal:
                    now = 16+int(signal>0)
                    delta = book[i][2][now]-book[i][2][33-now]
                    c["opposite_cheaper"] += int(delta>0)
                    c["same_cheaper"] += int(delta<0)
                    c["same_price"] += int(delta==0)
                chosen = trace[i][0]
                c["best_or_tied"] += int(book[i][2][chosen]<=book[i][2][33-chosen])


def bootstrap(records):
    groups = [[r["cost"] for r in records if r["order"]==i] for i in range(6)]
    rng = Random(4029999)
    draws = defaultdict(list)
    for _ in range(2000):
        rs = [rng.choice(group) for group in groups for _ in group]
        totals = {k:sum(r[k] for r in rs) for k in ("neon","cross","learned","linear","extra_write")}
        target = min(totals["neon"],totals["cross"])
        for name,num,den in (("primary",totals["learned"],target),
                             ("extra_write",totals["extra_write"],target),
                             ("linear",totals["learned"],totals["linear"])):
            draws[name].append(round(1e6*(1-num/den)))
    return {k:[sorted(v)[50],sorted(v)[1949]] for k,v in draws.items()}


def primary(judge,wide):
    from practice40 import paired
    records,rows = [],defaultdict(Counter)
    for j,order in enumerate(ORDERS):
        local = []
        for i in range(8 if wide else 20):
            seed = (4050000 if wide else 4020000)+j*1000+10*i
            jobs,tags = switched(seed,order,wide)
            if wide:
                book = paired(jobs,judge.code,judge.rule)
            else:
                book = measure(jobs,judge.code,judge.rule,range(len(ACTIONS)))[0]
            result,bills,trace = judge.compare(book)
            inspect(rows,book,bills,trace,tags)
            h = len(book)//2
            checkpoint = dict(state=trace[h-1][3],action=trace[h-1][-1],end=ident(trace[h:]),
                              total=sum(bills["learned"][:h]),suffix=sum(bills["learned"][h:]))
            local.append(dict(order=j,seed=seed,book=ident(book),actions=ident(trace),
                              checkpoint=checkpoint,**result))
        t = summary(local)
        print("large" if wide else "primary",order,t["learned"],t["neon"],t["cross"],flush=True)
        records.extend(local)
    total = summary(records)
    ci = bootstrap(records)
    passed = ci["primary"][0]>0 and total["learned"]*100<=97*total[total["baseline"]]
    print("large" if wide else "primary",total,ci,passed,flush=True)
    return dict(records=records,summary=total,interval=ci,passed=passed,
                regimes={k:dict(c) for k,c in rows.items()})


def grade(mode,data):
    judge = Judge(data)
    return seal("switch40.holo",mode,dict(reader=MODEL,fit=FIT,inputs=sources("grade40.py"),
              primary=primary(judge,False),large=primary(judge,True)))


if __name__=="__main__":
    require(sys.argv[1:] in (["record"],["check"]),"mode")
    grade(sys.argv[1],cold())
