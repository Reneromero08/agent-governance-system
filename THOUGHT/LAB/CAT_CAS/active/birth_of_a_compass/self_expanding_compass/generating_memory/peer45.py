"""Retrospective on identical consecutive paid transcripts, including every abstention.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter, defaultdict
from importlib.util import spec_from_file_location, module_from_spec
import sys

from link45 import (historical, b, pick, halves, checked, paired, complete, masked_replay,
                    checksum, require, fetch, seal, HERE, pin, PRIMARY, PREFIX, FUTURE)
from trial45 import orders, LONG, COUNT, FRESH, vote

SOURCE = HERE.parents[1]/"neon_compass_aids"/"knowability_bridge"
PEER = SOURCE/"compass_reader44_audit_32_and_jitter_guard.py"
PEER_PIN = "a85c9c650b8bd450ea280293a6d51bd52b08570037a701d40826a613e01e9688"
PRED = "d4f9a984407253cf5b75f32597b94fa5966cc25748fe5f3cff3984bcc6c9c37c"


def get_peer():
    require(pin(PEER)==PEER_PIN,"Wave 32 source drift")
    spec = spec_from_file_location("peer45_clock",PEER)
    lib = module_from_spec(spec)
    spec.loader.exec_module(lib)
    return lib.solve_int_mdl_em


def window(seed,code,rule,length):
    jobs = list(b.session("front",seed,LONG,7,11))[-length:]
    flip = [(v[::-1],q,k) for v,q,k in jobs]
    return [(j,b.paired(j,code,rule)) for j in (jobs,flip)]


def compare(book,old,solve):
    bill,trail,_ = masked_replay(book,(16,96,56,1))
    require(checksum(trail)==old["tail"],"different observation stream")
    signs = [(vote(a,s),s,f) for a,s,f in trail[:-1]]
    peer,meta = solve(signs)
    expense = meta["compass_tariff_work"] + len(signs)
    groups = {"peer":[peer,PREFIX,bill+expense,int(complete(peer))],
              "short45":old["terms"]["short45"]}
    prior,n,cost,w = groups["short45"]
    info = old["short"]
    clash = aligned = 0
    guard = merge = prior
    extra = 0
    if not complete(prior):
        extra = expense
        if info and peer:
            x = info["cycle"]
            extra += 1
            if (info["p"],len(x))==(peer[0],len(peer[1])):
                aligned = 1
                clash = sum(bool(u and v and u!=v) for u,v in zip(x,peer[1],strict=True))
                merge = [peer[0],[u or v for u,v in zip(x,peer[1],strict=True)]]
                if not clash:
                    guard = merge
                extra += 3*len(x)
    for name,tbl in (("union",prior if complete(prior) else peer),("guard",guard),("merge",merge)):
        added = (0 if complete(prior) else expense) if name=="union" else extra
        groups[name] = [tbl,n,cost+added,int(bool(w or complete(tbl)))]
    return dict(terms=groups,meta=meta,aligned=aligned,clash=clash)


def apply():
    archive,ref = fetch("predictions45")
    require(ref==PRED,"old predictions")
    solve = get_peer()
    code,rule,*_ = historical()
    records = []
    for i in range(COUNT):
        seed = FRESH+10*i
        material = window(seed,code,rule,PREFIX)
        bag = {}
        for name,sides in orders(seed):
            _,book = pick(material,sides[LONG-PREFIX:LONG])
            bag[name] = compare(book,archive["archive"][i][name],solve)
        records.append(bag)
    return records


def evaluate(records,start,leader):
    code,rule,*_ = historical()
    totals = defaultdict(Counter)
    rows = []
    for i,bag in enumerate(records):
        seed = start+10*i
        future = halves(seed+2,FUTURE,code,rule)
        row = Counter()
        for name,sides in orders(seed):
            truth = sides[LONG:]
            jobs,book = pick(future,truth)
            memo = {}
            for key,(table,buys,bill,installed) in bag[name]["terms"].items():
                require(buys<=PREFIX,"purchase cap")
                tag = str(table)
                if tag not in memo:
                    memo[tag] = checked(table,truth,jobs,book,code,rule)
                r = memo[tag]
                for scope in ([name,"primary"] if name in PRIMARY else [name]):
                    c = totals[scope+"/"+key]
                    c.update(r)
                    c.update(false=r["complete"]-r["exact"],bill=bill+r["cost"],
                             installs=installed,buys=buys,attempts=1)
                    c["peak"] = max(c["peak"],buys)
                if name in PRIMARY:
                    row[key] += r["verified"]
        rows.append(dict(row))
    summary = {}
    for key in rows[0]:
        c = totals["primary/"+key]
        summary[key] = dict(**c,sets=sum(r[key]>0 for r in rows),
                            noise=totals["fair/"+key]["installs"],late=totals["late/"+key]["false"])
        print(key,{k:summary[key][k] for k in ("verified","false","sets","noise","late","bill","buys")})
    return dict(summary=summary,totals=totals,rows=rows,
                paired={key:paired(rows,leader,key) for key in rows[0] if key!=leader})


def run(mode):
    records = apply()
    ref = seal("peer_predictions45",dict(archive=records,predictions=PRED,peer=PEER_PIN,
               code=pin(HERE/"peer45.py")),mode)
    result = evaluate(records,FRESH,"guard")
    require(result["summary"]["short45"]["verified"]==58,"baseline")
    detail = Counter()
    for bag in records:
        for k in PRIMARY:
            r = bag[k]
            detail.update(aligned=r["aligned"],clash=bool(r["clash"]),visits=r["meta"]["inner_ops"])
    print(detail, result["paired"])
    seal("peer_results45",dict(source=ref,detail=detail,**result),mode)


if __name__=="__main__":
    run(sys.argv[1])
