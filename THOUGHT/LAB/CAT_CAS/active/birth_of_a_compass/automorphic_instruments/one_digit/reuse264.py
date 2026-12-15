"""Independently combine all reusable obstruction masks on one baseline path.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh reuse264.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from wall264 import Frame,bank,certify,guards,SRC as BASE
from grade254 import load,check
from peel227 import lock,need,digest,encoded,mode,save

SRC = BASE+("REUSE264.md","reuse264.py","tree264.json","wall264.json","cover264.json",
            "challenge263.json")


class Incomplete(Exception):
    pass


def search(groups,depth,raw):
    cap = 200000 if raw else 100000
    rows = sorted(set(groups),key=lambda x:(len(x),x))
    cols = [0]*10240
    for k,sites in enumerate(rows):
        for j in sites:
            cols[j] |= 1<<k
    states = Counter()
    memo = set()
    def solve(mask,left):
        if mask==0:
            return []
        if left==0 or (mask,left) in memo:
            return None
        if sum(states.values())>=cap:
            raise Incomplete
        states[left] += 1
        k = (mask&-mask).bit_length()-1
        if raw:
            # Direct set differences, never discard a strict subset.
            choices = {}
            for j in rows[k]:
                residual = mask & ~cols[j]
                choices.setdefault(residual,j)
            for residual,j in choices.items():
                tail = solve(residual,left-1)
                if tail is not None:
                    return [j]+tail
        else:
            # If a column hits a superset of another's remaining
            # masks, substituting it costs no extra visits.
            choices = {cols[j]&mask:j for j in reversed(rows[k])}
            seen = []
            for bits in sorted(choices,key=lambda a:(-a.bit_count(),choices[a])):
                if any((y&bits)==bits for y in seen):
                    continue
                tail = solve(mask^bits,left-1)
                if tail is not None:
                    return [choices[bits]]+tail
                seen.append(bits)
        memo.add((mask,left))
        return None
    try:
        answer = solve((1<<len(rows))-1,depth)
        status = "no" if answer is None else "yes"
    except Incomplete:
        answer,status = None,"incomplete"
    if answer is not None:
        need(len(set(answer))==len(answer)<=depth and
             all(any(j in s for j in answer) for s in groups),"Uncovered")
    return dict(depth=depth,raw=raw,answer=answer,status=status,visits=dict(states))


def run():
    old,t,core = [load(k+"264.json") for k in ("wall","tree","cover")]
    for item in (old,t,core):
        check(item["inputs"])
    f = Frame()
    A = bank(f)
    need(guards()==old["charges"] and digest(A.astype("<i8").tobytes())==old["integer_bank"],
         "Common path")
    groups = [tuple(r["exception"]) for r in old["groups"] if r["passed"]]
    proposals,records = load("attacks264.json")["pack"]["proposals"],[]
    all_sites = set(range(len(A)))
    for r,prev in zip(proposals,old["groups"],strict=True):
        again = certify(f,A,r)
        need(all(prev[k]==v for k,v in again.items()),"Old witness")
    for node in t["trace"]:
        if "witness" not in node:
            continue
        q = node["witness"]
        r = certify(f,A,dict(q,exception=all_sites))
        s = r.pop("exception")
        records.append(dict(node=node["node"],count=len(s),mask=digest(encoded(s)),**r))
        if r["passed"]:
            need(s,"Empty mask")
            groups.append(tuple(s))
    floor = core["summary"]["lower"]
    need(floor==5 and len(records)==243,"Registration")
    tests = []
    for d in range(5,9):
        test = search(groups,d,False)
        tests.append(test)
        if test["status"]!="no":
            break
        duplicate = search(groups,d,True)
        tests.append(duplicate)
        if duplicate["status"]!="no":
            break
        floor = d+1
    answer = tests[-1]["answer"]
    hit = []
    if answer:
        hit = [sum(j in s for s in groups) for j in answer]
    summary = dict(floor=floor,accepted=sum(t["passed"] for t in records),sets=len(groups),
                   unique=len(set(groups)),answer=answer,counts=hit,
                   five=answer is not None and len(answer)==5)
    print("Reused proposals",summary,tests,flush=True)
    return dict(summary=summary,records=records,trials=tests)


if __name__=="__main__":
    write = mode()
    src = {name:digest(lock(name)) for name in SRC}
    save("reuse264.json",encoded(dict(inputs=src,**run())),write)
