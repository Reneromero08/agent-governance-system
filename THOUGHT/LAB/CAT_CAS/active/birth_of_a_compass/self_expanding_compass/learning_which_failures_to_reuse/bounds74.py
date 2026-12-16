"""Post-score diagnostic. Retain permanent exclusions and only uncertain families.

FRAME: bridge
CONSTRUCTION INPUTS: public row families, calibration, ordered representation proposals, current failure slates and a one-record memory
VERIFICATION INPUTS: sealed rankings, unseen transitions, exhaustive plan ordering, all absolute substitutions and page recovery
CARRIER: catalytic_tape
REPRO: python -B run74.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which failed comparisons transfer across representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import Counter
from math import gcd
from functools import lru_cache
from hashlib import sha256
import json
import sys

from panel74 import Panel,SEED,HERE
from orbits74 import Cuts
from audit74 import packets


def search(P,C,mode,policy):
    # A plan in 'safe' meets this particular family's quota under any
    # allowed edit. A plan outside 'possible' cannot ever meet it.
    # Extra projections are counted even on a simulator cache hit.
    stat = Counter()
    memory = []
    possible = P.all
    history = []
    seen = set()

    @lru_cache(None)
    def bounds(f):
        need,terms = P.form(f)
        forced = 0
        for i,(a,b,d,t) in enumerate(terms):
            h = gcd(d,P.q)
            if (t%P.q!=0 if a==b else (-t)%h not in C.gaps[h]):
                forced |= 1<<i
        safe = C._mask(need,forced)
        static,guard = C._base(f)
        assert not safe&~guard
        return (static if policy=="static" else guard),safe

    for j in range(len(P.tables)):
        active = possible & (P.all^int(j==0))

        def apply(f,fresh):
            nonlocal active,possible
            if fresh:
                if f not in seen:
                    stat["distinct"] += 1
                    seen.add(f)
                if policy=="residual" and f not in memory:
                    memory.append(f)
                stat["bounds"] += 1
            else:
                stat["refresh"] += 1
            stat["profiles"] += 1
            stat["contacts"] += len(P.members)
            allowed,_,n,_ = C.measure(f,j,mode)
            stat["reps"] += n
            upper,lower = bounds(f)
            assert not lower&~allowed and not allowed&~upper
            possible &= upper
            active &= allowed

        def add(failure):
            for pos in P.slate(failure):
                apply(pos//P.q,True)

        if not j:
            add(P.u.failed)
        else:
            for f in memory:
                if not active:
                    break
                # During a table a surviving plan may be known good
                # for this family before measuring its moving phases.
                if active & ~bounds(f)[1]:
                    apply(f,False)
                else:
                    stat["skipped"] += 1
        stat["tables"] += int(bool(active))
        while active:
            k = (active&-active).bit_length()-1
            history.append([j,k])
            failed = P.fail(j,mode,k)
            stat["tests"] += 1
            if not failed:
                bounds.cache_clear()
                return [j,k],stat,history
            add(failed)
            assert not active>>k&1
        if policy=="residual":
            memory = [f for f in memory if possible & ~bounds(f)[1]]
        stat["peak"] = max(stat["peak"],len(memory))
        if not j:
            stat["first_left"] = possible.bit_count()
        if not possible:
            stat["empty"] = 1
            stat["remaining"] = len(P.tables)-1-j
            break
    bounds.cache_clear()
    return None,stat,history


def run(mode):
    study,choices,scores = packets()
    data = []
    for x,r in zip(choices["rows"],scores["rows"],strict=True):
        if not r["initial"]:
            continue
        P = Panel(tuple(x["key"]),SEED,[1,-1,1,2,2],9)
        C = Cuts(P)
        for ref,a in r["modes"].items():
            detail = {}
            for policy in ("static","guard","residual"):
                out,stats,trace = search(P,C,ref,policy)
                assert out==a["out"]
                detail[policy] = dict(stat=dict(stats),trace=trace)
            # Reconstruct every full check in the unlimited arm.
            from search74 import search as baseline
            orig = P.fail
            expected = []

            def log(j,name,k):
                expected.append([j,k])
                return orig(j,name,k)

            P.fail = log
            b = baseline(P,C,ref,"all6",study["report"]["weights"])
            P.fail = orig
            assert b["out"]==a["out"] and expected==detail["residual"]["trace"]
            assert [b["counts"][k] for k in scores["fields"]]==a["counts"][scores["arms"].index("all6")]
            data.append(dict(key=x["key"],ref=ref,details=detail,baseline=b["counts"]))
        P.close()
        C.close()
    for ref in ("shared","split"):
        items = [r for r in data if r["ref"]==ref]
        for arm in ("static","guard","residual","baseline"):
            stats = [r["baseline"] if arm=="baseline" else r["details"][arm]["stat"] for r in items]
            print(ref,arm,"max",max(a.get("peak",0) for a in stats),"totals",dict(sum(map(Counter,stats),Counter())))
    digest = lambda name: sha256((HERE/name).read_bytes()).hexdigest()
    result = dict(sources={k:digest(k) for k in ("bounds74.py","scores74.holo","audit74.py")},rows=data)
    blob = json.dumps(result,sort_keys=True,separators=(",",":")).encode()+b"\n"
    path = HERE/"bounds74.json"
    if mode=="record" and not path.exists():
        with path.open("xb") as fp:
            fp.write(blob)
    assert path.read_bytes()==blob
    print("checked",len(data),sha256(blob).hexdigest())


if __name__=="__main__":
    assert sys.argv[1:] in (["record"],["check"])
    run(sys.argv[1])
