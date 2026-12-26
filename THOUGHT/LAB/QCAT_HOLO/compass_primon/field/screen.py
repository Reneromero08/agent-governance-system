"""Priority conflict screen using only public calibration, before private acquisition."""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import resource
import sys
from time import perf_counter_ns, process_time_ns

import policy
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ledger import priority_certificate


def check():
    start = perf_counter_ns()
    basis = policy.cb.compile_table()
    assert basis == json.loads((policy.E13/"bank.json").read_bytes())
    public = perf_counter_ns() - start
    reader = policy.Reader("pooled")

    class Enough(Exception):
        pass

    def choices(reply):
        seen = []

        def ask(p):
            seen.append(p)
            if len(seen) == 2:
                raise Enough
            return reply
        try:
            reader.decide(ask)
        except Enough:
            return seen
        raise AssertionError("no second request")

    p, q = choices(0)
    a, r = choices(2)
    assert a == p and len({p,q,r}) == 3
    # Check the whole zero cover by explicit scalar ranking on columns.
    pending = reader.full
    for j in reader.deck:
        best = max(range(len(reader.primes)), key=lambda k: (pending & reader.principal[k]).bit_count())
        assert j == best
        pending &= ~reader.principal[j]
    assert not pending
    cols = [reader.primes.index(x) for x in (p,q,r)]
    base = reader.principal[cols[0]]
    assert cols[2] == max((i for i in range(len(reader.primes)) if i != cols[0]),
                           key=lambda i: (base & reader.principal[i]).bit_count())
    # The trivial character is an allowed E13 mode. Split means 2, inert 0.
    rows, witnesses = [], {}
    for i,d in enumerate(reader.fields):
        vals = [int(pow(-d,(prime-1)//2,prime) == 1) for prime in (p,q,r)]
        assert vals == [int(not (reader.inert[j] >> i & 1)) for j in cols]
        rows.append(vals)
        witnesses.setdefault(str(4*vals[0]+2*vals[1]+vals[2]), d)
    hist = Counter(str(4*x+2*y+z) for x,y,z in rows)
    assert len(hist) == 8
    def next_test(j):
        return {"probe":j, "then":{str(x):{"answer":"cut"} for x in (0,1)}}
    prefix = {"probe":0, "then":{"0":next_test(1),"1":next_test(2)}}
    proof = priority_certificate(rows, prefix)
    assert set(proof["cycle"]) == {1,2}
    result = dict(primes=[p,q,r], cycle=[(p,q,r)[j] for j in proof["cycle"]],
                  witness_counts=dict(hist), examples=witnesses, calibration=reader.setup,
                  passes=basis["passes"], cover=[reader.primes[j] for j in reader.deck],
                  pin=sha256((policy.E13/"bank.json").read_bytes()).hexdigest())
    return result, dict(public_build_ns=public, total_wall_ns=perf_counter_ns()-start,
                        process_ns=process_time_ns(), peak_KiB=resource.getrusage(0).ru_maxrss)


if __name__ == "__main__":
    print(json.dumps(check(),sort_keys=True))
