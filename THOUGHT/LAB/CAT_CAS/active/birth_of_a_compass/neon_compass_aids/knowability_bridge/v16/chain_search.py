"""Choose a host verifier on tuning trials, then freeze and test it out of sample.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: reduce independent trace verification cost, preserving every output check
BRANCH_STATUS: OPEN
CARRIER: catalytic_tape
GEOMETRY: sixteen programs of up to 128 shears on occupied word pairs
TAPE-NATIVE LOOP: replay each extracted translation, compare the trace and check termination
REPRO: nice -n 15 ionice -c 3 python3 -B v16/chain_search.py
HARDWARE DEPENDENCY: none for host timing
"""

import hashlib
import itertools
import json
import math
from pathlib import Path
import platform
import statistics
import struct
import time

from reversible import HERE, payload, require
from verify_chain import reference, sha

TRAIN = list(itertools.product((1,2,4,8,32,128),(8,32,64,128,1024,8192)))
TEST = list(itertools.product((1,3,5,17,33,65,127),(7,29,59,117,503,4097)))
THRESHOLDS = list(itertools.product((1,2,4,8,129),(1,32,48,64,96,128,256,512)))
ROUNDS = 6


def choose(n, steps, policy):
    return n>=policy[0] and steps>=policy[1]


def adaptive(blob, policy):
    if len(blob)<24:
        raise ValueError("Short packet")
    steps,n = struct.unpack_from("<II",blob,4)
    return reference(blob,basis=choose(n,steps,policy))


def measure(function, blob, repeat):
    start = time.perf_counter_ns()
    for _ in range(repeat):
        answer = function(blob)
    elapsed = time.perf_counter_ns()-start
    return elapsed,answer


def fold(shapes, base, rounds, policy=None):
    # The alternating order measures both paths with identical payloads.
    # Timed repetitions include parsing, mapping, all steps and SHA-256.
    methods = [reference,(lambda b:reference(b,basis=True)) if policy is None
               else (lambda b:adaptive(b,policy))]
    data = []
    series = hashlib.sha256()
    for j,(n,count) in enumerate(shapes):
        repeat = max(1,min(128,4096//(count*n)))
        times = []
        for r in range(rounds):
            blob = payload(base+256*j+r,n,count)
            pair = [None,None]
            for i in ((0,1) if (r+j)%2==0 else (1,0)):
                pair[i]=measure(methods[i],blob,repeat)
            require(pair[0][1]==pair[1][1],"Numerical or transcript difference")
            series.update(hashlib.sha256(blob).digest())
            series.update(bytes.fromhex(pair[0][1]["trace_sha256"]))
            times.append([pair[0][0],pair[1][0]])
        data.append([n,count,repeat,times])
    return dict(seed=base,rounds=rounds,corpus_sha256=series.hexdigest(),samples=data)


def ratio(row):
    return statistics.median(a/b for a,b in row[3])


def score(policy, data):
    # Weight each length and step count equally. The reference is the
    # fallback. Test its actual dispatch overhead separately on held-out data.
    return math.exp(statistics.mean(math.log(ratio(row)) if choose(*row[:2],policy) else 0
                                    for row in data))


def main():
    train = fold(TRAIN,0x691c0000,4)
    ranking = sorted(((score(p,train["samples"]),p) for p in THRESHOLDS),reverse=True)
    _,policy = ranking[0]
    frozen = sha(struct.pack("<II",*policy))
    held = fold(TEST,0xa06f0000,ROUNDS,policy)
    rows = held["samples"]
    require(frozen==sha(struct.pack("<II",*policy)),"Policy drift")
    # Compare with both interpreters on the exact previously recorded workload.
    rec = json.loads((HERE/"reversible_receipt.json").read_bytes())["result"]
    million = payload(rec["seed"],rec["length"],rec["steps"])
    require(sha(million)==rec["workload_sha256"],"Workload drift")
    t0,a = measure(reference,million,1)
    t1,b = measure(lambda v:adaptive(v,policy),million,1)
    require(a==b and b["trace_sha256"]==rec["stage_trace_sha256"] and
            [b[k] for k in ("state","x","y")]==rec["last"],"Million-step mismatch")
    return dict(scope="Independent Python host trace replay only, no tape simulation or QEMU clock",
                python=platform.python_version(),clock="perf_counter_ns",
                columns=["length","steps","repeats","pairs of total interpreter and candidate ns"],
                train=train,thresholds=len(ranking),best=ranking[:3],length_steps_cut=policy,
                held_out=held,held_summary=dict(cases=len(rows),dispatch_sha256=frozen,
                shapes_won=sum(ratio(row)>1 for row in rows),
                median=statistics.median(map(ratio,rows)),geomean=statistics.geometric_mean(map(ratio,rows)),
                worst=min(map(ratio,rows)),best=max(map(ratio,rows))),
                previous_million=dict(interpret_ns=t0,selected_ns=t1,ratio=t0/t1,result=b),
                sources={name:sha((HERE/name).read_bytes()) for name in
                         ("reversible.py","reversible_receipt.json","chain_search.py","verify_chain.py")})


if __name__ == "__main__":
    print(json.dumps(main(),separators=(",",":"),sort_keys=True))
