"""Seal broadcast experiments on both independently shuffled views before scoring.

FRAME: readout
OFF-FRAME: anonymous broadcast between nodes of two relabeled Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_grove.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering new relational measurements for cross-frame transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from base64 import b64encode
import json
from resource import getrusage, RUSAGE_SELF
import sys
from time import monotonic, process_time
from zlib import compress

from audit_graft import ROOT, digest, seal, envelope, transition
from audit_vantage import pack
from grove import ARMS,operate
from grove_bench import files,order,ports
from verify_grove import KIND,unpack,verify


PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/051.plan.json'
PIN = 'fac364584c2a76ea1a4040fc5aa487968980479fcdc27a4ca2b4a41cdda99efe'


def collect(panel):
    spent = dict.fromkeys(ARMS,0.)
    rows = []
    total = 0
    for j,identity,tree in files(panel):
        n = len(tree[0])
        total += n
        assert j<16 and total<=100000
        arms = {}
        for arm in ARMS:
            t = process_time()
            arms[arm] = [operate(*ports(tree,order(n,panel,j,v)),arm) for v in range(2)]
            spent[arm] += process_time()-t
        rows.append(dict(identity=identity,arms=arms))
    print(panel,'trees',len(rows),'nodes',total,'CPU',spent,flush=True)
    return rows


def price(plan,rows):
    n = sum(r['n'] for r in rows)
    costs = dict(files=len(rows),rounds=10*len(rows),vertices=n,bits=40*(n-len(rows)))
    assert all(v<=plan['caps'][k] for k,v in costs.items())
    hits = {arm:sum(r['scores'][arm]['area'] for r in rows) for arm in ARMS}
    best = max(ARMS[1:],key=hits.get)
    signal = sum(r['scores']['live']['depth']>=3 for r in rows)
    print(hits,'qualifying trees',signal,'best',best,flush=True)
    def score(arm):
        return dict(value=100*hits[arm]/(10*n),costs=costs)
    return dict(candidate=score('live'),baseline=score(best),signal=signal,
                noise=0,valid=True,uncertainty=0)


def main(record):
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    plan = json.loads(PLAN.read_bytes())
    start,cpu = monotonic(),process_time()
    data = {name:collect(name) for name in plan['holdouts']}
    payload = dict(payload=b64encode(compress(pack(data),6)).decode('ascii'))
    raw = envelope(KIND,payload,[transition({},payload,'project',0)],
                   'seal both anonymous views and all program decisions before grading')
    seal('grove.holo',raw,record)
    t = process_time()
    frozen = unpack(raw)
    assert frozen==data
    ledger = verify(frozen)
    pairs = dict(plan_sha256=PIN,trials=['grove'],
                 rows={k:price(plan,rows) for k,rows in ledger.items()})
    for stem,obj in [('ledger',ledger),('pairs',pairs)]:
        seal('grove_'+stem+'.json',pack(obj)+bytes([10]),record)
    print('CPU through seal',t-cpu,'verification and grading',process_time()-t,
          'elapsed',monotonic()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
