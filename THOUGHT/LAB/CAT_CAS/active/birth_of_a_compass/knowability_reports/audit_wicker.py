"""Seal transmitted programs and count transcripts before intervention grading.

FRAME: readout
OFF-FRAME: anonymous aggregate readings of archived image and source data
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_wicker.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning an experimental language by reusing prediction errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from resource import getrusage, RUSAGE_SELF
from time import monotonic, process_time
import json
import sys

from audit_graft import ROOT, digest, seal, open_record, envelope, transition
from wicker import ARMS, recover
from wicker_bench import blocks, machine
from verify_wicker import inspect


PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/048.plan.json'
PIN = '03e2a8bfe5d404ec609e694be93eec7097a6fb1e2ee01fad245a78ffab1b2ffa'
KIND = 'compass.wicker.v1'


def preflight():
    assert __debug__ and digest(PLAN.read_bytes()) == PIN
    assert digest((ROOT/'WICKER_TEST.md').read_bytes()) == '7eae0894926e76b67be7d615f87f4cdab84a2a6cc16be53481299cdedacc8ed5'
    return json.loads(PLAN.read_bytes())


def panel(name):
    histories = {arm:{} for arm in ARMS}
    rows = []
    for identity, words in blocks(name):
        runs = {a:recover(histories[a], a, machine(words)) for a in ARMS}
        histories = {a:dict(runs[a]['output']) for a in ARMS}
        rows.append(dict(identity=identity, runs=runs))
    assert len(rows) == 16
    print(name, len(rows), 'histograms per arm', flush=True)
    return rows


def price(plan, rows):
    stats = {}
    for a in ARMS:
        counts = [r['arms'][a]['calls'] for r in rows]
        costs = dict(blocks=len(rows), rows=len(rows)*512, calls=sum(counts), per_block=max(counts))
        assert all(v <= plan['caps'][k] for k, v in costs.items())
        stats[a] = dict(value=sum(counts), costs=costs)
    signal = sum(r['depth'] >= 2 for r in rows)
    best = min(ARMS[1:], key=lambda a:stats[a]['value'])
    print('signal', signal, 'best', best, {a:r['value'] for a,r in stats.items()}, flush=True)
    return dict(candidate=stats['live'], baseline=stats[best], valid=True, noise=0,
                uncertainty=0, signal=signal)


def main(record):
    plan = preflight()
    start, cpu = monotonic(), process_time()
    panels = {k:panel(k) for k in plan['holdouts']}
    raw = envelope(KIND, panels, [transition({}, panels, 'project', 0)],
                   'seal predictions, count requests and recovered histograms')
    seal('wicker.holo', raw, record)
    frozen = open_record(raw, digest(raw), KIND)
    assert frozen == panels
    t = process_time()
    ledger = {}
    pairs = dict(plan_sha256=PIN, trials=['wicker'], rows={})
    for name, data in frozen.items():
        ledger[name] = inspect(name, data, False)
        pairs['rows'][name] = price(plan, ledger[name])
    for name, obj in [('ledger', ledger), ('pairs', pairs)]:
        seal('wicker_'+name+'.json',(json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n').encode(),record)
    print('CPU design, collection and seal',t-cpu,'audit',process_time()-t,
          'elapsed',monotonic()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
