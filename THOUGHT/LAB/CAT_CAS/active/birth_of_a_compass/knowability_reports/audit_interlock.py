"""Freeze physical recipes and all rival plans before checking causal order.

FRAME: readout
OFF-FRAME: simulated sample exchange with real quantized image operations
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_interlock.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, causal order of discoveries in coupled processes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
import sys
from resource import RUSAGE_SELF, getrusage
from time import process_time, monotonic

from audit_graft import ROOT, digest, seal, envelope, open_record, transition
from interlock_bench import WORLDS, exclude, manufacture, manifest, bench
from interlock import ARMS, Compiler
from verify_interlock import inspect

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/047.plan.json'
PIN = '93bd37246a82f84f54e08496a386e6325d80a173bc066f92db90277a24103c15'
KIND = 'compass.interlock.v1'


def preflight():
    assert __debug__ and digest(PLAN.read_bytes()) == PIN
    for f, pin in {
        'INTERLOCK_TEST.md':'44d1d70cedbefde21b7bdd79bdac258de1ef164074f142cd78a8c1185353a8dd',
        'reagent_bench.py':'dca2610c4fb71c8e3ed0a2fa5c3a9d7580f29d523c5880f0be056f8f8788bf8b'
    }.items():
        assert digest((ROOT/f).read_bytes()) == pin
    return json.loads(PLAN.read_bytes())


def experiment(surfaces, initial, arm, swap=False):
    models = tuple(pair[::-1] for pair in surfaces) if swap else surfaces
    agent = Compiler(models, arm)
    logs = []
    for world in WORLDS:
        def execute(i, x, y):
            return surfaces[i][world[i]][256*x+y]
        logs.append(agent.run(initial, execute))
    if arm == 'live':
        forecast = agent.plan((-1,)*3, initial, 6)[0]
        total = 0
        for log in logs:
            split = set()
            for t, (i, x, y, v) in enumerate(log):
                key = 256*x+y
                if i not in split and surfaces[i][0][key] != surfaces[i][1][key]:
                    split.add(i)
                    total += 6-t
        assert total == 8*forecast
    return dict(logs=logs, meter=dict(agent.meter))


def panel(name, old):
    tables, labels = manufacture(name, old)
    stocks, classes, selected = manifest(name, tables)
    trials = []
    for trio in selected:
        surfaces, initial = bench(tables, stocks, trio)
        runs = {a:experiment(surfaces, initial, a) for a in ARMS}
        reverse = experiment(surfaces, initial, 'live', True)['logs']
        trials.append(dict(trio=trio, runs=runs, reverse=reverse))
    print(name, len(selected), 'trios sealed for transport', flush=True)
    return dict(labels=labels, classes=classes, trials=trials)


def score(plan, ledger):
    summary = ledger['summary']
    prices = {}
    n = len(ledger['rows'])
    for arm, data in summary.items():
        costs = dict(worlds=n, trios=n//8, calls=data['calls'], catalog_cells=1728*65536,
                     per_case=max(r['scores'][arm]['calls'] for r in ledger['rows']))
        assert all(v <= plan['caps'][k] for k, v in costs.items())
        prices[arm] = dict(value=data['credit'], costs=costs)
    best = max(ARMS[1:], key=lambda a:prices[a]['value'])
    print('best', best, {a:(r['credit'],r['signal']) for a,r in summary.items()}, flush=True)
    return dict(candidate=prices['live'], baseline=prices[best], signal=summary['live']['signal'],
                valid=True, noise=0, uncertainty=0)


def main(record):
    plan = preflight()
    start, cpu = monotonic(), process_time()
    old = exclude()
    outputs = {name:panel(name, old) for name in plan['holdouts']}
    raw = envelope(KIND, outputs, [transition({}, outputs, 'project', 0)],
                   'seal all cooperative assay decisions before testing causal order')
    seal('interlock.holo', raw, record)
    frozen = open_record(raw, digest(raw), KIND)
    assert frozen == json.loads(json.dumps(outputs))
    grading = process_time()
    results = {}
    pairs = dict(plan_sha256=PIN, trials=['interlock'], rows={})
    for name, runs in frozen.items():
        results[name] = inspect(name, runs, *manufacture(name, old))
        pairs['rows'][name] = score(plan, results[name])
    for kind, data in [('ledger', results), ('pairs', pairs)]:
        seal('interlock_'+kind+'.json', (json.dumps(data, sort_keys=True, separators=(',', ':'))+'\n').encode(), record)
    print('CPU setup through seal', grading-cpu, 'audit', process_time()-grading,
          'elapsed', monotonic()-start, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
