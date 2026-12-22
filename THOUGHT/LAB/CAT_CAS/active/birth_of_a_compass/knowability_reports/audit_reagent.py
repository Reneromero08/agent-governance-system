"""Seal every decision before computing access certificates.

FRAME: readout
OFF-FRAME: offline image operations and generated experimental inputs
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_reagent.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, recursive experimental access from self-produced inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
import sys
from resource import getrusage, RUSAGE_SELF
from time import process_time, monotonic

from audit_graft import ROOT, digest, envelope, transition, open_record, seal
from reagent import compile_tree, ARMS
from reagent_bench import catalog
from verify_reagent import inspect

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/046.plan.json'
PIN = 'e9dffa9579ed768437c0f774b2339ffe80f8bae7653580deba85b7a3104d5b4a'
PROTOCOL = 'b92fe58464d0dca2576eb3ac9803d7bf0a0b5e16cce1753a04be7f7655a8c222'
KIND = 'compass.reagent.v1'


def preflight():
    assert __debug__ and digest(PLAN.read_bytes()) == PIN
    assert digest((ROOT/'REAGENT_TEST.md').read_bytes()) == PROTOCOL
    return json.loads(PLAN.read_bytes())


def collect(family):
    table, triples = catalog(family)
    runs = {arm:compile_tree(table, arm) for arm in ARMS}
    rename = compile_tree(table[::-1], 'live')
    return dict(digest=digest(table.tobytes()), triples=triples, arms=runs, rename=rename)


def price(plan, summary):
    arms = summary['arms']
    best = max(ARMS[1:], key=lambda a:arms[a]['credit'])
    def scores(arm):
        v = arms[arm]
        costs = dict(behaviors=summary['worlds'], per_case=v['peak'], calls=v['calls'],
                     catalog_cells=12**3*65536)
        assert all(costs[k] <= plan['caps'][k] for k in costs)
        return dict(value=v['credit'], costs=costs)
    for arm in arms:
        scores(arm)
    print(best, {a:(r['credit'],r['signal'],r['depth']) for a,r in arms.items()}, flush=True)
    return dict(candidate=scores('live'), baseline=scores(best), signal=arms['live']['signal'],
                noise=0, uncertainty=0, valid=True)


def main(record):
    plan = preflight()
    wall, cpu = monotonic(), process_time()
    panels = {k:collect(k) for k in plan['holdouts']}
    raw = envelope(KIND, panels, [transition({}, panels, 'project', 0)],
                   'commit recipes, all comparisons and reverse-label control before grading')
    seal('reagent.holo', raw, record)
    frozen = open_record(raw, digest(raw), KIND)
    assert frozen == json.loads(json.dumps(panels))
    sealed = process_time()
    ledger = {}
    pairs = dict(plan_sha256=PIN, trials=['reagent'], rows={})
    for k, panel in frozen.items():
        table, triples = catalog(k)
        assert panel['triples'] == list(map(list, triples))
        ledger[k] = inspect(k, panel, table, triples)
        pairs['rows'][k] = price(plan, ledger[k])
    for name, obj in [('ledger', ledger), ('pairs', pairs)]:
        seal('reagent_'+name+'.json', (json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n').encode(), record)
    print('CPU catalog, planning and seal', sealed-cpu, 'audit', process_time()-sealed,
          'elapsed', monotonic()-wall, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
