"""Seal the trained policy before connecting it to a physical device.

FRAME: readout
OFF-FRAME: diagnosing an anonymous measurement on a finite dispatcher
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_strategy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning question choice from terminal feedback on unrelated tables
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import os
from resource import RUSAGE_SELF, RUSAGE_CHILDREN, getrusage
from time import process_time
import json
import subprocess
import sys
from audit_vantage import ROOT, pack, digest, transition, envelope, open_record
from audit_graft import seal

GATE = ROOT.parents[3]/'_research/gates/compass-counterfactual/027.plan.json'
CAP = ROOT/'strategy_capability.plan.json'
KIND = 'compass.terminal-strategy.v1'


def plans():
    for p, pin in zip((GATE, CAP, ROOT/'STRATEGY_TEST.md'), (
            '31139663783dd764e7eec1889846ff32f2d1706877b3fd26be58e3c5a5aab307',
            '7ffa8dbd2b64f37d592ea3d287a282ba4e9f57148af4eb74bda8a42fdb089a96',
            '1aecf0441151cbfcb76af58d1471f2552d44078c87cd9064fc570a17f2b23c27')):
        assert digest(p.read_bytes()) == pin
    price, cfg = [json.loads(p.read_bytes()) for p in (GATE, CAP)]
    assert price['holdouts'] == cfg['holdouts']
    return price, cfg


def learn(cfg, record):
    training = {k: cfg[k] for k in ('seeds', 'batch', 'updates')}
    child = subprocess.run([os.path.abspath(sys.executable), '-B', '-I', '-W', 'error', str(ROOT/'terminal_strategy.py')],
                           input=pack(training), stdout=subprocess.PIPE, check=True)
    fits, batches = zip(*(json.loads(line) for line in child.stdout.splitlines()))
    assert [f['seed'] for f in fits] == cfg['seeds']
    data = dict(fits=list(fits))
    raw = envelope(KIND, data, [transition({}, data, 'project', 0)],
                   'score possible questions from surviving predictions and prices')
    pin = digest(raw)
    seal('strategy_training.json', pack(dict(pin=pin, batches=batches)), record)
    seal('protocol_strategy.holo', raw, record)
    after = open_record((ROOT/'protocol_strategy.holo').read_bytes(), pin, KIND)
    assert after == data
    return after['fits']


class Ledger:
    def __init__(self):
        self.data = bytearray()

    def write(self, row):
        self.data.extend(pack(row)+b'\n')


def evaluate(key, tariff, fits, price, cfg, service, ledger):
    from strategy_service import transfer, CONTROLS, RIVALS
    bills, wins, noise, wrong = transfer(key, tariff, fits, service, ledger)
    for a in ('live', 'rename', 'yoked', 'blocked'):
        bills[a]['training_episodes'] = cfg['batch']*cfg['updates']*len(fits)
    total = {a: sum(w) for a, w in wins.items()}
    best = max(RIVALS, key=total.get)
    signal = min(total['live']-total[a] for a in CONTROLS)
    consistency = min(sum(x > y for x, y in zip(wins['live'], wins[a])) for a in CONTROLS)
    limits = cfg['per_family']
    valid = all(b[k] <= v for b in bills.values() for k, v in price['caps'].items())
    checks = dict(absolute=total['live'] >= limits[tariff+'_min'],
                  signal=signal >= limits['min_gap_each_control'],
                  seeds=consistency >= limits['min_seeds_positive_each'],
                  rename=noise == 0, correct=wrong == 0, caps=valid)
    result = dict(bills=bills, wins=wins, total=total, best=best,
                  checks=checks, noise=noise, wrong=wrong, consistency=consistency)

    def entry(a):
        return dict(value=total[a], costs={k: bills[a][k] for k in price['caps']})

    row = dict(candidate=entry('live'), baseline=entry(best), signal=signal, noise=noise,
               valid=valid and wrong == 0 and all(checks.values()), uncertainty=0)
    print(key, tariff, total, wins['live'], checks, flush=True)
    return result, row


def main(record):
    assert __debug__
    t = process_time()
    price, cfg = plans()
    if record:
        assert not (ROOT/'strategy_training.json').exists()
    fits = learn(cfg, record)
    resources = getrusage(RUSAGE_CHILDREN)
    print('training CPU', resources.ru_utime + resources.ru_stime, 'peak KiB', resources.ru_maxrss,
          flush=True)
    from strategy_service import menus
    service = menus()
    ledger = Ledger()
    stats, pairs = {}, {}
    for key in cfg['holdouts']:
        stats[key] = {}
        for tariff in ('unit', 'metered'):
            s, row = evaluate(key, tariff, fits, price, cfg, service, ledger)
            stats[key][tariff] = s
            if tariff == 'metered':
                pairs[key] = row
    passed = all(all(s['checks'].values()) for v in stats.values() for s in v.values())
    seal('strategy_stream.jsonl', bytes(ledger.data), record)
    seal('strategy_capability.result.json', pack(dict(plan_sha256=digest(CAP.read_bytes()),
         capability=passed, strata=stats)), record)
    seal('strategy_pairs.json', pack(dict(plan_sha256=digest(GATE.read_bytes()),
         trials=['paired-five-seed-census'], rows=pairs)), record)
    print('capability', passed, 'parent CPU', process_time()-t,
          'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
