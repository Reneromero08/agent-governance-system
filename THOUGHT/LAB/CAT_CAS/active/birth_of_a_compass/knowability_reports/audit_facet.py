"""Run the anonymous calibration panels and replay the registered controls.

FRAME: readout
OFF-FRAME: one-bit access to a persistent anonymous Lab map
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_facet.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, autonomous measurement synthesis from failed separation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software readout with a persistent route and exact replies
"""
import json
from random import Random
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from time import monotonic, process_time

from audit_graft import ROOT, digest, open_record, seal, pack, transition, envelope
from geometry import move
from facet import Compass, ARMS
from facet_verify import direct, floors, audit

LAB = ROOT.parents[3]
REPAIR = ROOT.parent/'repair_geometry'
STRIDE = ROOT.parent/'hidden_stride'
sys.path[:0] = [str(REPAIR), str(STRIDE)]
from world_repair import lower, physical
from blind_maps import candidates
from score_stride import maps

REV = 'b15c4178064349746361dbea82e832a47a0b1196'
PLAN = LAB/'_research/gates/compass-counterfactual/065.plan.json'
PIN = '8aa4772a4d93aa16f31532edda9faabb1a891ce60c05a2309173e1b6874864a7'
KIND = 'compass.facet.v1'


def sources():
    for file in (REPAIR/'world_repair.py', REPAIR/'blind_maps.py',
                 STRIDE/'population_stride.py', STRIDE/'score_stride.py'):
        name = file.relative_to(LAB.parent.parent)
        assert file.read_bytes() == subprocess.check_output(['git', 'show', REV+':'+str(name)])
    calibration, _ = lower()
    triples = set(candidates(11, calibration))
    pairs = set(candidates(11, {s: t for s, t in calibration.items() if s.bit_count() <= 2}))
    stride = set(map(tuple, maps('Stride')))
    base = {f for _, _, f in physical()}
    assert triples == base and pairs == base | {tuple(-i % 11 for i in f) for f in base}
    assert stride == {tuple((a*i+b) % 11 for i in range(11))
                      for a in range(1, 11) for b in range(11)}
    return triples, pairs, stride, triples | stride, pairs | stride


def anonymous(base, key):
    rng = Random(int(key.split('-')[-1]))
    x, y = list(range(11)), list(range(11))
    rng.shuffle(x)
    rng.shuffle(y)
    family = sorted(tuple(y[f[x.index(i)]] for i in range(11)) for f in base)
    assert len(set(family)) == len(base) <= 600
    pulses = [[sum((1 << i) for i in range(11) if f[i] == j) for j in range(11)]
              for f in family]
    packet = pack(pulses)
    restored, receipt = move(packet)
    assert receipt['restored'] and packet == restored
    return family, json.loads(restored)


def study(key, base, start):
    family, pulses = anonymous(base, key)
    bench = Compass(pulses, start)
    backwards = Compass(list(reversed(pulses)), start)
    data = dict(rows=family, programs={})
    ledger = {}
    for mode in ARMS:
        clock = process_time()
        tree, stats = bench.train(mode)
        data['programs'][mode] = tree
        ledger[mode] = stats
        print(mode, stats['calls'], stats['activations'], round(process_time()-clock, 3),
              flush=True)
    tab = direct(family)
    assert tab == {(j, mask): bits for j, mask, bits in bench.table}
    bounds = floors(len(family), tab)
    for mode in ARMS:
        tree = data['programs'][mode]
        cold, usage = backwards.train(mode)
        assert cold == tree and usage == ledger[mode]
        assert usage['calls'] >= bounds['arities']['4']
        usage.update(audit(family, tab, tree, usage, mode == 'live'))
        ledger[mode] = usage
        assert process_time()-start < 600
    best = min(ARMS[1:], key=lambda m: ledger[m]['calls'])
    def arm(m):
        r = ledger[m]
        return dict(value=r['calls'], costs={'maps': len(family), 'calls per map': r['height'],
                                             'total activations': r['activations']})
    pair = dict(candidate=arm('live'), baseline=arm(best), signal=ledger['live']['linked'],
                noise=0, valid=True, uncertainty=0)
    print(key, bounds, 'best', best, 'chains', ledger['live']['chains'], flush=True)
    return data, dict(best=best, bounds=bounds, arms=ledger), pair


def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    start, wall = process_time(), monotonic()
    data, ledger, pairs = {}, {}, {}
    for key, base in zip(json.loads(PLAN.read_bytes())['holdouts'], sources(), strict=True):
        print(key, len(base), flush=True)
        data[key], ledger[key], pairs[key] = study(key, base, start)
    payload = json.loads(pack(dict(plan=PIN, panels=data)))
    packet = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'calibrated policies')
    assert open_record(packet, digest(packet), KIND) == payload
    assert process_time()-start < 600
    seal('facet.holo', packet, mode == 'record')
    seal('facet_ledger.json', pack(ledger)+b'\n', mode == 'record')
    seal('facet_pairs.json', pack(dict(plan_sha256=PIN, trials=['facet'], rows=pairs))+b'\n',
         mode == 'record')
    print('cpu', process_time()-start, 'wall', monotonic()-wall,
          'peak RSS KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
