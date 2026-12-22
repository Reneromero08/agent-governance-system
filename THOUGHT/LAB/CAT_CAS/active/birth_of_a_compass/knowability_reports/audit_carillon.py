"""Seal acquisition programs, then test the mixed operator trajectories.

FRAME: readout
OFF-FRAME: rational vector measurements through calibrated mixtures
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_carillon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turn an inferred measurement code into successive new inputs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software readout on archive-derived matrices
"""
import json
from resource import RUSAGE_SELF, RUSAGE_CHILDREN, getrusage
import sys
from time import process_time, monotonic

from audit_graft import ROOT, digest, pack, envelope, transition, open_record, seal
from carillon import Synth, exact, WIDTH
from carillon_measure import N, BLOCKS, archive, gains, simulate

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/066.plan.json'
PIN = '8deab537a2f0f78dfbcf85770c80b483d5e6acd2dc5b94013c06525a4a4cac27'
KIND = 'compass.carillon.v1'


def plan_device(k, seed):
    cal = gains(k, seed)
    machine = Synth(cal)
    state = machine.learn(True)
    cold = Synth(json.loads(pack(cal))).learn(True)
    assert state == cold
    no_reuse = Synth(cal).learn(False)
    competitors = [('live', state['code']), ('separate', [machine.one]),
                   ('cut', no_reuse['code']), *machine.series()]
    winners, counts = {}, {}
    verified = {}
    for label, code in competitors:
        pieces = machine.price(code)
        price = sum(c for _, c in pieces)
        counts.setdefault(label, []).append(price)
        for block, cost in pieces:
            key = (tuple(block), cost)
            if key not in verified:
                verified[key] = exact(cal, block, cost)
        if label not in winners or price < winners[label]['cost']:
            winners[label] = dict(cost=price, code=code)
    best = min((s for s in winners if s != 'live'), key=lambda s: winners[s]['cost'])
    designs = [verified[tuple(block), cost] for block, cost in machine.price(state['code'])]
    # Delete the parent graph and use only the exponents.
    assert [exact(cal, list(block), cost) for block, cost in
            Synth(cal).price(list(state['code']))] == designs
    print(seed, 'live separate cut power graded', [w['cost'] for w in winners.values()],
          'depths', state['depths'], 'program', state['code'], flush=True)
    return dict(k=k, seed=seed, calibration=cal, proposal=state, cut=no_reuse,
                designs=designs, price=counts, best=best, winners=winners, checked=len(verified))


def score(devices, results):
    def arm(candidate):
        costs = [48+BLOCKS*device['winners']['live' if candidate else device['best']]['cost']
                 for device in devices]
        return dict(value=sum(costs), costs={'devices': len(devices), 'exposures per device': max(costs),
                                             'blocks per device': BLOCKS})
    return dict(candidate=arm(True), baseline=arm(False), signal=min(s['transitions'] for s in results),
                noise=0, valid=True, uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    cpu, wall = process_time(), monotonic()
    panels = {'control': (2, [6600])}
    for k, key in enumerate(json.loads(PLAN.read_bytes())['holdouts'], 3):
        seed = int(key.split('-')[-1])
        panels[key] = k, list(range(seed, seed+3))
    data = {name: [plan_device(k, seed) for seed in seeds] for name, (k, seeds) in panels.items()}
    payload = json.loads(pack(dict(plan=PIN, panels=data)))
    packet = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'seal before matrix access')
    sealed = open_record(packet, digest(packet), KIND)
    assert sealed == payload
    seal('carillon.holo', packet, mode == 'record')
    print('compile cpu', process_time()-cpu, flush=True)
    size = sum((k+1)*len(seeds) for k, seeds in panels.values())*N*N
    source, paths = archive(size)
    pos = 0
    rows, observations = {}, {}
    for name in panels:
        devices = sealed['panels'][name]
        results = []
        for device in devices:
            end = pos+(device['k']+1)*N*N
            output = simulate(source[pos:end], device['calibration'], device['designs'])
            pos = end
            results.append(output)
            print('device', device['seed'], 'certified', output['transitions'],
                  'cpu', process_time()-cpu, flush=True)
            assert process_time()-cpu < 900
        observations[name] = results
        if name != 'control':
            rows[name] = score(devices, results)
    assert pos == size
    record = dict(paths=paths, archive=digest(source), design=digest(packet), panels=observations)
    pairs = dict(plan_sha256=PIN, trials=['carillon'], rows=rows)
    seal('carillon_ledger.json', pack(record)+b'\n', mode == 'record')
    seal('carillon_pairs.json', pack(pairs)+b'\n', mode == 'record')
    print('cpu', process_time()-cpu, 'children', getrusage(RUSAGE_CHILDREN).ru_utime,
          'wall', monotonic()-wall, 'RSS', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
