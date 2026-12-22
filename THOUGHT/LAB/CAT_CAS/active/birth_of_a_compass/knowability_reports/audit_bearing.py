"""Seal decisions before evaluating informational necessity.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bearing.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, test informational necessity between discoveries in anonymous image processing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import json
import sys
from resource import RUSAGE_SELF, getrusage
from time import monotonic, process_time
import numpy as np

from audit_graft import ROOT, digest, envelope, open_record, transition, seal
from climb_proof import extract_locked_skeleton, certify_lean_source, verify_repair_preserves_lock
from bearing import Panel, shapes, simulate
from verify_bearing import inspect, reference

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/045.plan.json'
PIN = 'ea9f54bb0a06014384659e2f4b1421dda67c934d72962f4077503c5e32fba8a5'
PARENT = 'c609207be5b5d058192538ef7ef24d69e5446afa26c3340cbf3c541047507244'
KIND = 'compass.bearing.v1'


def preflight():
    assert __debug__ and digest(PLAN.read_bytes()) == PIN
    for name, pin in {
        'BEARING_TEST.md':'1cd3f3c464752f813d3d264e4e8e6de4fa1c44388d4012b0cef5703058df20a1',
        'recourse.py':'b28aec90ba9b4930916ccb86605559cfe044058bf6bbd8fbfec51210924aa89a',
        'bytecode_library.json':'ed963b9408b41c8bee4a49005a59cb61001077fb8c87772d7fccee04474bf8a5',
        'feedback_verification.json':'7403f0cae34c045571f1ddc1d09e57d1dce859d580ae74db62bdffa7d3c45042',
        'byte_induction.py':'c2861cbb4c3216c0a62d321d5b8084cbe02dadbb2f9e8892ce094ff836459133'
    }.items():
        assert digest((ROOT/name).read_bytes()) == pin, name
    parent = open_record((ROOT/'recourse_discovery.holo').read_bytes(), PARENT,
                         'compass.recourse.discovery')
    programs = ['ab-', *json.loads((ROOT/'bytecode_library.json').read_bytes())['live']['macros'],
                *json.loads((ROOT/'feedback_verification.json').read_bytes())['live']['installed']]
    assert len(programs) == 6
    return json.loads(PLAN.read_bytes()), programs, parent['runs']['live']['book'][-1]


def proof():
    src = (ROOT/'Bearing.lean').read_text()
    lock, pin = extract_locked_skeleton(src)
    assert pin == '427dfb1c77d7eea353f0dbbbd18c1abd60eb12aa96bce82be20f3aac12a91e5c'
    assert not verify_repair_preserves_lock(lock, src.replace('asked cut :=', 'False :='))[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Bearing.") == 2
    return dict(status=result.status, lock=pin, proof=result.certificate_sha256,
                output=result.compiler_output, mutation='rejected')


def capture(g, codes, rule):
    panel = Panel(g, codes)
    policies, ceiling, branches = panel.plan(rule)
    paths = {}
    for name, p in policies.items():
        seq, events = panel.trajectory(p, export=name == 'live')
        paths[name] = seq.tobytes().hex()
        if name == 'live':
            receiver = events.tobytes().hex()
    rev = Panel(g, codes[::-1, ::-1])
    reverse = rev.plan(rule)[0]['live']
    paths['rename'] = rev.trajectory(reverse)[0][::-1].tobytes().hex()
    assert paths['live'] == paths['rename']
    return dict(graph=g, receiver=receiver, paths=paths, ceiling=ceiling, branches=branches)


def tally(plan, layouts):
    arms = {}
    for a in layouts[0]['arms']:
        rows = [layout['arms'][a] for layout in layouts]
        costs = dict(worlds=len(rows)*6**5, edge_purchases=sum(r['paid'] for r in rows),
                     per_world=max(r['peak'] for r in rows), calibration_pairs=65536,
                     partitions=sum(2**len(l['graph']) for l in layouts))
        assert all(costs[k] <= cap for k, cap in plan['caps'].items())
        arms[a] = dict(value=sum(r['value'] for r in rows), costs=costs)
    best = max(('entropy', 'collision', 'immediate', 'fixed'), key=lambda a: arms[a]['value'])
    signal = sum(l['signal'] for l in layouts)
    pair = dict(candidate=arms['live'], baseline=arms[best], signal=signal, noise=0,
                uncertainty=0, valid=signal >= plan['min_signal'])
    print('signal', signal, 'best', best, {a:v['value'] for a,v in arms.items()}, flush=True)
    return dict(layouts=layouts, best=best, arms=arms), pair


def main(record):
    clock, cpu = monotonic(), process_time()
    plan, programs, rule = preflight()
    theorem = proof()
    table, codes = simulate(programs)
    t1 = process_time()
    trials = {k:[capture(g, codes, rule) for g in shapes(m)]
              for m, k in enumerate(plan['holdouts'], 4)}
    assert list(map(len, trials.values())) == [3, 5]
    raw = envelope(KIND, trials, [transition({}, trials, 'project', 0)],
                   'freeze anonymous station questions and receiver predictions')
    seal('bearing.holo', raw, record)
    restored = open_record(raw, digest(raw), KIND)
    assert restored == json.loads(json.dumps(trials))
    t2 = process_time()
    direct, check_codes = reference()
    assert np.array_equal(table, direct) and np.array_equal(codes, check_codes)
    ledger = dict(theorem=theorem, signatures=codes.tolist(), programs=programs, rule=rule)
    pairs = dict(plan_sha256=PIN, trials=['bearing'], rows={})
    for k, panel in restored.items():
        ledger[k], pairs['rows'][k] = tally(plan, [inspect(r, check_codes) for r in panel])
    for name, obj in [('ledger', ledger), ('pairs', pairs)]:
        seal('bearing_'+name+'.json', (json.dumps(obj, sort_keys=True, separators=(',', ':'))+'\n').encode(), record)
    print('CPU setup', t1-cpu, 'plans + seal', t2-t1, 'audit', process_time()-t2,
          'elapsed', monotonic()-clock, 'KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    assert sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
