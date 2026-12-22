"""Seal coherent probe policies before independent wave acquisition.

FRAME: readout
OFF-FRAME: balanced optical contrast on paired holomorphic form predictions
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_octant.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer a learned elimination update to experimental design
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software comparisons on certified complex disks
"""
import importlib.util
import json
from math import isqrt
from resource import getrusage, RUSAGE_SELF
import sys
from time import process_time, monotonic

from flint import ctx, arb, acb
from audit_graft import ROOT, digest, pack, envelope, transition, open_record, seal
from geometry import move
from octant import CAL, Q, directions, recover, plan, table, dot

PIN = '6bd65c8a1e564fe3106ca1e2b86f29db4bba36d1d40130df5f725b0f54f6a539'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/067.plan.json'
KIND = 'compass.octant.v1'


def load_source(name, pin):
    path = ROOT.parent/'automorphic_instruments/blind_projection'/(name+'.py')
    assert digest(path.read_bytes()) == pin
    spec = importlib.util.spec_from_file_location('octant_'+name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def response(z, w, p):
    a, b, c = p
    u, v = z
    x, y = w
    return a*(u*u+v*v-x*x-y*y)+2*b*(u*x+v*y)+2*c*(v*x-u*y)


def build(model, d, rule):
    roots, rows = model.candidates(d)
    observations, centers, radii = [], [], []
    for values in rows:
        (z, rz), (w, rw) = [model.disk(d, n, values) for n in (1, 16)]
        centers.append((z, w))
        radii.extend([rz, rw])
        readings = [response(z, w, p) for p in CAL]
        assert readings == [response((-z[1], z[0]), (-w[1], w[0]), p) for p in CAL]
        observations.append(readings)
    points = recover(rule, observations)
    for ((u, v), (x, y)), point in zip(centers, points, strict=True):
        assert point == (u*u+v*v-x*x-y*y, 2*(u*x+v*y), 2*(v*x-u*y))
    norm = max(dot(z, z)+dot(w, w) for z, w in centers)
    height, radius = isqrt(norm-1)+1, max(radii)
    e = 4*height*radius+4*radius*radius
    initial, once, twice = directions(rule, points)
    all_dirs = initial+once+twice
    baseline, fixed0 = table(points, initial, e, len(initial))
    live, fixed1 = table(points, all_dirs, e, len(initial))
    assert max(fixed0[0], fixed1[0]) < 10**30
    a, b = plan(points, baseline, e, baseline), plan(points, live, e, baseline)
    assert b['bill'] <= a['bill'] <= fixed0[0] and b['bill'] <= fixed1[0]
    print('weight', d*12, 'menus', len(initial), len(once), len(twice),
          'live/base/fixed', b['bill'], a['bill'], fixed1[0], flush=True)
    return dict(d=d, roots=roots, centers=centers, radius=radius, e=e, readings=observations,
                sizes=[len(initial), len(once), len(twice)], directions=digest(pack(all_dirs)),
                bits=max(abs(x).bit_length() for p in all_dirs for x in p),
                base=a, live=b, fixed_base=fixed0, fixed_live=fixed1)


def route(z, w, err, policy):
    # Independent T3 computation. Evaluate directly in physical units.
    u, v, x, y = z.real, z.imag, w.real, w.imag
    noise = 4*err*(abs(z)+abs(w))+4*err**2
    path, prices, slack = [], [], []
    while isinstance(policy, dict):
        a, b, c = policy['p']
        contrast = (a*(u*u+v*v-x*x-y*y)+2*b*(x*u+y*v)+2*c*(x*v-y*u))
        dist = (contrast-arb(policy['twice'])/(2*Q*Q))/arb(a*a+b*b+c*c).sqrt()
        n = policy['n']
        robust = abs(dist)-noise-arb(1)/n
        assert robust > 0
        slack.append(int((robust*Q).lower().floor().unique_fmpz()))
        prices.append(n)
        packet, stamp = move(pack(int(dist > 0)))
        assert stamp['restored']
        bit = json.loads(packet)
        path.append(bit)
        policy = policy['high' if bit else 'low']
    return dict(identity=policy, path=path, prices=prices, slack=slack)


def grade(waves, panel):
    d = panel['d']
    terms = waves.weights(d)
    records = []
    for _, coeff in waves.forms(d):
        (z, ez), (w, ew) = [waves.gas(coeff, n, terms) for n in (1, 16)]
        runs = {arm: route(z, w, max(ez, ew), panel[arm]['tree']) for arm in ('base', 'live')}
        [identity] = [i for i, root in enumerate(panel['roots']) if abs(coeff[2]*2**180-root) < 2]
        for result in runs.values():
            assert identity == result['identity'] and len(result['prices']) <= (d-1).bit_length()
        for (center, value, error) in zip(panel['centers'][identity], (z, w), (ez, ew), strict=True):
            assert abs(value-acb(*center)/Q)+error < arb(panel['radius'])/Q
        records.append(runs)
    for arm in ('base', 'live'):
        assert sorted(x[arm]['identity'] for x in records) == list(range(d))
        assert sum(sum(x[arm]['prices']) for x in records) == panel[arm]['bill']
    return records


def intervention(tree):
    if isinstance(tree, int):
        return 0
    return (int(tree['n'] < tree['replacement'])
            + intervention(tree['low']) + intervention(tree['high']))


def score(panels, ledgers):
    def arm(label):
        n = sum(p[label]['bill'] for p in panels)
        base = sum(p['base']['bill'] for p in panels)
        paths = [rec[label]['prices'] for rows in ledgers for rec in rows]
        return dict(value=(n*10000+base-1)//base,
                    costs={'forms': len(paths), 'depth per form': max(map(len, paths)),
                           'precision per question': max(map(max, paths))})
    return dict(candidate=arm('live'), baseline=arm('base'), valid=True, noise=0, uncertainty=0,
                signal=sum(intervention(p['live']['tree']) for p in panels))


def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    cpu, wall = process_time(), monotonic()
    ctx.prec, ctx.threads = 2048, 1
    packet = (ROOT/'thimble.holo').read_bytes()
    rule = open_record(packet, '9a89dc728dceccb8fd2aab591e7a4dd7dfd46b57562021f2658578e189101563',
                       'compass.thimble.v1')['full']['winner']
    model = load_source('model', 'c139855c9f35c5d48bef9adea7d9ddb43416cb98ef25f75320a69e8bb40772ac')
    assert model.Q == Q
    forecasts = []
    for d in (9, 10, 11, 12):
        forecasts.append(build(model, d, rule))
        assert process_time()-cpu < 900
    payload = json.loads(pack(dict(plan=PIN, parent=digest(packet), forecasts=forecasts)))
    raw = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'freeze before T3')
    seal('octant.holo', raw, mode == 'record')
    sealed = open_record(raw, digest(raw), KIND)
    assert payload == sealed
    print('plan cpu', process_time()-cpu, flush=True)
    waves = load_source('waves', 'c5126756eec8f17fb24e4322b16abaa65e2b4644252c73b4157f4e5b23d64eb8')
    panels = sealed['forecasts']
    results = [grade(waves, p) for p in panels]
    assert process_time()-cpu < 900
    pairs = {label: score(panels[2*i:2*i+2], results[2*i:2*i+2])
             for i, label in enumerate(json.loads(PLAN.read_bytes())['holdouts'])}
    print(pairs)
    seal('octant_ledger.json', pack(dict(seal=digest(raw), panels=results))+b'\n', mode == 'record')
    seal('octant_pairs.json', pack(dict(plan_sha256=PIN, trials=['octant'], rows=pairs))+b'\n', mode == 'record')
    print('CPU', process_time()-cpu, 'elapsed', monotonic()-wall, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss)


if __name__ == '__main__':
    main(sys.argv[1])
