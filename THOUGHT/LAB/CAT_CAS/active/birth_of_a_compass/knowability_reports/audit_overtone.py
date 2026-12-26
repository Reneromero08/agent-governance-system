"""Check the sealed choices and construct an exact obstruction outside both panels.

FRAME: readout
OFF-FRAME: numerical spectral returns on CatOS and EigenBuddy
CARRIER: software_orbit
REPRO: bash overtone.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer an internal operation between unfinished searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: investigator supplies grammar and scalar readout, no hardware claim
"""
from collections import Counter
from fractions import Fraction as Q
from hashlib import sha256
import json
from math import sqrt
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read(name):
    return json.loads((HERE/('overtone_'+name+'.json')).read_bytes())


def f(x):
    return (x-2)**2


def pair_path(m, v):
    result = [m]
    for _ in range(4):
        m, v = f(m)+v, 4*f(m)*v
        result.append(m)
    return result


def collision(model):
    # h^2 = 32/35, m = 2+h/4. Centered pair +/-sqrt(2)h,
    # centered triple h,h,-2h. All raw squared traces lie in [0,4].
    # Work in exact rationals from time one onward. For the pair,
    # the first mean is (1/16+2) h^2 and variance 4(h/4)^2 * 2 h^2.
    s = Q(32, 35)
    assert 0 < s < 1 and Q(3,2)**2 > 2
    u, v = 33*s/16, s*s/2
    a = pair_path(u, v)[:4]
    # Independently average the individual trajectories of the triple.
    r = [25*s/16, 25*s/16, 49*s/16]
    b = []
    for _ in range(4):
        b.append(sum(r)/3)
        r = list(map(f, r))
    assert a[:3] == b[:3] and a[3] != b[3]
    assert a[3]-b[3] > Q(1, 100)
    assert a[3]-b[3] > (2+a[3]+b[3])/10**6
    # The pair's third centered moment is zero. For the triple it
    # is -2h^3. Power three changes the answer by that same amount.
    assert 4*s**3 > 3
    import overtone
    j, predicted, forecast = overtone.forecast(model, 2+sqrt(s)/4, float(u))
    assert j in (2, 3) and overtone.close(predicted, float(b[j-1]), 1e-7)
    assert overtone.close(forecast, float(a[-1]), 1e-6)
    assert not overtone.close(forecast, float(b[-1]), 1e-6)
    print('same powers 1,2,4,8. Last three common means', *a[:3])
    print('power 16 pair', a[-1], 'triple', b[-1], 'gap', float(a[-1]-b[-1]), 'check time', j)


def audit():
    import numpy as np
    from overtone_lab import panel, certify_lean_source
    cert = certify_lean_source((HERE/'OvertoneCollision.lean').read_text())
    assert cert.passed and cert.status == 'lean_kernel_verified', cert.compiler_output
    print(cert.status, cert.compiler_output)
    records, hashes, gate = read('records'), read('choices'), read('gate')
    models = records['learning']['bank']['models']
    assert models['candidate'] == models['repeat']
    assert models['candidate'] == dict(op=[-2,3], correction=[4,[2,3]], searched=16)
    assert records['learning']['noise'] == 0
    collision(models['candidate'])
    for label, p in records['panels'].items():
        rows = p['actions']
        bank = [{k:r[k] for k in ('first','seen','choices')} for r in rows]
        code = json.dumps(bank, sort_keys=True, separators=(',',':'), allow_nan=False)
        assert sha256(code.encode()).hexdigest() == hashes[label]
        matrices, health = panel(int(label.split('-')[-1]))
        assert health == p['health'] and len(rows) == len(matrices) == 96
        tally = {a:Counter() for a in p['utility']}
        saved, worst, spread = [], 0., 0.
        for i, (row, blocks) in enumerate(zip(rows, matrices)):
            # Diagonal spectral sum, independent of the scoring matrix powers.
            vals = np.linalg.eigvals(blocks).astype(complex)
            ref = [float(np.mean(np.sum(vals**k, axis=1)**2).real) for k in (1,2,4,8,16)]
            x,y = row['first']
            z = row['gold']
            obs = [x,y,row['seen']['2'],row['seen']['3'],z]
            worst = max(worst, max(abs(u-v) for u,v in zip(ref,obs)))
            var = np.var(np.sum(vals, axis=1).real**2)
            spread = max(spread, float(abs(y-f(x)-var)))
            assert row['size'] == len(blocks)
            if len(blocks) < 3:
                assert abs(pair_path(x, y-f(x))[-1]-z) <= 1e-6*(1+abs(z))
            for name, decision in row['choices'].items():
                out = decision[3] if decision else None
                if decision and name != 'triple':
                    t, pred, answer, _ = decision
                    actual = obs[t]
                    issue = abs(actual-pred) <= (1+abs(actual))/10**7
                    assert out == (answer if issue else None)
                kind = 'skip' if out is None else ('hit' if abs(out-z) <= (1+abs(z))/10**6 else 'miss')
                assert row['outcome'][name] == kind
                tally[name][kind] += 1
                tally[name][kind+str(len(blocks))] += 1
            if len(blocks)==2 and row['outcome']['candidate']=='hit' and all(
                    row['outcome'][k]!='hit' for k in ('whole','remove','scrambled')):
                saved.append(i)
        assert worst < 1e-10 and spread < 1e-10
        scores = {k:c['hit']-c['miss'] for k,c in tally.items()}
        assert scores == p['utility'] and p['rescued'] == saved
        c = tally['candidate']
        assert (c['hit1'],c['hit2'],c['skip3']) == (32,32,32)
        g = gate['rows'][label]
        assert g['signal'] == len(saved) == 32
        assert g['baseline']['value'] == max(s for k,s in scores.items() if k!='candidate') == 96
        assert g['candidate']['value'] == scores['candidate'] == 64
        print(label, 'max spectral deviation', worst, 'max variance deviation', spread)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('assertions required')
    audit()
