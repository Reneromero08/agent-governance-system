"""Post-score support checks and closed-form replay of the induced program.

FRAME: readout
OFF-FRAME: counterfactual activation patches at two frozen Eigen Buddy R3 vocabulary heads
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error fulcrum_proof.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use responses to synthesize an intervention outside the original attainable set
BRANCH_STATUS: OPEN
OFF_MOONSHOT: instructed token control with oracle targets, no language learning or hardware claim
"""
from fractions import Fraction as F
from math import factorial
import json
from pathlib import Path

import torch
import numpy as np

from climb_proof import ROOT, extract_locked_skeleton, verify_repair_preserves_lock, certify_lean_source
from audit_fulcrum import base, adapter, multi, digest, KIND, PIN, open_record


def support(w, ids):
    # 2^-26 floor grid. Each centered coordinate errs by at most one grid step.
    d, v = w.shape
    assert (d, v) == (32, 248000) and np.max(abs(w)) < 2
    grid = 2**26
    low = np.floor(grid*w).astype(np.int64)
    # Absolute sum at most 32 * (4 * 248000 * 2^26 + 248000) < 2^63.
    total = np.abs(v*low-low.sum(axis=1)[:, None]).sum(axis=0)+v*d
    den = grid*v
    count = int(np.sum(total*5 < 42*den))
    assert np.all(total[ids]*5 < 42*den)
    return count, 12.4-float(max(total[ids]))/den, 12.4-float(max(total))/den


def direct(w, ids, gain, cut):
    # Independently transcribed from the sealed program. Operate one token at a time.
    def u(x):
        return x*(np.sqrt(32)/np.linalg.norm(x))
    center = w.mean(axis=1)
    results = []
    for y in ids:
        t = u(w[:, y]-center)
        x = t.clip(-1, 1)
        losses = []
        for i in range(4):
            z = gain*(x @ w)
            p = np.exp(z-z.max())
            losses.append(float(np.log(p.sum())+z.max()-z[y]))
            if i == 1:
                x = x+u(x)/8
            elif i in (0, 2):
                b = 0 if cut else u(w@(p/p.sum())-center)
                x = x+u(t-b)/16
            x = x.clip(-1, 1)
        results.append(losses)
    return np.array(results).T


def proof():
    src = (ROOT/'Fulcrum.lean').read_text()
    lock, key = extract_locked_skeleton(src)
    assert key == '3fb4782c3ed769b999bbd21ee83d20e46fde9adafead5ac92fc8cec4838cd86b'
    assert lock.count('<PROOF_SLOT:') == 2
    bad = src.replace('4 < loss', '5 < loss')
    assert bad != src and not verify_repair_preserves_lock(lock, bad)[0]
    result = certify_lean_source(src, original_locked_source=lock)
    assert result.passed and result.status == 'lean_kernel_verified'
    assert result.compiler_output.count("'Fulcrum.") == 2 and 'sorry' not in result.compiler_output
    print(result.status, result.certificate_sha256, result.compiler_output)

@torch.no_grad()
def verify():
    torch.set_num_threads(1)
    # Tail from 1/9! has successive ratios at most 1/10.
    e_hi = sum(F(1, factorial(k)) for k in range(9))+F(10, 9*factorial(9))
    assert e_hi**62 < 248000**5
    old = ROOT/'ochre_test.json'
    assert digest(old.read_bytes()) == 'd13948810b5107d3991f67e31f69fd8aefe7c157afd80c18a7ff2985466357c1'
    for group in json.loads(old.read_bytes())['families'].values():
        for item in group:
            assert sum(F(c)**2 for pair in item['row'] for c in pair) < F(357, 1000)
    raw = (ROOT/'fulcrum_test.json').read_bytes()
    assert digest(raw) == 'd8f1027ebe29b2ed638969dd65fa34dc287ed500cefa1a096d2da102a3c4f50b'
    data = json.loads(raw)
    program = open_record((ROOT/'fulcrum.holo').read_bytes(), data['holo'], KIND)
    assert program['plan'] == PIN
    assert program['trace']['program'] == [
        ['target', 'zero', 'rms', 1.], ['target', 'mean', 'rms', 1/16],
        ['previous', 'zero', 'rms', 1/8], ['target', 'mean', 'rms', 1/16]]
    pairs = json.loads((ROOT/'fulcrum_pairs.json').read_bytes())
    assert pairs['plan_sha256'] == PIN
    original = data['original']
    w = base.ComplexVocabLM(seed=0).w_out
    assert base.sha256_tensors([w]) == original['head']
    print('seed 0 certified, requested floor, global floor', support(w.double().numpy(), original['ids']))
    for family, batch in data['families'].items():
        row = pairs['rows'][family]
        assert len(batch['items']) == 4
        scores = {}
        errors = []
        for k, item in enumerate(batch['items']):
            info = item['info']
            seed = int(family.split('-')[-1])+k
            assert seed == info['seed']
            if '-v2-' in family:
                w = adapter.CatalyticForwardAdapterV2(seed=seed).w_out
                ids = sorted({t for s in multi.build_multitoken_dataset(seed)[1] for t in s[1:]})
            else:
                w = base.ComplexVocabLM(seed=seed).w_out
                ids = sorted({y for _, y in base.build_code_token_dataset(seed)[1]})
            assert ids == info['ids'] and base.sha256_tensors([w]) == info['head']
            mat = w.double().numpy()
            print(seed, support(mat, ids))
            for key, arm in item['trials'].items():
                attempted = np.array(arm['attempted'])
                assert attempted.shape == (4, len(ids))
                if key in ('live', 'cut'):
                    check = direct(mat, ids, info['gain'], key == 'cut')
                    errors.append(float(abs(check-attempted).max()))
                assert np.max(abs(attempted.min(axis=0)-arm['ce'])) < 1e-8
                scores.setdefault(key, []).append(attempted.min(axis=0).mean())
        means = {k:np.mean(v) for k,v in scores.items()}
        best = min((k for k in means if k not in ('live','cut')), key=means.get)
        assert len(scores) == 44 and best == batch['rival'] and max(errors) < 1e-8
        assert abs(row['baseline']['value']-means[best]) < 1e-8
        assert abs(row['candidate']['value']-means['live']) < 1e-8
        assert abs(row['signal']-(means['cut']-means['live'])) < 1e-8
        def misses(name):
            return {(i['info']['seed'], y) for i in batch['items']
                    for y, ce in zip(i['info']['ids'], i['trials'][name]['ce'], strict=True)
                    if ce >= 4}
        n = sum(len(i['info']['ids']) for i in batch['items'])
        failed = misses('live')
        assert failed == misses(best) == misses('direct_rms')
        assert (n, n-len(failed)) == ((100, 96) if '-v2-' in family else (18, 17))
        assert all(failed <= misses(k) for k in scores)
        print('hits', n-len(failed), 'of', n, 'misses', sorted(failed))
        print('reconstruction', family, best, max(errors))


if __name__ == '__main__':
    assert __debug__
    proof()
    verify()
