"""Independently replay the frozen Compass intervention forecasts and scores.

FRAME: readout
OFF-FRAME: blind forecasts of measured CatOS V4 interventions on archived releases
CARRIER: software_orbit
REPRO: from knowability_reports, OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B section_verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared experimental coordinates from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software responses, supplied hypothesis classes, no installed changes
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import torch

from audit_afterimage import HoloDriveV5, run
from audit_recast import FILE, HOME, NONCE, Verify, compact


SIMPLE = ('modal', 'nearest', 'forest', 'dense', 'sparse')
AFFINE = {'dense', 'sparse', 'dense_shared', 'sparse_shared'}
METHODS = set(SIMPLE) | AFFINE | {'candidate', 'unshared', 'zero', 'rotate', 'sham'}
WITNESSES = 256
MAX_DRAWS = 100_000


def read(name):
    def unique(pairs):
        data = dict(pairs)
        assert len(data) == len(pairs), f'duplicate key in {name}'
        return data

    return json.loads((HOME / f'{name}.json').read_bytes(), object_pairs_hook=unique)


def draw_bits(rng, width):
    return int.from_bytes(rng.bytes((width + 7) // 8), 'little') & ((1 << width) - 1)


def distinct_draws(seen, size, propose):
    accepted = []
    for _ in range(MAX_DRAWS):
        x, parents = propose()
        if x in seen:
            continue
        seen.add(x)
        accepted.append((x, parents))
        if len(accepted) == size:
            return accepted
    raise AssertionError('action stream exhausted its registered attempt limit')


def check_actions(case, train, challenge, old, train_rng, test_rng):
    width, nrows = case['k'], len(case['visible']['rows'])
    seen = set(old)
    assert {0, (1 << width) - 1} <= seen
    calibration = distinct_draws(seen, 2048, lambda: (draw_bits(train_rng, width), None))
    fresh = [x for x, _ in calibration]
    assert fresh == [int(x, 16) for x in train['fresh']]
    for key, size in [('inputs', width), ('outputs', nrows), ('order', len(seen))]:
        assert train[key] == train_rng.permutation(size).tolist(), (case['seed'], key)

    fair = distinct_draws(seen, WITNESSES, lambda: (draw_bits(test_rng, width), None))
    good = [x for x, y in old.items() if y == 0]
    assert len(good) >= 2

    def propose_splice():
        i, j = test_rng.choice(len(good), 2, replace=False)
        a, b = good[i], good[j]
        selector = draw_bits(test_rng, width)
        return (a & selector) | (b & ~selector), (a, b)

    splices = distinct_draws(seen, WITNESSES, propose_splice)
    actions = [x for x, _ in fair + splices]
    assert actions == [int(x, 16) for x in challenge['actions']]
    assert [parents for _, parents in splices] == [tuple(int(x, 16) for x in pair)
                                                  for pair in challenge['parents']]
    return fresh, actions


def evaluate(env, batch, actions):
    w, conditions, original = batch
    (u,) = conditions
    native_w = torch.from_numpy(w).double() / 65536
    for action in actions:
        patched = env.patch(action)
        y = run(patched, conditions, w, False)
        assert np.array_equal(run(patched, conditions, y, True), w), ('integer inverse', action)
        native_y = patched.step_forward(native_w, u)
        assert torch.equal(native_y, torch.from_numpy(y).double() / 65536), ('forward', action)
        assert torch.equal(patched.step_inverse(native_y, u), native_w), ('native inverse', action)
        changed = np.flatnonzero((y != original).any(axis=1))
        yield sum(1 << int(i) for i in changed)


def check_groups(forecasts, jobs, observed):
    positives = 0
    negatives = 0
    nrows = len(jobs)
    for response in observed:
        assert type(response) is int and 0 <= response < 1 << nrows
        positives |= response
        negatives |= response ^ ((1 << nrows) - 1)
    variable = {i for i in range(nrows) if (positives & negatives) >> i & 1}
    assert len(forecasts['variable']) == len(variable) and set(forecasts['variable']) == variable
    groups = forecasts['groups']
    members = [i for group in groups for i in group]
    assert all(groups) and len(members) == len(set(members))
    if forecasts['elected'] in AFFINE:
        assert set(members) == variable
    else:
        assert not groups
    if forecasts['elected'] in SIMPLE:
        assert all(len(group) == 1 for group in groups)
    pairs = [pair for group in groups for pair in combinations(group, 2)]
    true_pairs = sum(jobs[i] == jobs[j] for i, j in pairs)
    possible_pairs = sum(jobs[i] == jobs[j] for i, j in combinations(variable, 2))
    return Counter(pairs=len(pairs), true_pairs=true_pairs, possible_pairs=possible_pairs,
                   sharing=int(bool(pairs)))


def scores(predictions, actual, begin):
    end = begin + WITNESSES
    panel = actual[begin:end]
    pairs = list(zip(predictions[begin:end], panel, strict=True))
    return Counter(exact=sum(p == y for p, y in pairs),
                   wrong_bits=sum((p ^ y).bit_count() for p, y in pairs),
                   true_failures=sum(y.bit_count() for y in panel),
                   found_failures=sum((p & y).bit_count() for p, y in pairs),
                   any_failure=sum(bool(p) == bool(y) for p, y in pairs),
                   broken_actions=sum(map(bool, panel)),
                   exact_broken=sum(p == y and bool(y) for p, y in pairs))


def indexed(doc, senders):
    assert [case['seed'] for case in doc['cases']] == senders
    return {case['seed']: case for case in doc['cases']}


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    recast = read('recast_records')
    calibration = read('section_calibration')
    forecasts = read('section_forecasts')
    summaries = read('section_summary')['panels']
    gate = read('section_gate')['rows']
    assert sha256(FILE.read_bytes()).hexdigest() == recast['archive']
    cases = [c for panel in recast['panels'].values() for c in panel['cases']]
    assert Counter(c['family'] for c in cases) == {'ordinary': 6, 'analytic': 6}
    senders = [c['seed'] for c in cases]
    assert len(set(senders)) == 12
    train, challenge, answers = [indexed(doc, senders) for doc in
                                 (calibration, forecasts, read('section_answers'))]
    seeds = [doc['seed'] for doc in (calibration, forecasts)]
    assert all(type(seed) is int and 0 <= seed < 1 << 128 for seed in seeds)
    assert seeds[0] != seeds[1]
    train_rng, test_rng = map(np.random.default_rng, seeds)

    panels = {f'{family}-{stream}-103': {m: Counter() for m in sorted(METHODS)}
              for family in ('ordinary', 'analytic') for stream in ('new', 'splice')}
    grouping = {family: Counter() for family in ('ordinary', 'analytic')}
    assert set(panels) == set(summaries) == set(gate)
    historical = 0
    disk, _ = HoloDriveV5.mount(FILE, master_nonce=NONCE, full_audit=True)
    try:
        for c in cases:
            sender, family = c['seed'], c['family']
            fresh, future, supplied = train[sender], challenge[sender], answers[sender]
            issued = disk.get_slot('recoup', 'issued' + str(sender))
            assert issued == compact(c['issued']) and sha256(issued).hexdigest() == c['seal']
            old = {int(x, 16): y for x, y in c['issued']['responses'].items()}
            assert len(old) == len(c['issued']['responses'])
            historical += len(old)
            new_actions, test_actions = check_actions(c, fresh, future, old, train_rng, test_rng)
            env = Verify(c)
            batch = env.batch(c['visible'], 0, 8)
            assert old[0] == c['initial'] and old[env.total] == 0
            assert list(evaluate(env, batch, old)) == list(old.values()), ('historical', sender)
            assert list(evaluate(env, batch, new_actions)) == fresh['observed'], ('calibration', sender)
            actual = list(evaluate(env, batch, test_actions))
            assert actual == supplied['labels'], ('challenge', sender)

            grouping[family].update(check_groups(future, [j for j, _, _ in c['visible']['rows']],
                                                  list(old.values()) + fresh['observed']))
            predicted = future['predictions']
            assert set(predicted) == METHODS
            limit = 1 << len(batch[0])
            for method, values in predicted.items():
                assert len(values) == 2 * WITNESSES, (sender, method)
                assert all(type(p) is int and 0 <= p < limit for p in values), (sender, method)
            assert future['simple'] in SIMPLE and future['elected'] in set(SIMPLE) | AFFINE
            assert predicted['unshared'] == predicted[future['simple']]
            assert predicted['candidate'] == predicted[future['elected']]
            assert not any(predicted['zero'])
            for begin, stream in [(0, 'new'), (WITNESSES, 'splice')]:
                by_method = {m: scores(values, actual, begin) for m, values in predicted.items()}
                for m, counts in by_method.items():
                    panels[f'{family}-{stream}-103'][m].update(counts)
                print(sender, stream, {m: h['exact'] for m, h in by_method.items()}, flush=True)
    finally:
        disk.close()
    assert historical == 11235

    for panel, by_method in panels.items():
        exact = {m: counts['exact'] for m, counts in by_method.items()}
        summary, row = summaries[panel], gate[panel]
        assert exact == summary['exact'], (panel, 'exact counts')
        groups = grouping[panel.split('-')[0]]
        assert all(summary[k] == v for k, v in groups.items()), (panel, 'group counts')
        candidate = exact['candidate']
        baseline = max(exact[m] for m in (*SIMPLE, 'unshared', 'zero'))
        signal = max(0, candidate - max(exact['unshared'], exact['rotate']))
        assert (row['candidate']['value'], row['baseline']['value'], row['signal']) == (
            candidate, baseline, signal), (panel, 'gate scores')
        if row['valid']:
            assert exact['sham'] < candidate and groups['sharing'] >= 3
            assert 4 * groups['true_pairs'] >= 3 * groups['pairs']
        print(panel, 'exact', exact, 'groups', dict(groups),
              'missed pairs', groups['possible_pairs'] - groups['true_pairs'],
              'metrics', {m: dict(counts) for m, counts in by_method.items()}, flush=True)


if __name__ == '__main__':
    main()
