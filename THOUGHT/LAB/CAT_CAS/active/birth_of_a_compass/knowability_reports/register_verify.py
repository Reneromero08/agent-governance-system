"""Independently audit the frozen Gate 104 draws, outcomes, and scores.

FRAME: readout
OFF-FRAME: exact replay of measured interventions on archived CatOS releases
CARRIER: software_orbit
REPRO: from knowability_reports, OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 "$(git rev-parse --show-toplevel)/.venv-linux/bin/python" -B register_verify.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a common representation from consequences alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software responses at fixed inputs and releases
"""

from collections import Counter
from hashlib import sha256
from itertools import combinations
import json

import numpy as np
import torch

from audit_recast import FILE, HOME, NONCE, HoloDriveV5, Verify, compact
from section_map import load as load_section
from section_verify import evaluate, indexed, read


PLAN = HOME.parents[3] / '_research/gates/compass-counterfactual/104.plan.json'
TRIAL = 'register-104-once'
PANEL_SIZE = 256
DRAW_CAP = 100_000
BASELINES = ('old', 'private', 'modal', 'nearest', 'forest', 'dense', 'sparse',
             'dense_shared', 'sparse_shared', 'unshared', 'zero')
INTERVENTIONS = ('private', 'delete', 'rotate')
METHODS = set(BASELINES) | set(INTERVENTIONS) | {'candidate', 'sham'}
SAVED_METRICS = ('exact', 'wrong_bits', 'broken_called_safe', 'safe_called_broken', 'exact_broken')


def draw_stream(rng, width, seen, successful=None):
    actions, parents = [], []
    byte_width = (width + 7) // 8
    mask = (1 << width) - 1
    for _ in range(DRAW_CAP):
        if successful is not None:
            i, j = rng.choice(len(successful), size=2, replace=False)
            left, right = successful[i], successful[j]
        selector = int.from_bytes(rng.bytes(byte_width), 'little') & mask
        action = selector if successful is None else (left & selector) | (right & ~selector)
        if action in seen:
            continue
        seen.add(action)
        actions.append(action)
        if successful is not None:
            parents.append((left, right))
        if len(actions) == PANEL_SIZE:
            return actions, parents
    raise AssertionError('the stream exhausted its registered draw cap')


def check_draw(rng, sender, historic, calibration, previous, forecast):
    width = sender['k']
    calibration_actions = {int(x, 16) for x in calibration['fresh']}
    previous_actions = {int(x, 16) for x in previous['actions']}
    seen = set(historic) | calibration_actions | previous_actions
    assert len(calibration_actions) == len(calibration['fresh']) == 2048
    assert len(previous_actions) == len(previous['actions']) == 2 * PANEL_SIZE
    assert len(seen) == len(historic) + 2048 + 2 * PANEL_SIZE
    assert all(0 <= action < 1 << width for action in seen)
    successful = [action for action, reply in historic.items() if reply == 0]
    assert len(successful) >= 2
    fair, _ = draw_stream(rng, width, seen)
    splices, parents = draw_stream(rng, width, seen, successful)
    actions = fair + splices
    assert actions == [int(x, 16) for x in forecast['actions']], ('draw', sender['seed'])
    assert parents == [tuple(int(x, 16) for x in pair) for pair in forecast['parents']], (
        'parents', sender['seed'])
    return actions


def check_native_controls(env, batch, expected):
    weights, (conditions,), original = batch
    native_w = torch.from_numpy(weights).double() / 65536
    target = torch.from_numpy(original).double() / 65536
    for action, reply in [(0, expected), (env.total, 0)]:
        patched = env.patch(action)
        output = patched.step_forward(native_w, conditions)
        assert torch.equal(patched.step_inverse(output, conditions), native_w)
        changed = (output != target).any(dim=1).nonzero().flatten().tolist()
        assert sum(1 << i for i in changed) == reply, ('native control', action)


def check_active(jobs, observations, groups):
    row_mask = (1 << len(jobs)) - 1
    positive, negative = 0, 0
    for response in observations:
        assert type(response) is int and 0 <= response <= row_mask
        positive |= response
        negative |= response ^ row_mask
    variable = {i for i in range(len(jobs)) if (positive & negative) >> i & 1}
    pairs = set()
    for group in groups:
        assert len(group) >= 2 and len(group) == len(set(group))
        assert all(type(i) is int and i in variable for i in group)
        pairs.update(combinations(sorted(group), 2))
    return Counter(sharing=int(bool(pairs)), pairs=len(pairs),
                   true_pairs=sum(jobs[i] == jobs[j] for i, j in pairs),
                   possible_pairs=sum(jobs[i] == jobs[j] for i, j in combinations(variable, 2)))


def score(actual, prediction, candidate):
    counts = Counter(exact=0, any_correct=0, found=0, false_alarms=0, exact_broken=0,
                     broken_called_safe=0, safe_called_broken=0, wrong_bits=0,
                     candidate_only=0, rival_only=0)
    for actual_mask, predicted_mask, candidate_mask in zip(actual, prediction, candidate, strict=True):
        correct = predicted_mask == actual_mask
        candidate_correct = candidate_mask == actual_mask
        counts['exact'] += correct
        counts['any_correct'] += bool(actual_mask) == bool(predicted_mask)
        counts['found'] += (actual_mask & predicted_mask).bit_count()
        counts['false_alarms'] += (predicted_mask & ~actual_mask).bit_count()
        counts['exact_broken'] += correct and bool(actual_mask)
        counts['broken_called_safe'] += bool(actual_mask) and not predicted_mask
        counts['safe_called_broken'] += not actual_mask and bool(predicted_mask)
        counts['wrong_bits'] += (actual_mask ^ predicted_mask).bit_count()
        counts['candidate_only'] += candidate_correct and not correct
        counts['rival_only'] += correct and not candidate_correct
    return counts


def check_scores(saved, methods):
    expected = {m: {k: counts[k] for k in SAVED_METRICS} for m, counts in methods.items()}
    assert saved == expected, 'saved prediction metrics'


def check_panel(key, methods, groups, row, summary, bill, plan, controls_ok):
    exact = {m: counts['exact'] for m, counts in methods.items()}
    assert summary['exact'] == exact, (key, 'summary scores')
    check_scores(summary['methods'], methods)
    for field in ('sharing', 'pairs', 'true_pairs'):
        assert summary[field] == groups[field], (key, field)
    candidate = exact['candidate']
    rival = max(BASELINES, key=exact.get)
    assert rival == summary['best']
    margin = candidate - exact[rival]
    signal = max(0, candidate - max(exact[m] for m in INTERVENTIONS))
    assert (row['candidate']['value'], row['baseline']['value'], row['signal']) == (
        candidate, exact[rival], signal), (key, 'gate scores')
    assert row['uncertainty'] == row['noise'] == 0
    assert row['candidate']['costs'] == row['baseline']['costs'] == bill, (key, 'costs')
    valid = controls_ok and candidate > exact['sham'] and groups['sharing'] >= 3
    assert row['valid'] is valid, (key, 'active structure or control status')
    eligible = (valid and margin >= plan['min_effect'] and signal >= plan['min_signal']
                and all(bill[k] <= cap for k, cap in plan['caps'].items()))
    print(key, 'rival', rival, 'margin', margin, 'signal', signal, 'eligible', eligible,
          'groups', dict(groups), 'metrics', {m: dict(counts) for m, counts in methods.items()},
          flush=True)
    return eligible


@torch.no_grad()
def main():
    if not __debug__:
        raise RuntimeError('verification requires assertions')
    assert torch.get_num_threads() == 1
    plan_raw = PLAN.read_bytes()
    plan = json.loads(plan_raw)
    gate = read('register_gate')
    summary = read('register_summary')['panels']
    fit_cost = read('register_cost')
    judge_cost = read('register_judge_cost')
    programs = read('register_programs')
    draw = read('register_draw')
    assert gate['plan_sha256'] == sha256(plan_raw).hexdigest()
    assert gate['trials'] == [TRIAL] and plan['trial_limit'] == 1
    recast = read('recast_records')
    assert sha256(FILE.read_bytes()).hexdigest() == recast['archive']
    cases = [c for panel in recast['panels'].values() for c in panel['cases']]
    family_sizes = Counter(c['family'] for c in cases)
    assert family_sizes == {'ordinary': 6, 'analytic': 6}
    senders = [c['seed'] for c in cases]
    assert len(set(senders)) == len(programs) == 12
    controls_ok = all(p['denied'] is True and p['negative'] == 0 for p in programs)
    calibration_doc, previous_doc, forecasts, answers = [read(name) for name in (
        'section_calibration', 'section_forecasts', 'register_forecasts', 'register_answers')]
    training, previous, challenges, actual = [indexed(doc, senders) for doc in (
        calibration_doc, previous_doc, forecasts, answers)]
    seed = forecasts['seed']
    assert type(seed) is int and 0 <= seed < 1 << 128 and seed == draw['seed']
    assert seed not in {calibration_doc['seed'], previous_doc['seed']}
    assert forecasts['programs'] == draw['programs'] == sha256(
        (HOME / 'register_programs.json').read_bytes()).hexdigest()
    rng = np.random.default_rng(seed)
    old_models = load_section()
    assert set(old_models) == set(senders)

    panels = {key: {m: Counter() for m in sorted(METHODS)} for key in plan['holdouts']}
    assert set(panels) == set(gate['rows']) == set(summary)
    details = {key: indexed({'cases': summary[key]['details']},
                            [c['seed'] for c in cases if key.startswith(c['family'] + '-')])
               for key in panels}
    grouping = {family: Counter() for family in family_sizes}
    broken_counts = Counter()
    historical_counts = Counter()
    calibration_counts = Counter()
    challenge_counts = Counter()
    control_counts = Counter()
    disk, _ = HoloDriveV5.mount(FILE, master_nonce=NONCE, full_audit=True)
    try:
        for c in cases:
            sender, family = c['seed'], c['family']
            fresh, forecast = training[sender], challenges[sender]
            issued = disk.get_slot('recoup', 'issued' + str(sender))
            assert issued == compact(c['issued']) and sha256(issued).hexdigest() == c['seal']
            history = {int(x, 16): y for x, y in c['issued']['responses'].items()}
            assert len(history) == len(c['issued']['responses'])
            historical_counts[family] += len(history)
            actions = check_draw(rng, c, history, fresh, previous[sender], forecast)
            assert len(fresh['observed']) == len(fresh['fresh'])
            calibration_counts[family] += len(fresh['observed'])

            env = Verify(c)
            batch = env.batch(c['visible'], 0, 8)
            assert history[0] == c['initial'] and history[env.total] == 0
            check_native_controls(env, batch, history[0])
            control_counts[family] += 2
            replayed = list(evaluate(env, batch, actions))
            assert replayed == actual[sender]['labels'], ('challenge answers', sender)
            challenge_counts[family] += len(replayed)

            jobs = [j for j, _, _ in c['visible']['rows']]
            active = check_active(jobs, list(history.values()) + fresh['observed'], forecast['active'])
            grouping[family].update(active)
            predictions = forecast['predictions']
            assert set(predictions) == METHODS
            limit = 1 << len(jobs)
            for method, masks in predictions.items():
                assert len(masks) == 2 * PANEL_SIZE, (sender, method)
                assert all(type(p) is int and 0 <= p < limit for p in masks), (sender, method)
            assert not any(predictions['zero'])
            assert predictions['unshared'] == predictions[previous[sender]['simple']]
            old_model = old_models[sender]
            assert old_model.name == previous[sender]['elected']
            assert predictions['old'] == [old_model.predict(action) for action in actions], (
                'frozen 103 reader', sender)
            assert predictions['old'] == predictions[old_model.name]

            for stream, start in (('new', 0), ('splice', PANEL_SIZE)):
                key = f'{family}-{stream}-104'
                window = slice(start, start + PANEL_SIZE)
                detail = {m: score(replayed[window], values[window], predictions['candidate'][window])
                          for m, values in sorted(predictions.items())}
                saved = details[key][sender]
                broken = sum(map(bool, replayed[window]))
                assert saved['broken'] == broken, (sender, stream, 'broken actions')
                broken_counts[key] += broken
                assert all(saved[k] == active[k] for k in ('sharing', 'pairs', 'true_pairs'))
                check_scores(saved['methods'], detail)
                assert saved['paired'] == {m: [h['candidate_only'], h['rival_only']]
                                           for m, h in detail.items() if m != 'candidate'}, (
                    sender, stream, 'paired outcomes')
                for m, counts in detail.items():
                    panels[key][m].update(counts)
                print(sender, stream, 'groups', dict(active), 'metrics',
                      {m: dict(counts) for m, counts in detail.items()}, flush=True)
    finally:
        disk.close()
    assert historical_counts == {'ordinary': 5506, 'analytic': 5729}
    assert sum(calibration_counts.values()) == 24576
    assert sum(challenge_counts.values()) == 6144

    eligibility = []
    for key, methods in panels.items():
        family = key.split('-')[0]
        assert summary[key]['broken'] == broken_counts[key]
        bill = {'models': family_sizes[family],
                'training batches': historical_counts[family] + calibration_counts[family],
                'challenge batches': challenge_counts[family], 'control batches': control_counts[family],
                'wall seconds': round(fit_cost['seconds'] + judge_cost['seconds'], 4),
                'peak MiB': max(fit_cost['peak'], judge_cost['peak'])}
        eligibility.append(check_panel(key, methods, grouping[family], gate['rows'][key],
                                       summary[key], bill, plan, controls_ok))
    print('Gate 104 eligible for review:', all(eligibility),
          'CPU seconds:', round(fit_cost['cpu'] + judge_cost['cpu'], 4), flush=True)


if __name__ == '__main__':
    main()
