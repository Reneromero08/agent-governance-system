"""After scoring, audit whether a failed model already contradicted paid data.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_skeleton.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring a language of tests without choosing a metric or coefficients
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
from functools import lru_cache
import json
import sys
from audit_skeleton import HERE, Language, solve, cases, ep, span, mix, Z, LETTERS
from echo import learn, ONE, dot


def first_contradiction(r):
    n = len(r['prep'])
    outputs = [r['cache'][p] for p in r['prep']]
    images = {a: [r['edges'][j, a] for j in range(n)] for a in LETTERS}

    @lru_cache(None)
    def states(word):
        if not word:
            return [ONE]+[Z]*(n-1)
        return mix(images[word[-1]], states(word[:-1]))

    for k, (word, value) in enumerate(r['cache'].items(), 1):
        predicted = dot(outputs, states(word))
        if value != predicted:
            return k, word, str(predicted), str(value)
    return None


def hybrid(w, row, langs):
    live = row['arms']['live']
    r, record = solve(w, langs['R'])
    assert record == row['arms']['R']
    # Use the already paid R cache only. The choice of rows/columns
    # is retrospective, using the successful learner's certificate.
    grid = [[r['cache'][p+q] for p in live['prep']] for q in live['tests']]
    print('hybrid response block', live['tests'], live['prep'])
    for block in grid:
        print(' '.join(map(str, block)))
    assert span(grid) == 4 > len(r['prep'])
    assert [(e['p'], e['q']) for e in row['events']] == [('0','000'), ('2','00'), ('20','0')]
    print('minimum realization dimension 4, issued', len(r['prep']))


def main():
    with (HERE/'energy_stream.jsonl').open() as f:
        langs = {k: Language(data['rules']) for k, data in json.loads(next(f)).items()}
    rows = [x['original'] for x in map(json.loads, (HERE/'skeleton_stream.jsonl').read_text().splitlines())
            if 'original' in x]
    for i, (row, (_, _, matrices)) in enumerate(zip(rows, cases(), strict=True)):
        w = ep.Plant(matrices, None)
        for arm in ('L', 'R', 'direct'):
            old = row['arms'][arm]
            if old['status'] != 'wrong':
                continue
            if arm == 'direct':
                m = ep.Meter(w)
                r = learn(m.read, 'old', {}, mode='broad')
                assert m.digest.hexdigest() == old['digest']
            else:
                r, record = solve(w, langs[arm])
                assert record == old
            print(i, arm, first_contradiction(r))
        if i == 13:
            hybrid(w, row, langs)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
