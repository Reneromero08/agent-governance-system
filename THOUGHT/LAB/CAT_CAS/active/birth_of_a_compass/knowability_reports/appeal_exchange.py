"""Post-hoc same-length substitutions in fixed successful transcripts only.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_appeal.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revising the value of a measurement from later decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
import json
from pathlib import Path
from collections import Counter
from afterword_proof import verify

assert __debug__
verify('AppealSwap', '6e2e23dd9ccdde87e450498770075f26a19b09a18a9ae399386100eeb4d47fc6',
       1, 'q = r) i', 'q = k) i')
overall = Counter()
for name in ('ring5', 'grid7', 'layer5'):
    stats = Counter()
    for j, line in enumerate(Path('appeal_'+name+'.jsonl').read_bytes().splitlines()):
        trial = json.loads(line)['rows']['live']
        log, paths = trial['out']['history'], trial['d']['paths']
        credited = stats['critical']
        actual = [0]*len(log)
        residual = [0]*len(log)
        for i, path in enumerate(paths):
            asked = {k for k, _ in path}
            gaps = [{k for k, r in enumerate(log) if r['column'][i] != r['column'][v]}
                    for v in range(len(paths)) if v != i]
            if any(not (g & asked) for g in gaps):
                continue
            for k in asked-{0}:
                rivals = [g for g in gaps if g & asked == {k}]
                if not rivals:
                    continue
                stats['critical'] += 1
                actual[k] += 1
                if {k} in rivals:
                    stats['bank'] += 1
                replacements = set.intersection(*rivals)-{k}
                # Independently filter the entire population for every unused column.
                fits = set(range(len(paths)))
                for q in asked-{k}:
                    fits = {v for v in fits if log[q]['column'][v] == log[q]['column'][i]}
                assert len(fits) > 1
                assert replacements == {q for q in set(range(len(log)))-asked
                                        if [v for v in sorted(fits) if log[q]['column'][i]
                                            == log[q]['column'][v]] == [i]}
                if replacements:
                    if not stats['swap']:
                        print(name, j, i, 'asked', sorted(asked), 'replace', k,
                              'with', sorted(replacements), 'rivals', sorted(fits-{i}))
                    stats['swap'] += 1
                else:
                    residual[k] += 1
        assert actual[1:] == trial['counts']
        assert sum(trial['counts']) == stats['critical']-credited
        if trial['decision']:
            d = trial['decision']
            a, b = d['preferred'], d['demoted']
            stats['revised'] += 1
            stats['tie'] += residual[a] == residual[b]
            stats['reversed'] += residual[a] < residual[b]
    print(name, stats)
    overall.update(stats)
print(overall)
