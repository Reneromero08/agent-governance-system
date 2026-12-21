"""Measure displaced old roles from the paid ledger, plus a plateau counterexample.

FRAME: readout
OFF-FRAME: response prediction on finite switch panels
CARRIER: catalytic_tape
REPRO: python3 -B audit_vantage.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating new viewpoints from violated predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible circuits, no hardware claim
"""
from pathlib import Path
from random import Random
import json

ROOT = Path(__file__).resolve().parent


def displaced(event,paid,n):
    old_basis = event['basis']
    prior = event['prior']
    y = event['context']
    # Straight comparisons on the original masks. No new device access.
    failed = []
    replacements = []
    for i in range(n):
        bit = 1<<i
        fits = [u for u in old_basis if all(
            paid[c^v^bit]==paid[c^v^u] for v in old_basis for c in prior)]
        assert len(fits)==1
        old = fits[0]
        if paid[y^bit]!=paid[y^old]:
            failed.append(i)
        if any(paid[y^v^bit]!=paid[y^v^old] for v in old_basis):
            replacements.append(i)
    assert event['button'] in failed
    return failed,replacements


def limits():
    census,*rows = map(json.loads,(ROOT/'vantage_stream.jsonl').read_text().splitlines())
    assert sum(n for _,n in census['census'])==65536
    for row in rows:
        f = row['family']
        if f:
            for data in row['arms'].values():
                draws = data['summary']['work'].get('challenges',0)
                if draws>=128:
                    rng = Random(976500+f)
                    assert [rng.getrandbits(48) for _ in range(draws)][-128:]==[
                        x for x,_ in data['measurements'][-128:]]
        for arm in ('live','cold'):
            if arm not in row['arms']:
                continue
            result = row['arms'][arm]
            paid = dict(result['measurements'])
            for e in result['summary']['events']:
                failed,total = displaced(e,paid,48)
                print(f,arm,e['button'],len(failed),len(total),e['before'],e['after'],
                      'directly revised',failed)
    # The 3-switch majority has two plateaus. From either end, testing
    # the three original switches separately suggests they do nothing.
    def majority(x):
        return int(x.bit_count()>=2)
    assert majority(0)!=majority(7)
    assert all(majority(x)==majority(x^u) for x in (0,7) for u in (1,2,4))
    assert majority(1)!=majority(1^2)
    print('whole failed query can be locally flat on every button')


if __name__=='__main__':
    assert __debug__
    limits()
