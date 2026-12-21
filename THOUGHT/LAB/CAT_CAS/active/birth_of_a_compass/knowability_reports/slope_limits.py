"""Post-run checks of the blind region and certificate costs.

FRAME: readout
OFF-FRAME: binary switch settings and a unate residual alarm
CARRIER: catalytic_tape
REPRO: python3 -B slope_limits.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using acquired order to generate the next audit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path


def costs(name,rows):
    print(name,len(rows),'live cold direct must audit explicit rises rounds',
          sum(len(t['live']['paid']) for t in rows),sum(t['cold']['cost'] for t in rows),
          sum(t['direct'] for t in rows),sum(t['oracle']['must'] for t in rows),
          sum(len(t['live']['audit']) for t in rows),sum(t['oracle']['simple'] for t in rows),
          sum(len(t['live']['rises']) for t in rows),sum(t['live']['work']['rounds'] for t in rows))
    print('extra readings, excess width',
          sum(len(t['live']['paid'])>t['cold']['cost'] for t in rows),
          sum(t['live']['peak']>t['oracle']['width'] for t in rows))


def main():
    data = json.loads(Path(__file__).with_name('slope_stream.json').read_bytes())
    small = {int(t['live']['truth'],16):t for t in data if t['tag'].startswith('all')}
    assert len(small)==2170
    covered = set()
    overhead = Counter()
    for truth,t in small.items():
        paid = sum(1<<x for x,_ in t['live']['paid'])
        mask = 65535^paid
        # Enumerate all complete controllers sharing this observation path.
        change = mask
        while True:
            candidate = truth^change
            assert candidate not in covered
            assert (candidate in small)==(change==0)
            covered.add(candidate)
            if not change:
                break
            change = (change-1)&mask
        # Pointwise essential means a one-entry alternative still exists.
        core = int(t['live']['core'],16)
        assert core==sum(1<<x for x in range(16) if truth^(1<<x) in small)
        gaps = [other^truth for other in small if other!=truth and not (other^truth)&core]
        excess = len(t['live']['audit'])-core.bit_count()
        assert excess<=2
        common = 65535
        for gap in gaps:
            common &= gap
        extra_min = 0 if not gaps else 1 if common else 2
        assert extra_min<=excess
        overhead[extra_min,excess] += 1
        # If the worst affordable ball lacks some point, deleting the
        # highest-weight mandatory point gives a concrete in-class rival.
        w = t['oracle']['width']
        assert any((core>>x)&1 and x.bit_count()==w for x in range(16))
    assert len(covered)==65536
    print('transcript coverage',len(covered),'certificate lower bound / actual',overhead)
    print('widths',Counter(t['live']['peak'] for t in small.values()))
    costs('small',list(small.values()))
    lines = [t for t in data if t['tag'].startswith('n')]
    costs('lines',lines)
    costs('unchanged',[t for t in lines if t['tag'].endswith('-1')])
    costs('mismatch',[t for t in lines if t['live']['mismatch'] is not None])
    print('cumulative bytes',sum(t['size'] for t in data))


if __name__=='__main__':
    assert __debug__
    main()
