"""Training receipt from the legacy predictor only, no new world inputs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B induce_transport.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a reusable challenge from earlier predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact deterministic tables, unbounded size only in the proof
"""
from pathlib import Path
import json
import sys
from transport import synthesize


def induce():
    src = Path(__file__).with_name('growth_results.json')
    models = [row['cold']['model'] for row in json.loads(src.read_text())['worlds'][:216]]
    base = [(v['table'],v['stocks']) for v in models]
    mirror = [(list(zip(*t)),s) for t,s in base]
    return dict(native=synthesize(base),mirror=synthesize(mirror),count=len(base))


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in (['check'],['record']):
        raise SystemExit('record or check, assertions enabled')
    out = json.dumps(induce(),indent=2)+'\n'
    path = Path(__file__).with_name('transport_law.json')
    if sys.argv[1]=='record':
        with path.open('x') as f:
            f.write(out)
    assert path.read_text()==out
    print(out)
