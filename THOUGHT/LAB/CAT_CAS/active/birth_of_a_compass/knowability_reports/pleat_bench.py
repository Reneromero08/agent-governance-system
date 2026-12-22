"""Length-only services, workload generator and source-aware comparison.

FRAME: readout
OFF-FRAME: blind calibration of text service lengths from byte strings
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pleat.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, turning successful predictions into experiments against their assumptions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

from binascii import b2a_qp
from random import Random
from textwrap import fill


def service(family, index):
    if family=='quoted':
        mapping = bytes.maketrans(b'0123',b'A\t=_')
        def quote(w):
            b = w.encode('ascii').translate(mapping)
            return len(b2a_qp(b,quotetabs=bool(index&1),header=bool(index&2)))
        return quote
    assert family=='wrap'
    mapping = str.maketrans('0123','a -b')
    return lambda w:len(fill(w.translate(mapping),width=8*(index+1)))


def workload(family, index, exclude):
    rng = Random((500700 if family=='quoted' else 500800)+index)
    words = []
    while len(words)<4096:
        w = ''.join(str(rng.randrange(4)) for _ in range(rng.randint(129,384)))
        if w not in exclude:
            words.append(w)
    return words


def privileged(family, index, words):
    bank = [service(k,i) for k in ['quoted','wrap'] for i in range(4)]
    # Maximize the number of excluded pairs on the finite deployment set.
    # Cache predictions locally. These are source simulations, not paid labels.
    truth = service(family,index)
    candidates = list(range(len(bank)))
    tests = []
    outputs = [[f(w) for f in bank] for w in words]
    while len(candidates)>1:
        def score(v):
            return sum(v[a]!=v[b] for a in candidates for b in candidates if a<b)
        j = max(range(len(words)),key=lambda j:score(outputs[j]))
        if not score(outputs[j]):
            break
        value = truth(words[j])
        tests.append([j,value])
        candidates = [a for a in candidates if outputs[j][a]==value]
    assert candidates and all(len({v[a] for a in candidates})==1 for v in outputs)
    return dict(paid=tests, candidates=candidates, simulations=len(bank)*len(words))
