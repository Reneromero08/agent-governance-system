"""Post-hoc upper bound on admissible third witnesses, with no learner or reranking.

FRAME: readout
OFF-FRAME: anonymous reversible worker experiments and diagnostic readout
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_pullback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring reversible motion from shared distinctions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model only, no hardware claim
"""
from collections import Counter
from itertools import combinations
import json

from verify_pullback import CAP, ROOT, Testing, transform
from verify_return_lens import open_record
from pullback import word
from lens_evidence import periods
from reflex_service import World

assert __debug__

old = json.loads((ROOT/'reflex_capability.plan.json').read_bytes())
slot = open_record((ROOT/'protocol_language.holo').read_bytes(), old['packet022'],
                   'compass.protocol-language.v1')['slot']
for family in json.loads(CAP.read_bytes())['holdouts']:
    _, kind, s = family.split('_')
    stats = Counter()
    panel = (ROOT/('pullback_'+kind+'.jsonl')).read_bytes().splitlines()
    for j, line in enumerate(panel):
        test = Testing(kind, 1000*int(s)+j, slot)
        world = World(kind,1000*int(s)+j,slot)
        first = {test.origin}
        for _ in range(2):
            first |= {q for w in first for a in 'xXyY' for t in [0,1]
                      if 0 < len(q := word(w,a,t)) <= 16}
        seen, layer = set(), {test.origin}
        codes = ['']*test.n
        for level in range(3):
            for w in sorted(layer):
                bits = test.measure(w,False)[0]
                assert bits == ''.join(str(n%2) for n in periods(world,w))
                codes = [c+b for c,b in zip(codes,bits)]
            seen.update(layer)
            if level < 2:
                layer = {transform(w,a,t) for w in layer for a in 'XYxy' for t in (True,False)}
                layer = {w for w in layer-seen if 0 < len(w) <= 16}
        assert seen == first and len(seen) == 57
        stats['inspected'] += len(seen)
        stats['pairs'] += test.n*(test.n-1)//2
        left = [(a,b) for a,b in combinations(range(test.n),2) if codes[a]==codes[b]]
        stats['remaining'] += len(left)
        stats['possible_devices'] += bool(left)
        log = json.loads(line)['rows']['live']['out']['history']
        stats['ever_split_by_live'] += sum(any(r['column'][a]!=r['column'][b] for r in log)
                                            for a,b in left)
        stats['live_first'] += sum(bool(r['witness']) and tuple(r['witness']) in left for r in log)
    print(kind, stats)
