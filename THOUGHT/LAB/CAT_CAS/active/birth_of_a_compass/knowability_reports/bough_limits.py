"""Post-score falsifiers. No fitting or changes to the frozen learner.

FRAME: readout
OFF-FRAME: adaptive diagnosis on anonymous directory services
CARRIER: catalytic_tape
REPRO: python3 -B audit_bough.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring which earlier answers have to generate new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PARTS = [''.join(s) for k in (1,2) for s in product('abc', repeat=k)]


@lru_cache(None)
def ceiling(q, r):
    # Each branch can spend all unspent probes however it wants.
    if not q or not r:
        return 1
    return max((k+1)*ceiling(q-k, r-1) for k in range(1,q+1))


def depth():
    for d in range(2,97):
        assert ceiling(d,d) == 2**d
        assert ceiling(d,d-1) == 3*2**(d-2)
        assert ceiling(d+1,d-1) >= 2**d
        assert ceiling(d+1,d-2) < 2**d
    # Coordinate tests have crossing sets, so one round can suffice.
    assert len(set(product((0,1), repeat=12))) == 4096
    print('12 questions, 11 rounds:', ceiling(12,11),
          '13 questions, 10 rounds:', ceiling(13,10))


def prefixes(parts):
    x = ''
    seen = {x}
    for s in parts:
        assert s in PARTS
        x += s
        seen.add(x)
    return seen, x


def terminal(w, hits):
    return w in hits and all(w+s not in hits for s in PARTS)


def transcript(hits, d):
    w, bits, raw = '', '', bytearray()
    for _ in range(d):
        probe = w+'ac'
        y = probe in hits
        bits += str(int(y))
        raw.extend(b'|'+probe.encode()+bytes([y]))
        w += 'ac' if y else 'b'
    return w, bits, raw+b'='+w.encode()


def blind():
    ledger = [json.loads(line) for line in (ROOT/'bough_stream.jsonl').read_text().splitlines()]
    circuits = json.loads((ROOT/'bough.holo').read_text())['geometry']['coordinates']
    assert circuits['0'] == circuits['4'] == [[['ac',0],['b',0]]]
    counts, pins = [Counter() for _ in range(3)], [sha256() for _ in range(3)]
    failures = [0,0,0]
    for choices in product((0,1), repeat=12):
        normal = [('ac','b')[b] for b in choices]
        # A different device only changes the final, untested sibling.
        silent = normal[:-1]+[('ac','c')[choices[-1]]]
        changed = normal[:7]+[('ba','c')[b] for b in choices[7:]]
        for i, parts in enumerate((normal, changed, silent)):
            hits, truth = prefixes(parts)
            w, bits, raw = transcript(hits,12)
            failures[i] += w != truth
            assert terminal(w,hits) == (w == truth)
            counts[i][bits] += 1
            pins[i].update(raw)
    for i, j in enumerate((0,4)):
        assert pins[i].hexdigest() == ledger[j]['tasks']['12']['live']['trace']
    assert failures == [0,4096,2048]
    assert pins[0].digest() == pins[2].digest()
    assert len(counts[0]) == 4096 and len(counts[1]) == 384
    assert Counter(counts[1].values()) == {24:128, 6:128, 2:128}
    print('distinct transcripts:', list(map(len, counts)), 'errors:', failures,
          'last sibling substitution preserves every bit and submission')


def price(d):
    # One all-miss run. Every alternative agrees through depth seven
    # on the full rack. Off-path sibling labels can use a different
    # initial symbol, so a prefix-free completion always exists.
    base, w = prefixes(['b']*d)
    assert transcript(base,d)[0:2] == (w, '0'*d)
    assert terminal(w, base)
    omitted = set()
    extensions = set()
    count = 0
    for j in range(8,d):
        for s in PARTS:
            parts = ['b']*(j-1)+['bb']+['b']*(d-j-1)+[s]
            alt, truth = prefixes(parts)
            assert len(parts) == d and truth != w and w in alt
            assert not terminal(w,alt)
            assert base-alt == {'b'*j} and alt-base == {w+s}
            assert transcript(alt,d) == transcript(base,d)
            omitted.update(base-alt)
            extensions.update(alt-base)
            count += 1
    assert len(omitted) == d-8 >= 12 and len(extensions) == 12
    # Covering the complete bipartite set requires at least 12 queries.
    # Neither side of the graph sees this last replacement.
    last, other = prefixes(['b']*(d-1)+['c'])
    assert not ((omitted | extensions) & (last ^ base))
    assert transcript(last,d) == transcript(base,d) and other != w
    assert not terminal(w,last)
    print('depth', d, 'merge alternatives', count, 'plus last substitution, sharp cost 13')


if __name__ == '__main__':
    assert __debug__
    depth()
    blind()
    price(20)
    price(96)
