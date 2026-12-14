"""Verify rank witnesses by a second elimination and test the short predictions independently.

FRAME: readout
OFF-FRAME: independent logical scoring on already sealed equivalence families
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
from collections import defaultdict
from itertools import combinations
import json
import zlib

from span import check
from families import indices


def verify(cols,row,rank,mask):
    n = len(cols)
    dimension = n-rank
    check(row["shape"][0]==dimension,"Wrong initial dimension")
    # Different order and coordinates from construction. Verify
    # independence without setting any gauge on a pivot.
    names = sorted(range(n),key=lambda j:(cols[j].bit_count(),-j))
    rename = {j:i for i,j in enumerate(names)}
    pivots = {}
    cert = json.loads(zlib.decompress(bytes.fromhex(row["cert"])))
    last = 0
    for support in cert:
        check(last<=len(support)<=3 and support and len(set(support))==len(support),
              "Bad local certificate")
        last = len(support)
        z = v = 0
        for j in support:
            z ^= 1<<rename[j]
            v ^= cols[j]
        check(v==0,"False local equivalence")
        while z:
            k = z.bit_length()-1
            if k not in pivots:
                pivots[k] = z
                break
            z ^= pivots[k]
        check(z,"Dependent certificate")
    shape = [dimension-sum(len(t)<=k for t in cert) for k in range(4)]
    check(shape==row["shape"],"Wrong rank trajectory")
    expected = next((k for k in range(1,4) if shape[k]==1),None)
    check(expected==row["order"] and (expected is None)==(mask is None),"Wrong decision")
    # A zero final dimension already has a spanning witness. At
    # dimension one the proposed nontrivial map supplies the other
    # bound if it vanishes on every relation. In these populations
    # orders 1 and 2 are also determined by identical columns.
    check(shape[1]==dimension-cols.count(0) and shape[2]==len(set(cols)-{0})-rank,
          "Wrong single or double span")
    if mask is None:
        check(shape[3]==0,"Additional underdetermined span needs independent verification")
        return len(cert),0
    check(0<=mask<1<<n and expected==3,"Unverified order")
    seen = {}
    for i,c in enumerate(cols):
        bit = (mask>>i)&1
        check((c or not bit) and seen.setdefault(c,bit)==bit,"Wrong short parity")
    # Exhaust all distinct triples through every pair with at
    # least one shared bit. Every zero triple has such a pair.
    buckets = defaultdict(list)
    for c in seen:
        for j in indices(c):
            buckets[j].append(c)
    scanned = 0
    for values in buckets.values():
        for u,v in combinations(values,2):
            scanned += 1
            z = seen.get(u^v)
            if z is not None and z!=seen[u]^seen[v]:
                raise ValueError("Violated triple")
    check(shape[3]==1,"Rank mismatch")
    return len(cert),scanned
