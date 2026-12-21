"""Find the first forced answer from existing reads. No policy changes.

FRAME: readout
OFF-FRAME: endpoint audits on anonymous finite histories
CARRIER: catalytic_tape
REPRO: python3 -B audit_afterword.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning signed tests and reusing their failures as probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations, product
from time import process_time
import json

from audit_afterword import ROOT, fixtures, grade, open_record, OLD, NEW, KIND, pack


def possible(trace, alphabet):
    """A singleton witness list certifies the final letter.

    With two witnesses the two final letters differ. No promise on length.
    The input must be feasible with the positives nested by containment.
    """
    hits = [w for w,v in trace if v]
    no = {w for w,v in trace if not v}
    if not hits:
        return [a for a in alphabet if a not in no][:2]
    q = max(hits,key=len)
    assert all(w in q for w in hits) and not any(w in q for w in no)
    a = q[-1]
    suffixes = defaultdict(set)
    for w in no:
        suffixes[w[-1]].add(w[:-1])
    limit = max(map(len,no),default=0)
    # Try the first change after q. Once the suffix is all a's, no
    # forbidden pattern can tell later copies apart.
    p = q
    for _ in range(limit+1):
        blocked = {b for b in alphabet if any(p.endswith(s) for s in suffixes[b])}
        for b in alphabet:
            if b != a and b not in blocked:
                return [q,p+b]
        if a in blocked:
            break
        p += a
    return [q]


def exact_check():
    # Independent small enumeration. For one required word of length <=3
    # and negatives up to length two, every first change has a witness
    # by length six. Include empty positive sets.
    def strings(n):
        return [''.join(x) for k in range(1,n+1) for x in product('01',repeat=k)]
    cases = 0
    for q in ['']+strings(3):
        negatives = [s for s in strings(2) if s not in q]
        for k in range(len(negatives)+1):
            for no in combinations(negatives,k):
                actual = {w[-1] for w in strings(6) if q in w and not any(s in w for s in no)}
                got = possible(([(q,1)] if q else [])+[(n,0) for n in no],'01')
                assert {w[-1] for w in got} == actual
                cases += 1
    print('independent transcript cases',cases)


def audit():
    start = process_time()
    rows = [json.loads(line) for line in (ROOT/'afterword_stream.jsonl').read_text().splitlines()]
    saved = {row['group']:row for row in rows[1:]}
    plans = open_record((ROOT/'afterword.holo').read_bytes(),
                        'f89869e4d6af3ad80e34110e28ed7811578c474f38055e208f3617688c21648a',NEW)
    assert plans == rows[0]['plans'] == [[['X','any',1],['XZ','any',0]]]
    old = open_record((ROOT/'bough.holo').read_bytes(),OLD,KIND)['0']
    hashes = defaultdict(sha256)
    totals = defaultdict(Counter)
    cpu = Counter()
    all_pairs = 0
    for name,i,s,limit in fixtures():
        if not isinstance(s,str):
            continue
        scores,record,_,_ = grade(plans,old,name,i,s,limit,cpu)
        hashes[name].update(pack([scores,record])+b'\n')
        trace = record['arm']['live']['trace']
        assert all((w in s)==v for w,v in trace)
        alpha = sorted(set(s)) if name.endswith('.py') else ['0','1']
        # At any width below n the two alternating phases of length n
        # agree on the full vocabulary. Store the pair by its formula.
        if name=='blocked':
            other = ''.join('1' if c=='0' else '0' for c in s)
            assert other[-1]!=s[-1] and all((w in other)==v for w,v in trace)
            assert len(possible(trace,alpha))==2
            for k in range(1,96):
                assert {s[j:j+k] for j in range(97-k)} == {other[j:j+k] for j in range(97-k)}
                all_pairs += int(i==0)
            continue
        if name.startswith('phase'):
            assert record['phase_control']['rounds']==1 and record['phase_control']['calls']==2
        # Monotone because additional true reads only remove alternatives.
        lo, hi = -1, len(trace)
        while hi-lo > 1:
            mid = (hi+lo)//2
            if len(possible(trace[:mid],alpha)) == 1:
                hi = mid
            else:
                lo = mid
        witness, = possible(trace[:hi],alpha)
        assert witness[-1] == s[-1]
        if hi:
            p,q = possible(trace[:lo],alpha)
            assert p[-1] != q[-1]
            assert all((w in p)==v and (w in q)==v for w,v in trace[:lo])
        totals[name].update(orders=1,earlier=int(hi<len(trace)),first=hi,paid=len(trace),
                            bytes_saved=sum(len(w) for w,_ in trace[hi:]))
    assert all(h.hexdigest()==saved[name]['orders_digest'] for name,h in hashes.items())
    assert all_pairs==95
    for name,c in totals.items():
        print(name,dict(c))
    print('total',sum(totals.values(),Counter()),'phase widths',all_pairs,'seconds',process_time()-start)


if __name__ == '__main__':
    assert __debug__
    exact_check()
    audit()
