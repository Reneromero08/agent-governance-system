"""Count indistinguishable rings on the actual capped experiment paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_cuts.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, growing predictive rank from every cut of an internally detected error
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite software instruments, no hardware claim
"""
import json
import sys
from audit_cuts import HERE, ep, Job, O, Z


def main():
    rows = [json.loads(line) for line in (HERE/'cuts_stream.jsonl').read_text().splitlines()]
    _, zero = ep.violation()
    for r in rows[-2:]:
        z = r['arms']['live']
        # Match the exact observations on a one-dimensional competitor.
        m = ep.Meter(zero)
        job = Job(m.read, r['goal'], z['prior'])
        job.run()
        assert m.digest.hexdigest() == z['digest'] and job.status == z['status'] == 'cap'
        assert len(job.cache) == z['reads'] and m.cost == z['ops']
        assert all(v == (Z if w else O) for w, v in job.cache.items())
        k = r['goal']
        # A probe excludes at most its first k letters as a possible cycle,
        # and only when it is a positive power of exactly that length-k word.
        excluded = {w[:k] for w in job.cache if w and len(w) % k == 0 and w == w[:k]*(len(w)//k)}
        assert r['word'] not in excluded
        left = 4**k-len(excluded)
        restricted = 4**(k-2)-sum(t.startswith('33') for t in excluded)
        assert left >= 4**k-z['reads'] and restricted >= 4**(k-2)-z['reads']
        print(r['kind'], 'excluded', len(excluded), 'unresolved', left,
              'unresolved with prefix 33', restricted)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] == ['check']
    main()
