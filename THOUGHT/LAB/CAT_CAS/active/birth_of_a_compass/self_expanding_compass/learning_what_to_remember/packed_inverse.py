"""Evaluate the two coordinate blocks as words and check extra readings separately.

FRAME: bridge
CONSTRUCTION INPUTS: reader 28, distinct metered binary answers, name count
VERIFICATION INPUTS: reference decoder, full small families, literal sensors
CARRIER: catalytic_tape
REPRO: python -B run_inverse.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate possible worlds by inverting learned sensor invariants
BRANCH_STATUS: OPEN
OFF_MOONSHOT: equivariant binary probes, fixed sensor, two inversions
"""
from functools import cache
from evidence import check
from inverse_language import neighbors,opening,chosen
from sensor_program import predicted
from law_language import decode,emit


def generate(reader,n,log):
    program = reader[28]
    full = (1<<n)-1
    readings = dict(log)
    keys = set(opening(n,program))
    check(program[0]==3 and keys<=readings.keys() and len(log)==len(readings) and
          all(0<q<full and z in (0,1) for q,z in log),'Unexpected input')
    extra = [(q,z) for q,z in log if q not in keys]
    fields = [sum(readings[chosen(n,j,i)]<<i for i in range(n)) for j in range(2)]
    words = [sum((x>>i&1)<<j for j,x in enumerate(fields)) for i in range(n)]
    machines = decode(reader[26])

    def outcome(d,s,q):
        if d<2:
            return predicted(reader[20][d],s,q)
        return emit(machines[d-2],s,q)

    @cache
    def lookup(d,j,size,member):
        # All coordinates of equal membership agree by exchangeability.
        rep = (1<<size)-1
        return outcome(d,rep,chosen(n,j,0 if member else n-1))

    centers,rows = [],[]
    tested = extra_checks = 0
    for d,code in enumerate(program[1:]):
        center = sum((code>>word&1)<<i for i,word in enumerate(words))
        centers.append(center)
        for s in neighbors(n,center):
            tested += 1
            if not s:
                continue
            credit = 2
            size = s.bit_count()
            for j,field in enumerate(fields):
                predicted_word = s if lookup(d,j,size,1) else 0
                if size<n and lookup(d,j,size,0):
                    predicted_word |= full^s
                credit -= (predicted_word^field).bit_count()
            if credit<0:
                continue
            for q,z in extra:
                extra_checks += 1
                credit -= int(outcome(d,s,q)!=z)
                if credit<0:
                    break
            else:
                rows.append((s,d,credit))
    info = dict(centers=centers,generated=tested,extra=extra_checks,tables=lookup.cache_info().misses)
    return sorted(rows),info
