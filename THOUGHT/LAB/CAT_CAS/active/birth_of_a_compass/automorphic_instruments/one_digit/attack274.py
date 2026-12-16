"""Adversaries for the frozen decoder, including the last adaptive log.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify274.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish spatial drift from a detector fault with one arbitrary reading
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived odd Picard fits and prior windows only
OFF-FRAME: calibrated log channels and synthetic interventions on the same measurements
"""
from itertools import product
from collections import Counter
import json
from peel227 import need, lock, mode, encoded, save
from switch274 import observe, intervals
from score274 import T, E


def audit():
    laws = json.loads(lock("design274.json"))["laws"]
    s = laws[0]["signs"]
    need(s == [1,-1,-1,1], "orientation")
    def transcript(vals):
        called = []
        def read(i):
            a = len(called)
            if a < 8:
                need(i==a//2, "unexpected prefix")
            called.append(i)
            common = a*131
            return common+vals[a],common
        bounds,j = observe(read,laws,E)
        return bounds,j

    # Two incompatible truths have the same eight-word prefix. Even a
    # pair whose discrepancy equals 2E can hide an essential substitution.
    pivots = []
    for k in range(4):
        y = [s[i]*E for i in range(4) for _ in range(2)]
        y[2*k+1] *= 3
        v = [(4 if i==k else 2)*E*s[i] for i in range(4)]
        need(sum(abs(a)>E for a in y)==1 and
             sum(abs(a-v[i//2])>E for i,a in enumerate(y))==1, "one substitution each")
        need(sum(a*b for a,b in zip(s,v))==10*E, "drift")
        original = intervals([y[2*i:2*i+2] for i in range(4)],s,E)
        need(original[0]<=0 and original[1]>=10*E, "prefix should be ambiguous")
        lo,j = transcript(y+[0])
        hi,r = transcript(y+[v[k]])
        need(j==r==k and lo[0][0]<=0<=lo[0][1] and hi[0][0]>0, "adaptive tie")
        pivots.append(dict(cell=k, prefix=y, zero=lo[0], other=hi[0]))

    # Translation by cell-wise constants leaves decisions on the extra
    # query unchanged. Use zero truth and enumerate all ordinary corners.
    costs, placements = Counter(),Counter()
    largest = 0
    big = 10**30
    for bits in product((-E,E),repeat=8):
        for pos in range(8):
            for bad in (-big,-3*E,-E//2,0,E//2,3*E,big):
                vals = list(bits)
                vals[pos] = bad
                for last in (-E,E):
                    bounds,j = transcript(vals+[last])
                    need(all(a<=0<=b and b-a<=8*E for a,b in bounds), "corner lost")
                    largest = max(largest,max(b-a for a,b in bounds))
                    costs[str(8+int(j is not None))] += 1
                    placements[pos] += 1
        # No earlier error. If a tie-break is requested, only the last
        # contrast is poisoned. Exercise all possible winners.
        for last in (-big,0,big):
            bounds,j = transcript(list(bits)+[last])
            need(all(a<=0<=b and b-a<=8*E for a,b in bounds), "last substitution")
            if j is not None:
                placements[8] += 1
                costs["9"] += 1
    need(len(placements)==9 and largest==8*E, "coverage")

    # Exact equality at true drift 4E. All repeats can coincide forever.
    common = [a*E for a in s]
    for true in ([0]*4, [2*y for y in common]):
        need(all(abs(a-b)<=E for a,b in zip(true,common)), "noise boundary")

    # Same ordinary Hecke contrast at scale 1 despite a different
    # signed ratio. The second gain removes this exact reciprocal alias.
    def power(p,q,k):
        return (p+k*q)**2, (p-k*q)**2
    def equal(a,b,k):
        u,v = power(*a,k)
        x,y = power(*b,k)
        return u*y == v*x
    a,b = (3,1),(1,3)
    need(equal(a,b,1) and not equal(a,b,2), "reciprocal alias")
    # A gain before the switch: true Q/P=1/3 at both heights. Multiplying
    # Q by nine at the second imitates Q/P=3 for every amplifier setting.
    need(all(equal((3,9),b,k) for k in (1,2,4)), "upstream mimic")
    print("Adaptive tests",costs,"bad final",placements[8],"worst width",largest)
    return dict(witnesses=pivots, calls=dict(costs), largest=largest,
                bad_position=[placements[k] for k in range(9)], boundary=common)


if __name__ == "__main__":
    create = mode()
    save("attack274.json",encoded(audit()),create)
