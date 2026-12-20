"""Independent count of reachable circular existence maps for N >= 2 ceil(n/w).

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B occupancy_states.py
"""
from math import comb, log, lgamma, exp


def exact(n,w):
    # All ones. All zeros is forbidden for nonempty inputs.
    count = 1
    for j in range(1, n//(w+1)+1):
        marked = n*comb(n-j*(w-1)-1, 2*j-1)
        assert marked%j == 0
        count += marked//j
    return count


def estimate(n,w):
    logs = [0.0]
    for j in range(1,n//(w+1)+1):
        a, b = n-j*(w-1)-1, 2*j-1
        logs.append(log(n/j)+lgamma(a+1)-lgamma(b+1)-lgamma(a-b+1))
    top = max(logs)
    return (top+log(sum(exp(v-top) for v in logs)))/log(2)


def check():
    cases = 0
    for n in range(1,17):
        for w in range(1,n+1):
            one = [sum(1<<((x-j)%n) for j in range(w)) for x in range(n)]
            # Repeated OR permits duplicate hands. Reach a fixed population.
            reachable = {0}
            for _ in range(2*((n+w-1)//w)):
                nxt = {s|a for s in reachable for a in one}
                if nxt==reachable:
                    break
                reachable = nxt
            assert len(reachable)==exact(n,w)
            assert abs(estimate(n,w)-log(len(reachable),2))<1e-9
            cases+=1
    print(cases,"counts verified")
    n = 1<<32
    for blocks in (256,4096,16384):
        w = n//blocks
        print(blocks,"blocks, estimated log2(states)",round(estimate(n,w),2))


if __name__=="__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check()
