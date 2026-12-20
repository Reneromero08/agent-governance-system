"""Count future-equivalence classes for any contiguous window width.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B windows.py
"""
from itertools import combinations_with_replacement
from math import comb, gcd


def size(n, w, population):
    groups = gcd(n, w)
    length = n // groups
    return sum((-1)**j * comb(groups-1, j) *
               comb(population-j*length+n-1, n-1)
               for j in range(min(groups-1, population//length)+1))


def check():
    cases = panels = 0
    for n in range(2, 11):
        for w in range(1, n+1):
            for population in range(7):
                classes = {}
                groups = gcd(n, w)
                for hands in combinations_with_replacement(range(n), population):
                    h = [hands.count(i) for i in range(n)]
                    key = tuple(h[i]-min(h[i % groups::groups]) for i in range(n))
                    trace = tuple(sum((x-p) % n < w for x in hands) for p in range(n))
                    assert classes.setdefault(key, trace) == trace
                    panels += 1
                assert len(classes) == len(set(classes.values())) == size(n, w, population)
                cases += 1
    print(cases, "cases,", panels, "input histograms across windows")
    for m in (32,512):
        for w in (m,m+1):
            print(2*m, w, (size(2*m,w,4*m)-1).bit_length(), "bits")


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Assertions required")
    check()
