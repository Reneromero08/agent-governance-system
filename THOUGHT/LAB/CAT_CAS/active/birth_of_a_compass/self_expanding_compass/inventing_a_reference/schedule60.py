"""Exposures for hidden returns. A date can interrogate several different periods.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from collections import Counter
from random import Random

END = 4063
FUTURE = 4096
LIMIT = 639
SIZE = 128
COUNT = 8


def ladder(d,limit=LIMIT):
    # If a cell is covered at k*d it is covered at every divisor of k*d.
    n = limit//d
    return tuple(d*k for k in range(n//2+1,n+1))


def opportunities(start,periods,seen,work,end=END,future=FUTURE,size=SIZE):
    # A node is a single possible surprise in a future class of a
    # longer law. Earlier observations rule out changes in that class.
    rows = [[] for _ in range(end-start)]
    live = 0
    work["rows"] += end-start
    for h in periods:
        known = {u%h for u in seen}
        work["known"] += len(seen)*2
        for j in range(min(size,h)):
            target = future+j
            work["nodes"] += 3
            if target%h in known:
                continue
            t = target-((target-start)//h)*h
            for date in range(t,end,h):
                rows[date-start].append(live)
                work["connect"] += 2
            live += 1
    return rows,live


def threshold(code,i,length,n):
    return (code>>(4*(i*COUNT//length))&15)*n


def simulate(code,scene):
    rows,live,n,cap,ok = scene
    covered = bytearray(live)
    cost = gain = 0
    for i,sites in enumerate(rows):
        if not sites:
            continue
        add = sum(1-covered[k] for k in sites)
        if add and add*16>=threshold(code,i,len(rows),n):
            cost += 1
            if ok[i]:
                gain += add
                for k in sites:
                    covered[k] = 1
            if cost==cap:
                break
    return gain,cost


def school(seed):
    # No historical tapes. Evolve only from synthetic collisions.
    rng = Random(seed)
    work = Counter()
    scenes = []
    for j in range(48):
        d = rng.randrange(12,57)
        widths = ladder(d)
        a = rng.randrange(800,1730)
        prefix = rng.sample(range(640,a),rng.randrange(36,108))
        rows,live = opportunities(a,widths,prefix,work)
        cap = rng.randrange(335,520)
        rate = rng.randrange(4,8)
        ok = bytes(rng.randrange(8)<rate for _ in rows)
        scenes.append((rows,live,len(widths),cap,ok))
    return scenes,work
