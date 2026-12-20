"""Can even adaptive use of negative answers remove the 44 refusals?

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B challenge_twins.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, challenge successful beliefs before relying on them
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite permutation model and exact audit bounds only
"""
from itertools import combinations, permutations, product
from check_challenge import profiles, case
from challenge import challenge


def blind(cells, goals):
    # Positions fixed by every harmless change.
    free = set(goals)
    for c in cells:
        if len(set(c)-goals) <= 1:
            free.update(c)
    if len(free) == 1:
        return any(len(c) >= 4 and free.issubset(c) for c in cells)
    if len(free) == 2:
        return any(free.issubset(c) for c in cells)
    return False


def twins(cells, goals):
    n = sum(map(len,cells))
    pairs = list(combinations(range(n),2))
    seen = {}
    for rows in product(*(permutations(c) for c in cells)):
        p = sum(rows, ())
        sig = tuple({p[i],p[j]} == {i,j} for i,j in pairs)
        ok = all(p[i] == i for i in goals)
        if sig in seen and seen[sig] != ok:
            return True
        seen[sig] = ok
    return False


def main():
    conflicts = 0
    for n in range(3,9):
        for profile in profiles(n):
            cells, goals, history = case(profile, None)
            refused = challenge(range(n),history,goals)[2] is None
            assert blind(cells,goals) == refused == twins(cells,goals)
            conflicts += refused
    assert conflicts == 44
    print('Identical full reply vectors with conflicting task truth:', conflicts)
    # Independent deadline comparison with the exact old observation cells.
    worlds = [p for p in permutations(range(8)) if p[:3]==(0,1,2)
              and set(p[6:])=={6,7}]
    assert len(worlds)==12
    def changes(q):
        return {p for p in worlds if {p[i] for i in q} != set(q)}
    pairs = list(combinations(range(8),2))
    faults = set(worlds) - {tuple(range(8))}
    assert max(len(changes(q)) for q in pairs)==10
    assert changes((3,6)) | changes((0,4)) == faults
    assert changes((0,3)) | changes((0,4)) | changes((0,6)) == faults
    print('Five goals: best first question catches 10/11 faults, three anchor checks suffice.')


if __name__ == '__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    main()
