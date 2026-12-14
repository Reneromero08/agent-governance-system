"""Recover a missing starting move from paired register observations.

FRAME: bridge
CONSTRUCTION INPUTS: installed reader, bit widths and observation interface
VERIFICATION INPUTS: exact translation checker on the finite machine
CARRIER: catalytic_tape
REPRO: python -B test_complete_turns.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to expand an inherited family of invisible actions by composition
BRANCH_STATUS: OPEN
OFF_MOONSHOT: paired binary registers with supplied arithmetic and an exact counterexample interface
"""
from collections import defaultdict
from evidence import check
from turn_program import initial, grow


def paired_moves(width, total, mask, observe):
    # Invariance under (a,b) implies O(a,0) == O(0,-b).
    # Join on the observation. Never equate a collision with a proof.
    left = defaultdict(list)
    # Shortest cycles first. Reader 36 corrects a failed lift with the
    # starting displacement. A longer cycle can skip that correction.
    for j in reversed(range(width)):
        if mask >> j & 1:
            a = 1 << j
            left[observe(a)].append(a)
    modulus = 1 << (total-width)
    for j in reversed(range(total-width)):
        if mask >> (width+j) & 1:
            b = 1 << j
            for a in left.get(observe((-b % modulus) << width), ()):
                yield a,b


def certify(table, width, move):
    nx,ny = 1 << width, 1 << (table.n-width)
    dx,dy = move
    def shift(z):
        return (z % nx + dx) % nx + nx * ((z // nx + dy) % ny)
    for z in table.states:
        w = shift(z)
        if table.out[w] != table.out[z] or table.next[w] != shift(table.next[z]):
            return False
    return True


def solve(reader, table, width):
    check(0 < width < table.n, 'Two nonempty registers required')
    start,history = initial(reader,table,width)
    moduli = (1 << width, 1 << (table.n-width))
    queries = checks = 0
    def valid(move):
        nonlocal checks
        checks += 1
        return certify(table,width,move)
    def observe(x):
        nonlocal queries
        queries += 1
        return table.point((),x)
    if start is None or not valid(start):
        candidates = paired_moves(width,table.n,history['support']['mask'],observe)
        start = next((move for move in candidates if valid(move)),None)
    plan = grow(reader[36],moduli,start,valid) if start is not None else None
    return dict(start=start,plan=plan,extra_points=queries,checks=checks)
