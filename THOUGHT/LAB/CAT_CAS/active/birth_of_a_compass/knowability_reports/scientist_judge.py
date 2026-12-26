"""Score-side archive decoders, oracle, analytic alternatives and certificate checker.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash scientist.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
from random import Random

ROOT = Path(__file__).resolve().parents[1] / 'neon_compass_aids/catos/v4/frontier'
ARCHIVES = {
    94085: ('catos_v434_m5_m6_cat0_and_h_star', '2af9c913cb3def0f37c1a127fda0662b78c10c46ed8b8323f03e507cf3dc4c80'),
    95085: ('symmetric_m5_m6_breakthrough_hunt_v425', '75c60e0aeaccb889e8428237ba48042a10481fc1cd4658403e930af8c4691c81'),
    96085: ('catos_v433_sharpened_engine', 'b9701f539726e29549e1f43b68d0aca24e33f6076aca8f9bb76458187617ed12'),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def archive(seed):
    name, pin = ARCHIVES[seed]
    blob = (ROOT / (name + '_results.json')).read_bytes()
    require(sha256(blob).hexdigest() == pin, name + ' changed')
    def walk(d, path):
        if not isinstance(d, dict):
            return
        for k in sorted(d):
            key = path + '/' + k
            if k in ('best_codes15_hex','best_polished_codes15_hex'):
                if seed == 94085 and '/T_12/' not in key:
                    continue
                axes = [(i,i) for i in range(5)] + list(combinations(range(5),2))
                if seed == 95085:  # v425 interleaves the diagonal, v433/434 do not.
                    axes.sort()
                shifts = []
                for code in d[k]:
                    matrix = 0
                    for bit,(i,j) in enumerate(axes):
                        if int(code,16) >> bit & 1:
                            matrix |= (1 << (5*i+j)) | (1 << (5*j+i))
                    shifts.append(matrix)
                if seed == 95085:
                    require(shifts == [int(x,16) for x in d['best_mats25_hex']], 'packing')
                if len(shifts) % 2:
                    shifts.append(0)
                yield key, shifts
            else:
                yield from walk(d[k], key)
    entries = list(walk(json.loads(blob),''))
    require(len(entries) == (1 if seed == 94085 else 4), 'incomplete archive')
    return entries


def layout(seed):
    rng = Random(seed)
    order = list(range(25))
    rng.shuffle(order)
    return order, [rng.getrandbits(25) for _ in range(1024)]


def move(mask, order):
    return sum(1 << order[i] for i in range(25) if mask >> i & 1)


def det(x):
    rows = [(x >> i) & 31 for i in range(0,25,5)]
    for i in range(5):
        pivot = next((j for j in range(i,5) if rows[j] >> i & 1), None)
        if pivot is None:
            return 0
        rows[i], rows[pivot] = rows[pivot], rows[i]
        for j in range(i+1,5):
            if rows[j] >> i & 1:
                rows[j] ^= rows[i]
    return 1


def oracle(shifts, order):
    def ask(x):
        raw = move(x, order)
        return 1 ^ (sum(det(raw ^ h) for h in shifts) % 2)
    return ask


def submasks(x):
    u = x
    while u:
        yield u
        u = (u-1) & x
    yield 0


def truth(shifts):
    # Over F2 signs disappear. Expand every permutation product independently.
    terms = {0}  # leading 1 changes success to error
    for p in permutations(range(5)):
        area = sum(1 << (5*r+c) for r,c in enumerate(p))
        for h in shifts:
            for replaced in submasks(area & h):
                terms.symmetric_difference_update((area ^ replaced,))
    return terms


def interpolation(ask, order, shortcut):
    """Fit through order two. For symmetric shifts one test covers a transpose orbit."""
    terms, paid = set(), {}
    inv = [order.index(i) for i in range(25)]
    trans = [inv[5*(i%5) + i//5] for i in order]
    def sample(mask):
        rep = min(mask, move(mask, trans)) if shortcut else mask
        if rep not in paid:
            paid[rep] = ask(rep)
        return paid[rep]
    for size in range(3):
        for idx in combinations(range(25), size):
            if shortcut and size == 2:
                a,b = (order[i] for i in idx)
                if a//5 == b//5 or a%5 == b%5:
                    continue
            x = sum(1 << i for i in idx)
            if sum(sample(m) for m in submasks(x)) % 2:
                terms.add(x)
    return dict(terms=sorted(terms), paid=list(paid.items()), finished=True)


def invisible(terms,t):
    p = set(terms)
    for i in range(25):
        bit = 1 << i
        if t & bit:
            p ^= {m ^ bit for m in p if m & bit}
    return p == set(terms)


def catalog(terms, order, gold):
    """Learner translates one bit at a time. Judge uses full product substitution."""
    periods = []
    for k in (1,2):
        for subset in combinations(range(25),k):
            t = sum(1 << i for i in subset)
            predicted = invisible(terms,t)
            change = set()
            raw_t = move(t, order)
            for term in gold:
                for u in submasks(term & raw_t):
                    if u:
                        change.symmetric_difference_update((term ^ u,))
            require(predicted == (not change), 'bad translation')
            if predicted:
                periods.append(t)
    live = [t for t in periods if t.bit_count() == 2 and
            all((1<<i) not in periods for i in range(25) if t>>i & 1)]
    return periods, live


def selftest():
    axis = list(range(25))
    require(truth([0,0]) == {0}, 'constant')
    require(len(truth([0])) == 121, 'single unnormalized determinant')
    require(invisible({1,2},3) and not invisible({1,2},1), 'joint')
    require(not invisible({3},3), 'product')
    order = axis[3:] + axis[:3]
    for masks in ([0], [7,3,5,8], [0,1,7,30]):
        f = truth(masks)
        query = oracle(masks, order)
        for x in [0, 1, *layout(173)[1][:64]]:
            require(query(x) == sum(m & move(x,order) == m for m in f) % 2, 'oracle')
