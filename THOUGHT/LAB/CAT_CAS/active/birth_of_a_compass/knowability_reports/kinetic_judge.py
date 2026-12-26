"""CatOS archive boundaries and independent symbolic judge.

FRAME: readout
OFF-FRAME: binary response reconstruction on archived software experiments
CARRIER: software_orbit
REPRO: bash kinetic.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a transferable experimental policy from contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: black-box queries, supplied grammar and symbolic offline check
"""
import ast
from hashlib import sha256
from itertools import permutations
import json
from pathlib import Path
from random import Random

from scientist_judge import archive, ROOT, require, submasks, truth

HERE = Path(__file__).resolve().parent
TEST = (HERE/'KINETIC_TEST.md').read_text()
SOURCES = [
    (5, 'wall3_det5_strike', 'm5_t12_hunt', 'best_tuple_hex', 1),
    (5, 'wall3_frontier_strike2', '', 'tuple_hex', 4),
    (5, 'm4_nonzerosum_and_m5_t12_assault_v424', 'part4_', 'best_tuple_hex', 1),
    (6, 'unified_schur_tower_and_m6_hunt_v416', 'm6_exact', 'best_tuple_hex', 2),
    (6, 'm4_m6_subtower_assault_v417', 'm6_t18', 'best_tuple_hex', 1),
    (6, 'm6_lookahead_cliff_assault_v420', '', 'overall_best_tuple_hex', 1),
]


def pinned(filename, marker):
    blob = (ROOT/filename).read_bytes()
    require(any(marker in line and sha256(blob).hexdigest() in line
                for line in TEST.splitlines()), filename+' differs from preregistration')
    return blob


def reference():
    name = 'wall3_det5_triton_hunter.py'
    tree = ast.parse(pinned(name, name))
    # Keep the reviewed CPU definition alone. Never initialize the GPU hunter.
    fn, = [f for f in tree.body if isinstance(f, ast.FunctionDef) and f.name == 'det_f2_ref']
    env = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), name, 'exec'), env)
    return env['det_f2_ref']


def walk(data, key, path=''):
    if isinstance(data, dict):
        for name in sorted(data):
            label = path+'/'+name
            if key == name:
                yield label, [int(x,16) for x in data[name]]
            else:
                yield from walk(data[name], key, label)


def polynomial(m, shifts):
    out = {0}
    for p in permutations(range(m)):
        monomial = sum(1 << (m*i+j) for i,j in enumerate(p))
        for h in shifts:
            for chosen in submasks(h & monomial):
                out.symmetric_difference_update((monomial ^ chosen,))
    return frozenset(out)


def panel(m):
    seen = {}
    if m == 5:
        for seed in (94085,95085,96085):
            for key, old in archive(seed):
                seen[frozenset(truth(old))] = '085/'+str(seed)+key
    targets, excluded = [], {}
    for width, name, marker, key, count in SOURCES:
        if width != m:
            continue
        raw = pinned(name+'_results.json', name)
        rows = [(label,v) for label,v in walk(json.loads(raw), key) if marker in label]
        require(count == len(rows), 'archive structure')
        for keypath, h in rows:
            require(h and all(0 <= x < (1 << (m*m)) for x in h), 'packing')
            if len(h)%2:
                h.append(0)
            poly = polynomial(m,h)
            if poly in seen:
                excluded[name+keypath] = seen[poly]
            else:
                seen[poly] = name+keypath
                targets.append((name+keypath,h,poly))
    return targets, excluded


def mapping(width, seed):
    order = list(range(width))
    Random(seed).shuffle(order)
    return order


def move(x, order):
    out = 0
    while x:
        bit = x & -x
        out |= 1 << order[bit.bit_length()-1]
        x ^= bit
    return out


def identities(labels, order, m):
    # Exact complementary-minor test independent of sampled backgrounds.
    # A nonzero derivative is indexed by occupied rows and columns.
    known, errors = {0:None}, []
    for pair, signature in labels.items():
        a,b = [divmod(j,m) for i,j in enumerate(order) if pair >> i & 1]
        rows, cols = frozenset((a[0],b[0])), frozenset((a[1],b[1]))
        key = (rows,cols) if len(rows) == len(cols) == 2 else None
        if known.setdefault(signature, key) != key:
            errors.append(pair)
    return errors


class Budget:
    def __init__(self, m, order, det):
        self.used = 0
        self.det_calls = 0
        self.m, self.order, self.det = m, order, det

    def port(self, shifts=None):
        paid = {}

        def query(x):
            require(0 <= x < 1 << len(self.order), 'bad mask')
            if x not in paid:
                if self.used >= 120000:
                    raise OverflowError('panel cap')
                v = move(x, self.order)
                self.used += 1
                if shifts is None:
                    self.det_calls += 1
                    paid[x] = self.det(v, self.m)
                else:
                    self.det_calls += len(shifts)
                    paid[x] = 1 ^ (sum(self.det(v ^ h,self.m) for h in shifts) & 1)
            return paid[x]
        return query, paid
