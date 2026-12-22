"""Exact changed-endpoint experiment, with the compiler fully charged.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: changed_endpoint
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error changed_check.py --verify
"""
from array import array
from collections import Counter
from hashlib import sha256
from itertools import permutations, product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__ or array('I').itemsize != 4:
    raise RuntimeError("requires assertions and four-byte unsigned int")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core
from candidates import cand_s5_changed as alg


def unpack(x, w):
    return tuple((x >> j) & 1 for j in range(w))


class Source:
    def __init__(self, x, w):
        self.bits = unpack(x, w)
        self.reads = []

    def __len__(self):
        return len(self.bits)

    def __getitem__(self, i):
        self.reads.append(i)
        return self.bits[i]


def routes():
    stats = Counter()
    # General injections need not commute. Their exit maps here are
    # complement after the respective inverse, so both predict the same y.
    for a, b in product(permutations(range(4)), repeat=2):
        tag = alg.routing(a, b, 4)
        for x, seed in product(range(4), range(2)):
            bank = [seed]
            high = alg.enter(x, bank, a, b, tag)
            stats['cases'] += 1
            if high is None:
                assert a[x] == b[x] and bank == [seed]
                stats['indistinguishable'] += 1
                continue
            z = high*2+bank[0]
            src = Source(x, 2)
            route = alg.decode(src, z, tag)
            assert route == seed and len(src.reads) == 1
            assert a.index(z) != b.index(z)
            assert ((b if route else a).index(z)^3) == (x^3)
            stats['bad_route_wrong'] += (a if route else b).index(z) != x
            stats['omit_damaged'] += bank[0] != seed
            bank[0] = route
            assert bank == [seed]
            stats['one_probe'] += 1
    assert stats['indistinguishable'] and stats['one_probe']
    return dict(stats)


def direct(x, w):
    head, tape = core.oracle_balanced_s5_pingpong(unpack(x, w), w)
    return (head << w) | sum(b << i for i, b in enumerate(tape))


def compile_test(w):
    n = 1 << w
    m = 120*n
    a, b = alg.jumps(w, core.S5)
    assert len(a) == len(b) == m
    tag = alg.routing(a, b, n)
    # Direct endpoint table is a separately billed comparison.
    out = array('I', [0])*n
    stats = Counter()
    for x in range(n):
        out[x] = b[a[x]]
        assert out[x] == a[b[x]] == direct(x, w)
        stats['tape_changed'] += (out[x] & (n-1)) != x
        stats['head_only'] += (out[x] & (n-1)) == x and out[x] != x
        stats['unchanged'] += out[x] == x
        for seed in (0, 1):
            source = Source(x, w)
            bank = [seed]
            z = (b if seed else a)[x]
            code = tag[z]
            ans = alg.predict(source, bank, a, b, tag)
            assert ans == out[x] and bank == [seed]
            assert source.reads[:w] == list(range(w))
            if code == 254:
                assert a[x] == b[x] and source.reads[w:] == list(range(w))
                stats['escape'] += 1
            else:
                assert source.reads[w:] == ([] if code < 2 else [(code-2)//2])
                stats['unique' if code < 2 else 'probe'] += 1
                stats['changed_bank'] += z%2 != seed
            stats['reads'] += len(source.reads)
            stats['restored'] += 1
            for fault in ('route', 'repair'):
                d = [seed]
                wrong = alg.predict(source.bits, d, a, b, tag, fault)
                stats[fault+'_wrong'] += wrong != out[x]
                stats[fault+'_damaged'] += d != [seed]
    assert stats['changed_bank'] == stats['repair_damaged']
    assert not stats['repair_wrong'] and not stats['route_damaged']
    assert len(set(out)) == n
    assert stats['unique']+stats['probe']+stats['escape'] == 2*n
    costs = dict(states=m, local_transitions=480*(n-1),
                 composition_entries=m*(2 if w == 6 else 3),
                 setup_array_peak_bytes=13*m, resident_bytes=9*m,
                 direct_jump_bytes=8*m, direct_endpoint_bytes=4*n,
                 single_replay_transitions=w*w, all_replays=n*w*w)
    return dict(w=w, stats=dict(stats), costs=costs,
                endpoint_hash=sha256(b''.join(v.to_bytes(4,'little') for v in out)).hexdigest()), out


def subsets(mask):
    part = mask
    while part:
        yield part
        part = (part-1) & mask
    yield 0


def partitions(out, w):
    # A value common to the whole subcube can already have been emitted.
    # All nonconstant coordinates must agree to permit merging.
    full = (1 << w)-1
    results = []
    for delta in (False, True):
        f = [v ^ (x if delta else 0) for x, v in enumerate(out)]
        insensitive_edges = sum(f[x] == f[x ^ (1 << j)]
                                for x in range(full+1) for j in range(w))//2
        largest = [0]*(w+1)
        best = [1 << w]*(w+1)
        first = [0]*(w+1)
        for seen in range(full+1):
            k = seen.bit_count()
            unseen = list(subsets(full ^ seen))
            classes = Counter()
            for prefix in subsets(seen):
                base = f[prefix]
                diff = tuple(f[prefix | tail] ^ base for tail in unseen)
                varies = 0
                for d in diff:
                    varies |= d
                classes[diff, base & varies] += 1
            largest[k] = max(largest[k], max(classes.values()))
            best[k] = min(best[k], len(classes))
            if seen == (1 << k)-1:
                first[k] = len(classes)
        lower = [k-(b.bit_length()-1) for k, b in enumerate(largest)]
        results.append(dict(delta=delta, insensitive_edges=insensitive_edges,
                            max_class=largest, clean_lower=lower, best_fixed=best,
                            low_first=first))
    return results


def difference_machine(out, w):
    # A concrete low-first decision DAG. Emit a bit as soon as it is
    # constant. Incoming edges carry the emissions so equal residuals merge.
    full = (1 << (w+7))-1
    levels = [dict() for _ in range(w)]
    arcs = [[] for _ in range(w)]

    def build(k, vals):
        var = 0
        for y in vals:
            var |= vals[0] ^ y
        fixed = full ^ var
        root = (fixed, vals[0] & fixed)
        if k == w:
            return 0, root
        key = (var, tuple(y & var for y in vals))
        if key not in levels[k]:
            edges = []
            for b in (0, 1):
                child, (mask, value) = build(k+1, vals[b::2])
                edges.append((child, mask & var, value & var))
            levels[k][key] = len(arcs[k])
            arcs[k].append(edges)
        return levels[k][key], root

    root, (ready, value) = build(0, [x ^ y for x, y in enumerate(out)])
    for x, answer in enumerate(out):
        state, emitted, y = root, ready, value
        for k in range(w):
            state, mask, data = arcs[k][state][(x >> k) & 1]
            assert not (emitted & mask)
            y |= data
            emitted |= mask
        assert emitted == full and y ^ x == answer
    widths = [len(arc) for arc in arcs]+[1]
    bits = 2*(w+7)+sum(2*widths[k]*(2*(w+7)+(widths[k+1]-1).bit_length())
                       for k in range(w))
    return dict(layer_width=widths, edges=2*sum(widths[:-1]), packed_bits=bits)


def transfer():
    rng = Random(22125606)
    rows = []
    for w in (8, 16, 32, 64, 128):
        totals = Counter()
        for _ in range(8):
            x = rng.getrandbits(w)
            bits = unpack(x, w)
            oracle = core.oracle_balanced_s5_pingpong(bits, w)
            for seed in (0, 1):
                meter = core.SpaceMeter()
                if w == 8:
                    a, b = alg.jumps(w, core.S5)
                    tag = alg.routing(a, b, 1 << w)
                    d = [seed]
                    y = alg.predict(bits, d, a, b, tag)
                    assert d == [seed] and (y >> w, unpack(y, w)) == oracle
                    totals['jumped'] += 1
                else:
                    # Fallback does not touch any bank. No catalytic credit.
                    totals['fallback'] += 1
                assert alg.solve_balanced_s5_pingpong(bits, w, core.S5, meter) == oracle
                meter.assert_balanced()
                totals['examined'] += 1
                totals['changed'] += (0, bits) != oracle
                totals['peak'] = max(totals['peak'], meter.peak_total_bits)
        rows.append(dict(w=w, **totals))
    return rows


def main():
    files = [Path(__file__), Path(core.__file__), Path(alg.__file__), HERE/'CHANGED.md']
    result = dict(sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                  routes=routes(), runs=[])
    for w in (6, 8, 10, 12):
        r, out = compile_test(w)
        r['cuts'] = partitions(out, w)
        r['dag'] = difference_machine(out, w)
        assert r['cuts'][1]['low_first'] == r['dag']['layer_width']
        control = [(1 << w)-1-x for x in range(1 << w)]
        r['control'] = difference_machine(control, w)
        assert max(r['control']['layer_width']) == 1
        result['runs'].append(r)
    result['transfer'] = transfer()
    harness = core.evaluate_balanced_s5_solver(alg.solve_balanced_s5_pingpong)
    for row in harness['records']:
        row.pop('tracemalloc_peak_bytes')
    result['harness'] = harness
    data = json.dumps(result, sort_keys=True, indent=2)+'\n'
    path = HERE/'changed_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['--verify']:
        if data != path.read_text():
            raise ValueError("receipt mismatch")
    else:
        raise SystemExit("use --record or --verify")
    print(path.name, sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
