"""Replay the three diagnostic rounds on selective source access.

FRAME: calibration
CARRIER: catalytic_tape
MOONSHOT_BRANCH: selective_source_frontier
CORE_TARGET: balanced_s5_pingpong
BRANCH_STATUS: PRUNED
REPRO: python3 -B -W error reread_check.py --verify
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
from random import Random
import sys

if not __debug__:
    raise RuntimeError("require assertions")
HERE = Path(__file__).resolve().parent
CORE = HERE.parents[1]/'c_wall_2_multitape/moonshot_core'
sys.path.insert(0, str(CORE))
import core_wall2_harness as core


def retained(i, s, left):
    return i < s if left else (i == 0 or i > 6-s)


def identity(x, s, bank, omit=False):
    # Keep the first bit, if any. It selects the end for the remaining slots.
    saved = []
    j = 0
    for i in range(6):
        bit = x[i]
        if retained(i, s, not saved or not saved[0]):
            saved.append(bit)
        else:
            bank[j] ^= bit
            j += 1
    probes = []
    trace = []
    for r in range(1, 6):
        addresses = []
        a = j = 0
        for i in (range(5, -1, -1) if r%2 else range(6)):
            if retained(i, s, not saved or not saved[0]):
                bit = saved[s-1-a if r%2 else a]
                a += 1
            else:
                bit = x[i]
                addresses.append(i)
                if r == 5 and not omit:
                    bank[5-s-j] ^= bit
                j += 1
            trace.append(bit)
        probes.append(tuple(addresses))
    return trace, probes


def tight():
    rows = []
    for s in range(7):
        masks = set()
        cases = fails = 0
        for x in product(range(2), repeat=6):
            for seed in product(range(2), repeat=6-s):
                d = list(seed)
                trace, reads = identity(x, s, d)
                assert trace == list(x[::-1]+x)*2 + list(x[::-1])
                assert tuple(d) == seed
                assert all(len(set(p)) == len(p) == 6-s for p in reads)
                masks.add(reads[0])
                d = list(seed)
                assert identity(x, s, d, True) == (trace, reads)
                fails += tuple(d) != seed
                cases += 1
        assert fails == cases - 64
        rows.append(dict(s=s, cases=cases, omitted_faults=fails,
                         addresses=sorted(masks), extra_reads=5*(6-s)))
    return rows


from candidates import cand_s5_reread as alg


class Source:
    def __init__(self, x):
        self.x = x
        self.log = []

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        assert 0 <= i < len(self)
        self.log.append(i)
        return self.x[i]


class Trace:
    id_elem = core.S5.id_elem

    def __init__(self, x, mixed):
        self.tape = list(x)
        self.calls = self.q = 0
        self.mixed = mixed

    def step(self, q, b, direction):
        w = len(self.tape)
        r, j = divmod(self.calls, w)
        i = w-1-j if direction else j
        assert r % 2 == direction and b == self.tape[i] and q == self.q
        if self.mixed:
            self.tape[i] ^= int(i % 32 == 0)
        else:
            step = core.S5.step_rl if direction else core.S5.step_lr
            self.q, self.tape[i] = step(q, b)
        self.calls += 1
        return self.q, self.tape[i]

    def step_lr(self, q, b):
        return self.step(q, b, 0)

    def step_rl(self, q, b):
        return self.step(q, b, 1)


def one(x, seed, mixed=False):
    w = len(x)
    n = len(seed)
    trace = Trace(x, mixed)
    meter = core.SpaceMeter()
    src = Source(x)
    dirty = list(seed)
    metrics = Counter()
    before = 0
    live = peak = 0
    seen = set()

    def event(r, i, packed, compact, tests, v, q):
        nonlocal before, live, peak
        start = 8*i
        size = min(w-start, 8)
        count = size if packed is not False else tests
        assert src.log[before:] == list(range(start, start+count))
        before += count
        if r:
            live -= 2 if packed else size+1
            assert live >= 0
            seen.update(range(start, start+count))
            metrics['rebuild'] += size if packed else 0
            metrics['tests'] += tests
            metrics['failed_tests'] += tests if compact is False else 0
            metrics['repair_events'] += int(packed)
        if r == w:
            return
        assert q == trace.q
        delta = sum((x[start+j]^trace.tape[start+j]) << j for j in range(size))
        assert compact == (delta in (0, (1<<size)-1))
        assert v == sum(trace.tape[start+j] << j for j in range(size))
        live += 2 if compact else size+1
        peak = max(peak, live)
        metrics['packs'] += int(compact)
        metrics['raw'] += int(not compact)
        if r:
            metrics['to_raw'] += int(packed and not compact)
            metrics['to_compact'] += int(not packed and compact)
        if trace.calls % w == 0:
            metrics['row_bits_sum'] += live
            metrics['rows_smaller'] += int(live < w)

    got = alg.evaluate(src, w, trace, dirty, meter, event)
    meter.assert_balanced()
    assert tuple(dirty) == seed and trace.calls == w*w
    assert got == (trace.q, tuple(trace.tape))
    assert live == 0 and before == len(src.log)
    assert metrics['rebuild']+metrics['tests'] == len(src.log)-w
    assert metrics['packs'] == metrics['repair_events']
    assert metrics['packs']+metrics['raw'] == n*w
    assert meter.peak_total_bits == peak + alg.overhead(w, w) + n
    # The direct comparator receives exactly the same probes, with no bank.
    src2, other, meter2 = Source(x), Trace(x, mixed), core.SpaceMeter()
    assert alg.evaluate(src2, w, other, None, meter2) == got
    meter2.assert_balanced()
    assert src2.log == src.log and other.calls == w*w
    assert meter2.peak_total_bits+n == meter.peak_total_bits
    if mixed:
        assert got == (0, tuple(b ^ ((w%2) * (i%32 == 0)) for i, b in enumerate(x)))
    else:
        assert got == core.oracle_balanced_s5_pingpong(x, w)
    metrics.update(cases=1, gates=w*w, peak=peak, clean=meter2.peak_total_bits,
                   borrowed=n, raw_clean=w+6*w.bit_length()+22, reads=before,
                   reread_addresses=len(seen), rereads=before-w)
    return metrics


def small():
    rows = []
    for w in range(1, 10):
        counts = Counter()
        for x in product(range(2), repeat=w):
            for seed in product(range(2), repeat=(w+7)//8):
                m = one(x, seed)
                for key in ('cases', 'gates', 'reads', 'packs', 'raw',
                            'to_raw', 'to_compact', 'rereads'):
                    counts[key] += m[key]
                expected = core.oracle_balanced_s5_pingpong(x, w)
                for f in ('sign', 'repair'):
                    d = list(seed)
                    ans = alg.evaluate(x, w, core.S5, d, fault=f)
                    counts[f+'_bad_output'] += int(ans != expected)
                    counts[f+'_bad_bank'] += int(tuple(d) != seed)
        rows.append(dict(w=w, **counts))
    for key in ('sign_bad_output', 'repair_bad_bank', 'to_raw', 'to_compact'):
        assert sum(row[key] for row in rows)
    return rows


def held():
    rng = Random(22123017)
    rows = []
    for w in (8, 16, 32, 64, 128):
        for index in range(8):
            x = tuple(rng.randrange(2) for _ in range(w))
            seed = tuple(rng.randrange(2) for _ in range(w//8))
            rows.append(dict(w=w, case=index, actual=one(x, seed),
                             mixed=one(x, seed, True)))
    return rows


def harness():
    results = {}
    for name, solve in [('raw', core._baseline_direct_s5),
                        ('adaptive', alg.solve_balanced_s5_pingpong)]:
        result = core.evaluate_balanced_s5_solver(solve)
        for row in result['records']:
            row.pop('tracemalloc_peak_bytes')
        results[name] = result
    return results


def main():
    files = [Path(__file__), Path(core.__file__), Path(alg.__file__), HERE/'REREAD.md']
    receipt = dict(sources={p.name: sha256(p.read_bytes()).hexdigest() for p in files},
                   identity=tight(), exhaustive=small(), harness=harness(), held=held())
    data = json.dumps(receipt, sort_keys=True, indent=2)+'\n'
    path = HERE/'reread_receipt.json'
    if sys.argv[1:] == ['--record']:
        with path.open('x') as f:
            f.write(data)
    elif sys.argv[1:] == ['--verify']:
        if path.read_text() != data:
            raise ValueError("receipt changed")
    else:
        raise SystemExit("use --record or --verify")
    print(path.name, sha256(data.encode()).hexdigest())


if __name__ == '__main__':
    main()
