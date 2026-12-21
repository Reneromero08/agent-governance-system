"""Independent finite boards and replay ledger for universal contrasts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_contrast.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, universal control from incomplete experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from hashlib import sha256
import json
from pathlib import Path
from random import Random
from resource import RUSAGE_SELF, getrusage
import sys
from time import perf_counter, process_time

from contrast import Compass
from contrast_proof import audit, validate
from switchyard import Direct, LIMIT, WORD, grid, interpolate, reduce_row


def boards():
    rng = Random(921137)
    for n in (6, 9, 12):
        for regime in ('ordered', 'anchored', 'unrestricted', 'dense'):
            for _ in range(6):
                gates = []
                for i in range(n):
                    if regime == 'dense':
                        terms = []
                        while not terms:
                            terms = [k for k in grid(i) if rng.randrange(2)]
                        gates.append((i, terms, None))
                        continue
                    choices = list(range(i)) if regime == 'ordered' else [j for j in range(n) if i != j]
                    if regime == 'anchored' and i < 2:
                        choices = []
                    args = rng.sample(choices, min(2, len(choices)))
                    keys = range(1 << len(args))
                    options = [t for t in range(1, 1 << len(keys))
                               if all(any((t >> x ^ t >> (x ^ (1 << j))) & 1 for x in keys)
                                      for j in range(len(args)))]
                    gates.append((i, args, rng.choice(options)))
                image = [0]
                basis = []
                while len(basis) < n:
                    v = rng.randrange(1, 1 << n)
                    if v not in image:
                        image += [x ^ v for x in image]
                        basis.append(v)
                rng.shuffle(gates)
                table = []
                for i, args, lut in gates:
                    col = [0]*len(image)
                    for x, shown in enumerate(image):
                        if lut is None:
                            fire = sum(x & t == t for t in args) % 2
                        else:
                            key = sum(((x >> k) & 1) << j for j, k in enumerate(args))
                            fire = (lut >> key) & 1
                        col[shown] = image[x ^ (fire << i)]
                    assert all(col[y] == x for x, y in enumerate(col))
                    table.append(col)
                yield regime, basis, gates, table


class Trip:
    def __init__(self, table):
        self.cols, self.x = table, 0
        self.undo, self.seen = bytearray(), {0}
        self.digest = sha256()

    def step(self, p):
        assert len(self.undo) < LIMIT
        self.undo.append(p)
        self.x = self.cols[p][self.x]
        self.seen.add(self.x)
        self.digest.update(bytes([p, self.x & 255, self.x >> 8]))
        return self.x

    def finish(self):
        for p in reversed(self.undo):
            self.x = self.cols[p][self.x]
        assert self.x == 0
        return dict(reads=len(self.undo), moves=2*len(self.undo),
                    visited=len(self.seen), digest=self.digest.hexdigest())


def graph_compile(funcs, steps):
    n = len(steps)
    def d(p, x):
        return interpolate(funcs[p], x)
    def mixed(p, a, b):
        return d(p, 0) ^ d(p, a) ^ d(p, b) ^ d(p, a ^ b)
    # Derivatives are affine. An affine basis determines whether a
    # parent ever changes the pulse.
    parents = [[i for i, v in enumerate(steps) if any(
        d(p, x) != d(p, x ^ v) for x in [0]+steps)] for p in range(n)]
    words, log = {}, []
    while True:
        for p, incoming in enumerate(parents):
            if p in words or any(i not in words for i in incoming):
                continue
            word = [p]
            if incoming:
                pairs = [(a, b) for a in incoming for b in incoming if a < b and
                         mixed(p, steps[a], steps[b])]
                if pairs:
                    a, b = min(pairs, key=lambda pair: sum(len(words[q]) for q in pair))
                    word = (word+words[a])*2
                    word = (word+words[b])*2
                else:
                    a = min(incoming, key=lambda q: len(words[q]))
                    word = (word+words[a])*2
            if len(word) <= WORD:
                log.append(dict(p=p, word=word, delta=steps[p]))
                words[p] = word
                break
        else:
            return log, parents


def rollup(log):
    return dict(ids=[v['p'] for v in log], length=sum(len(v['word']) for v in log),
                peak=max((len(v['word']) for v in log), default=0))


def walk(table, seed, matched):
    n = len(table)
    meter, obs, rng = Trip(table), Direct(n), Random(seed)
    ranks = lambda: [len(t) for t in obs.tables]
    milestone = None
    for k in range(1, LIMIT+1):
        x, p = meter.x, rng.randrange(n)
        full = obs.accept(x, p, meter.step(p))
        if k == matched or (full and k < matched):
            milestone = ranks()
        if full:
            break
    summary = dict(trip=meter.finish(), ready=full, ranks=ranks(), matched=milestone,
                   needed=len(obs.tests), seen=len(obs.seen), feature_cache=len(obs.features))
    if full:
        compiler, laws, steps = Compass(n), [], []
        for p in range(n):
            values = {}
            for x in grid(n):
                missing, v = reduce_row(obs.tables[p], obs.feature(x), 0)
                assert not missing and v == x ^ table[p][x]
                compiler.laws[p].add(x, v)
                values[x] = v
            laws.append(values)
            step, = set(values.values())-{0}
            steps.append(step)
        graph, parents = graph_compile(laws, steps)
        same = compiler.offline()
        validate(graph, table)
        validate(same, table)
        summary.update(graph=rollup(graph), parents=parents, compiler=rollup(same))
    return summary


def run(i, board):
    regime, basis, gates, table = board
    n = len(table)
    start = process_time()
    meter, live = Trip(table), Compass(n)
    end = live.run(meter.step, 921138+i)
    trip = meter.finish()
    assert live.paid == trip['reads']
    first = process_time()
    direct = walk(table, 921138+i, live.paid)
    second = process_time()
    no_shift = Compass(n)
    for _, p, x, d, via in live.events:
        if not via:
            no_shift.laws[p].add(x, d)
    blind = no_shift.offline()
    validate(blind, table)
    third = process_time()
    cert = audit(live, table)
    assert (end == 'full') == (cert['coverage'] == 1 << n)
    raw = [p for p, col in enumerate(table) if col[0] and all(x ^ y == col[0] for x, y in enumerate(col))]
    digest = sha256(json.dumps(live.events, separators=(',', ':')).encode()).hexdigest()
    row = dict(index=i, regime=regime, n=n, basis=basis, gates=gates, status=end,
               live=rollup(live.log), programs=live.log, raw=raw, trip=trip,
               background=live.walks, solver_calls=live.solve_calls, event_count=len(live.events),
               event_hash=digest, shifted=sum(bool(via) for *_, via in live.events),
               long=live.long, feature_cache=len(live.features.features),
               ranks=[len(law.rows) for law in live.laws],
               records=sum(len(law.known) for law in live.laws),
               direct=direct, no_shift=rollup(blind), audit=cert)
    return row, (first-start, second-first, third-second, process_time()-third)


def main(write):
    path = Path(__file__).with_name('contrast_stream.jsonl')
    old = path.read_text().splitlines(True) if path.exists() else []
    start, cpu = perf_counter(), process_time()
    totals = [0.0]*4
    with path.open('a' if write else 'r') as f:
        for i, board in enumerate(boards()):
            row, timing = run(i, board)
            totals = [a+b for a, b in zip(totals, timing, strict=True)]
            line = json.dumps(row, sort_keys=True, separators=(',', ':'))+'\n'
            if i < len(old):
                assert line == old[i], i
            else:
                assert write
                f.write(line)
                f.flush()
            print(i, row['status'], len(row['programs']), row['trip']['reads'],
                  row['direct']['ready'], row['audit']['paths']['measurement'], flush=True)
        assert i == 71 and len(old) <= i+1
    print('elapsed cpu peakKiB and arm cpu', perf_counter()-start, process_time()-cpu,
          getrusage(RUSAGE_SELF).ru_maxrss, totals)


if __name__ == '__main__':
    assert __debug__ and sys.argv[1:] in (['record'], ['check'])
    main(sys.argv[1] == 'record')
