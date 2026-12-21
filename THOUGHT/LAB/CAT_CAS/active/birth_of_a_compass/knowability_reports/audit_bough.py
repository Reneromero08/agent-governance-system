"""Independent route generator, certificate verifier and round accountant.

FRAME: readout
OFF-FRAME: adaptive diagnosis on anonymous directory services
CARRIER: catalytic_tape
REPRO: python3 -B audit_bough.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inferring which earlier answers have to generate new experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
from hashlib import sha256
from random import Random
from time import process_time
import sys

from audit_vantage import ROOT, pack, digest, transition, envelope, open_record
from bough import learn, memory, submit

KIND = 'compass.bough.v1'
ARMS = ('live', 'suffix', 'fixed', 'direct', 'short', 'extra')


def device(j):
    rng = Random(991601+(j if j < 4 else 0))
    alphabet = list('abc')
    rng.shuffle(alphabet)
    rename = str.maketrans('abc', ''.join(alphabet))
    menus = [('a', 'bc'), ('ab', 'c'), ('b', 'ca'), ('ac', 'bb')]
    types = [[0], [0,1,2,3], [0,0,1,1], [0,0,0,1], [0]*7+[1]][j]
    result = []
    for i, t in enumerate(types):
        a, b = sorted(w.translate(rename) for w in menus[t])
        if j == 4:
            nxt = min(i+1, 7)
            result.append([[a, nxt], [b, nxt]])
        else:
            result.append([[a, i], [b, (i+1) % len(types)]])
    return result, rng


def route(graph, d, x):
    q, w = 0, ''
    hits = {''}
    for i in reversed(range(d)):
        s, q = graph[q][(x >> i) & 1]
        w += s
        hits.add(w)
    return hits, w


def verify(model, graph, proof):
    # Check all continuations, not just test orders. A failure returns
    # a shortest common path with different next legal segments.
    queue = [(0, 0, [])]
    seen = set()
    for a, b, path in queue:
        if (a,b) in seen:
            continue
        seen.add((a,b))
        m, g = dict(model[a]), dict(graph[b])
        if m.keys() != g.keys():
            return dict(equivalent=False, path=path, candidate=sorted(m), actual=sorted(g))
        queue.extend((m[s], g[s], path+[s]) for s in sorted(g))
    assert len({i for i,_ in seen}) == len(model)
    reps = proof['representatives']
    states = []
    for i, p in enumerate(reps):
        a = b = 0
        for s in p:
            a, b = dict(model[a])[s], dict(graph[b])[s]
        assert a == i
        states.append(b)

    def accepts(q, w):
        while w:
            options = [(s, r) for s, r in graph[q] if w.startswith(s)]
            if not options:
                return False
            (s, q), = options
            w = w[len(s):]
        return True

    pairs = set()
    for i, j, tail in proof['witnesses']:
        w = ''.join(tail)
        assert accepts(states[i], w) != accepts(states[j], w)
        pairs.add((i,j))
    assert len(pairs)*2 == len(model)*(len(model)-1)
    return dict(equivalent=True, pairs=len(pairs), reachable=len(seen))


class Meter:
    def __init__(self):
        self.tape = bytearray([163, 19])
        self.pin = digest(self.tape)
        self.trace = sha256()
        self.calls = self.rounds = self.inputs = 0

    def bit(self, hits, w):
        self.calls += 1
        self.inputs += len(w)
        x = int(w in hits)
        before = self.tape[0]
        self.tape[0] ^= x
        y = before ^ self.tape[0]
        self.tape[0] ^= x
        assert digest(self.tape) == self.pin
        self.trace.update(w.encode()+bytes([y]))
        return y

    def ask(self, batch):
        self.rounds += 1
        self.trace.update(b'|')
        return [self.bit(self.hits, w) for w in batch]

    def totals(self):
        return dict(calls=self.calls, rounds=self.rounds, input_bytes=self.inputs,
                    trace=self.trace.hexdigest(), restoration=self.pin)


def evaluate(mode, model, graph, d, orders):
    t = process_time()
    meter = Meter()
    score = Counter()
    first = None
    failed = []
    for x in orders:
        meter.hits, truth = route(graph, d, x)
        c, r = meter.calls, meter.rounds
        answer = submit(meter.ask, d, model, mode)
        assert meter.calls-c == d+int(mode=='extra')
        assert meter.rounds-r == d-int(mode in ('extra', 'short'))
        score['submitted'] += len(answer)
        score['correct'] += int(answer == truth)
        if answer != truth:
            failed.append(x)
            if first is None:
                first = dict(index=x, predicted=answer, required=truth)
        meter.trace.update(b'='+answer.encode())
    result = dict(n=len(orders), correct=score['correct'], output_bytes=score['submitted'],
                  first_error=first, failed_orders=digest(pack(failed)), **meter.totals())
    return result, process_time()-t


def trial(j, state, history, cpu):
    graph, rng = device(j)
    refs = [route(graph, 7, i)[0] for i in range(128)]
    rng.shuffle(refs)
    meter = Meter()

    def read(i, w):
        assert meter.calls < 12000
        meter.trace.update(bytes([i]))
        meter.rounds += 1
        return meter.bit(refs[i], w)

    t = process_time()
    model, observed, proof = learn(read, len(refs), 'abc', 2, 4)
    cpu['learn'] += process_time()-t
    t = process_time()
    suffix = memory(observed)
    cpu['suffix_build'] += process_time()-t
    t = process_time()
    key = str(j)
    new = {**state, key:model}
    history.append(transition(state, new, 'infer continuation classes', j))
    packet = envelope(KIND, new, history, 'select grammar by service handle')
    state = open_record(packet, digest(packet), KIND)
    assert state == new
    cpu['transfer'] += process_time()-t
    t = process_time()
    certificate = verify(state[key], graph, proof)
    cpu['verify'] += process_time()-t
    result = dict(service=j, calibration=meter.totals(), proof=proof, check=certificate,
                  bytes=dict(model=len(pack(model)), suffix=len(pack(list(suffix.items()))),
                             learned_menus=len(pack(list(observed.items()))), packet=len(packet),
                             direct=len(pack(graph)), fixed=len(pack([model[0]]))),
                  pin=digest(packet), tasks={})
    for d, orders in [(12, range(4096)), (96, [rng.getrandbits(96) for _ in range(64)])]:
        scores = {}
        for arm in ARMS:
            selected = {'suffix':suffix, 'live':state[key], 'fixed':[model[0]]}.get(arm, graph)
            scores[arm], dt = evaluate(arm, selected, graph, d, orders)
            cpu[arm] += dt
        result['tasks'][str(d)] = scores
        print(j, d, meter.calls, certificate, {k:v['correct'] for k,v in scores.items()}, flush=True)
    return result, state, packet


def main(mode):
    assert __debug__ and mode in ('record', 'check')
    start = process_time()
    cpu, events, history, state = Counter(), [], [], {}
    for j in range(5):
        record, state, packet = trial(j, state, history, cpu)
        events.append(record)
    for name, raw in [('bough_stream.jsonl', b''.join(pack(x)+b'\n' for x in events)),
                      ('bough.holo', packet)]:
        path = ROOT/name
        if mode == 'record':
            with path.open('xb') as out:
                out.write(raw)
        assert path.read_bytes() == raw
        print(name, len(raw), digest(raw))
    print('process seconds', process_time()-start, dict(cpu))
    assert events[0]['calibration'] == events[-1]['calibration']
    assert events[-1]['check']['equivalent'] is False
    assert events[-1]['tasks']['12']['live']['first_error']
    for e in events:
        assert e['tasks']['12']['short']['correct'] == 3072
        for scores in e['tasks'].values():
            for k in ('extra', 'direct'):
                assert scores[k]['correct'] == scores[k]['n']
            if e['service'] < 4:
                assert e['check']['equivalent']
                assert scores['live']['trace'] == scores['direct']['trace']


if __name__ == '__main__':
    main(sys.argv[1])
