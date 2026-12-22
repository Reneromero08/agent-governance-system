"""Rebuild both policy learners, seal, then measure exact recovery costs.

FRAME: readout
OFF-FRAME: lossless byte retrieval by batched prefix verification
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_draft.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn an experimental search program from its own rejected branches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline byte-stream verification, no inference speed or hardware claim
"""
from hashlib import sha256
import json
from resource import RUSAGE_SELF, getrusage
import subprocess
import sys
from time import monotonic, process_time

from audit_graft import ROOT, pack, digest, open_record, envelope, transition, seal
from geometry import move
from draft import Past, propose, fit

LAB = ROOT.parents[3]
PLAN = LAB/'_research/gates/compass-counterfactual/068.plan.json'
PIN = 'f2df8c97ea54135fa7b9f572f75eaa9b11d2bcdb490889fb2beea0e3356fb603'
REV = '0d556148c49ccba5892dba914010a3b9fa6a05a4'
KIND = 'compass.draft.v1'


def git(*args):
    return subprocess.check_output(['git', *args], cwd=LAB)


def sample(root, ext, seen):
    files = []
    for line in git('ls-tree', '-rlz', REV, '--', root).split(b'\0'):
        if not line:
            continue
        info, name = line.split(b'\t', 1)
        mode, tag, oid, size = info.split()
        if (mode in (b'100644', b'100755') and tag == b'blob' and int(size) >= 6144
                and name.endswith(ext) and not name.endswith(b'/AGENTS.md')
                and b'/birth_of_a_compass/' not in name):
            files.append((digest(b'draft/'+name), name, oid))
    data = []
    for _, name, oid in sorted(files):
        if oid in seen:
            continue
        seen.add(oid)
        tape = git('cat-file', 'blob', oid)[1024:5632]
        assert len(tape) == 4608
        data.append((dict(path=name.decode(), blob=oid.decode(), excerpt=digest(tape)), tape))
        if len(data) == 12:
            return data
    raise ValueError(root)


def receipt(suffix, nodes):
    hit = max((len(p) for p in nodes if suffix.startswith(p)), default=0)
    raw, stamp = move(suffix[:hit+1])
    assert stamp['restored']
    return raw, hit


def play(tape, mode, program, examples, independent):
    past = Past(tape[:4096], independent)
    calls = executed = proposed = depth = accepted = largest = 0
    trace = sha256()
    while len(past.raw) < len(tape):
        remain = len(tape)-len(past.raw)
        nodes, offered, count = propose(past, remain, mode, program, examples is not None)
        assert 1 <= len(nodes) <= 16 and len(set(nodes)) == len(nodes)
        assert all(0 < len(p) <= remain and (len(p) == 1 or p[:-1] in nodes) for p in nodes)
        trace.update(bytes([len(nodes)]))
        for p in nodes:
            trace.update(bytes([len(p)])+p)
        reply, hit = receipt(tape[len(past.raw):], nodes)
        trace.update(bytes([len(reply)])+reply)
        if examples is not None:
            assert len(offered) == count
            for p, record in offered:
                assert len(p) == 1 or p[:-1] in nodes
                assert len(p) <= len(reply) or not p.startswith(reply)
                examples.append(record+bytes([reply.startswith(p)]))
        past.add(reply)
        calls += 1
        accepted += hit
        executed += len(nodes)
        proposed += count
        depth = max(depth, max(map(len, nodes)))
        largest = max(largest, len(nodes))
    assert past.raw == tape and 0 < calls <= 512
    return dict(calls=calls, executed=executed, proposed=proposed, depth=depth,
                largest=largest, accepted=accepted, actions=trace.hexdigest(),
                decoded=digest(past.raw))


def run(data, program, mode='edit', examples=None, independent=False):
    rows = [play(tape, mode, program, examples, independent) for _, tape in data]
    return dict(files=rows, **{k: sum(row[k] for row in rows)
                              for k in ('calls', 'proposed', 'executed', 'accepted')})


def changed(tree):
    if isinstance(tree, int):
        return tree != 0
    return changed(tree[2]) or changed(tree[3])


def advance(program, tree):
    payload = dict(program=program+[tree])
    # A fresh packet has one transition. The parent digest carries the lineage.
    change = transition(dict(program=program), payload, 'project', 0)
    raw = envelope(KIND, payload, [change], 'install before new experience')
    restored = open_record(raw, digest(raw), KIND)
    assert restored == payload
    return restored['program'], digest(raw)


def lineage(practice, dev, adaptive, clock):
    program, training, development = [], [], [run(dev, [])]
    for i in range(8):
        if i == 0 or adaptive:
            examples = []
            log = run(practice, program, examples=examples)
            training.append(dict(log=log, inventory=digest(b''.join(examples)),
                                 hits=sum(row[-1] for row in examples)))
        tree = fit(examples, program)
        if not changed(tree):
            break
        program, pin = advance(program, tree)
        development.append(dict(run(dev, program), packet=pin))
        clock(('adaptive' if adaptive else 'fixed', i+1, development[-1]['calls']))
    selected = min(range(len(development)), key=lambda k: development[k]['calls'])
    return dict(program=program, training=training, development=development,
                selected=selected, size=len(pack(program[:selected])))


def grade(data, sealed, clock):
    adaptive, fixed = sealed['adaptive'], sealed['fixed']
    live = adaptive['program'][:adaptive['selected']]
    static = fixed['program'][:fixed['selected']]
    rivals = dict(integer=run(data, []), wb=run(data, [], 'wb'), mle=run(data, [], 'mle'),
                  copy=run(data, [], 'copy'), first=run(data, adaptive['program'][:1]),
                  fixed=run(data, static))
    base = min(rivals, key=lambda k: rivals[k]['calls'])
    current = run(data, live)
    assert current == run(data, live, independent=True)
    cuts = []
    longest = streak = 0
    for i in range(len(live)):
        cut = run(data, live[:i]+live[i+1:])
        cuts.append(cut)
        streak = streak+1 if cut['calls'] > current['calls'] else 0
        longest = max(longest, streak)
    clock((current['calls'], {k:v['calls'] for k,v in rivals.items()},
           [v['calls'] for v in cuts]))

    def arm(result):
        b = rivals[base]['calls']
        costs = {'files':len(data), 'nodes per query':max(f['largest'] for f in result['files']),
                 'calls per file':max(f['calls'] for f in result['files'])}
        return dict(value=(10000*result['calls']+b-1)//b, costs=costs)

    return (dict(data=[m for m, _ in data], live=current, rivals=rivals, cuts=cuts, best=base),
            dict(candidate=arm(current), baseline=arm(rivals[base]), noise=0,
                 uncertainty=0, valid=True, signal=longest))


def main(mode):
    assert __debug__ and mode in ('record', 'check') and digest(PLAN.read_bytes()) == PIN
    cpu, wall = process_time(), monotonic()

    def clock(item):
        elapsed = process_time()-cpu
        print(item, 'CPU', round(elapsed, 3), flush=True)
        if mode == 'record' and elapsed >= 1800:
            raise TimeoutError(item)

    seen = set()
    py, md = [sample('CAT_CAS/active', suffix, seen) for suffix in (b'.py', b'.md')]
    practice, dev = py[:8]+md[:8], py[8:]+md[8:]
    adaptive = lineage(practice, dev, True, clock)
    fixed = lineage(practice, dev, False, clock)
    assert adaptive == lineage(practice, dev, True, clock)
    payload = dict(plan=PIN, revision=REV, practice=[m for m, _ in practice],
                   development=[m for m, _ in dev], adaptive=adaptive, fixed=fixed)
    raw = envelope(KIND, payload, [transition({}, payload, 'project', 0)], 'freeze before transfer')
    seal('draft.holo', raw, mode == 'record')
    sealed = open_record(raw, digest(raw), KIND)
    assert payload == sealed
    clock(('selected', adaptive['selected'], fixed['selected']))
    ledger, pairs = {}, {}
    sources = [('EIGEN_HOLO', b'.py'), ('FORMULA', b'.md')]
    for label, (root, ext) in zip(json.loads(PLAN.read_bytes())['holdouts'], sources, strict=True):
        ledger[label], pairs[label] = grade(sample(root, ext, seen), sealed, clock)
    print(pairs)
    seal('draft_ledger.json', pack(dict(seal=digest(raw), families=ledger))+b'\n', mode == 'record')
    seal('draft_pairs.json', pack(dict(plan_sha256=PIN, trials=['draft'], rows=pairs))+b'\n',
         mode == 'record')
    clock(('elapsed', monotonic()-wall, 'peak KiB', getrusage(RUSAGE_SELF).ru_maxrss))


if __name__ == '__main__':
    main(sys.argv[1])
