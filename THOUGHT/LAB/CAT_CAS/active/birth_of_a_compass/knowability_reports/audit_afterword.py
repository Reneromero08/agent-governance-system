"""Grade the same inferred program on two observation interfaces.

FRAME: readout
OFF-FRAME: endpoint audits on anonymous finite histories
CARRIER: catalytic_tape
REPRO: python3 -B audit_afterword.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning signed tests and reusing their failures as probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
from hashlib import sha1, sha256
from itertools import product
from time import process_time
import sys

from afterword import learn, words, recover, direct
from audit_bough import Meter, ROOT, pack, envelope, digest, transition, open_record, KIND
from bough import submit

OLD = '4ff62648cfd7fa3d979c2c4484dd94a2ad946922a31b02a34fb3198f7365030e'
NEW = 'compass.afterword.v1'
ARMS = ('live','no_reuse','blind','stock','warm')
SOURCES = [('bough.py','131a47f34b38d1ac6ec97066a41ddccf2619c508'),
           ('relay_cert.py','837e650f2f75051eed88dc9058caf89bedc33dd8')]


class Limit(Exception):
    pass


def fixtures():
    for name in ('normal','deep','silent','proof'):
        d = 96 if name == 'proof' else 12
        for i in ([2**96-1] if d == 96 else range(4096)):
            bits = f'{i:0{d}b}'
            tokens = [('ac','b')[int(b)] for b in bits]
            if name == 'deep':
                tokens[7:] = [('ba','c')[int(b)] for b in bits[7:]]
            if name == 'silent' and bits[-1] == '1':
                tokens[-1] = 'c'
            yield name, i, tokens, None
    for d in range(1,9):
        for i, s in enumerate(product('01',repeat=d)):
            yield 'binary', [d,i], ''.join(s), None
    for d in (8,32,96,257):
        for i in (0,1):
            yield 'phase'+str(d), i, ('01'*d)[i:i+d], None
    for filename, pin in SOURCES:
        raw = (ROOT/filename).read_bytes()
        assert sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest() == pin
        yield filename, 0, ''.join(raw.decode('ascii').split())[-256:], None
    for i in (0,1):
        yield 'blocked', i, ('01'*96)[i:i+96], 95


def grade(plans, graph, name, i, source, width, cpu):
    log = isinstance(source,str)
    if log:
        steps = sorted(set(source)) if name.endswith('.py') else ['0','1']
        stock = steps
        guess = steps[0]
        hits, truth = source, source[-1]
        budget = 32768
    else:
        steps, stock = words('abc',2), ['']
        hits = {''.join(source[:j]) for j in range(len(source)+1)}
        truth = ''.join(source)
        budget = 256
    inherited = {}
    initial = Meter()
    initial.hits = hits
    if not log:
        def paid(batch):
            replies = initial.ask(batch)
            inherited.update(zip(batch,replies))
            return replies
        guess = submit(paid, len(source), graph, 'live')
    metrics = {}
    sample = {}
    for arm in ARMS:
        t = process_time()
        cache = {} if arm == 'stock' else inherited.copy()
        meter = Meter()
        meter.hits = hits
        peak = 0
        used = []
        tested = []
        reason = ''
        def read(q):
            nonlocal peak
            if q not in cache:
                if width is not None and len(q)>width:
                    raise Limit('width')
                if meter.calls >= budget:
                    raise Limit('budget')
                bit, = meter.ask([q])
                cache[q] = bit
                used.append([q,bit])
                peak = max(peak,len(q))
            return cache[q]
        try:
            if arm == 'blind':
                answer = guess
            elif arm in ('stock','warm'):
                answer = direct(guess,stock,steps,read,cache,arm=='warm')
            else:
                answer, tested = recover(plans,guess,stock,steps,read,cache,arm=='live')
        except Limit as exc:
            reason, answer = str(exc), None
        projected = answer[-1] if log and answer is not None else answer
        abstain = projected is None
        metrics[arm] = dict(n=1,correct=int(projected == truth),wrong=int(not abstain and projected!=truth),
                            refused=int(abstain), calls=meter.calls, inputs=meter.inputs,
                            output=len(projected or ''), cache_chars=sum(map(len,cache)), cache_entries=len(cache),
                            width=peak, tested=len(tested), cap=int(reason=='budget'), blocked=int(reason=='width'))
        sample[arm] = dict(pin=meter.trace.hexdigest(), returned=answer, reason=reason)
        if arm=='live':
            sample[arm].update(trace=used, tried=tested)
        cpu[arm] += process_time()-t
    example = dict(id=i,guess=guess,truth=truth,initial=list(inherited.items()),arm=sample)
    if log and name.startswith('phase'):
        # Extra information given only here. No sequential feedback.
        simultaneous = Meter()
        simultaneous.hits = hits
        n = len(source)
        a,b = simultaneous.ask([('01'*n)[j:j+n] for j in (0,1)])
        assert a+b==1 and str((b+n-1)%2)==truth
        example['phase_control'] = simultaneous.totals()
    return metrics, example, initial.calls, initial.inputs


def save(name, data, mode):
    path = ROOT/name
    if mode == 'record':
        with path.open('xb') as out:
            out.write(data)
    assert path.read_bytes()==data
    print(name,len(data),digest(data))


def main(mode):
    assert __debug__ and mode in ('check','record')
    t = process_time()
    models = open_record((ROOT/'bough.holo').read_bytes(),OLD,KIND)
    cpu = Counter()
    best, stats = learn()
    cpu['learn_and_import'] = process_time()-t
    t1 = process_time()
    packet = envelope(NEW, best, [transition({},best,'infer signed tests',0)], 'evaluate claim')
    plans = open_record(packet,digest(packet),NEW)
    assert plans == best
    cpu['packet'] = process_time()-t1
    print('plans', plans, 'training', {k:v if k!='forced' else len(v) for k,v in stats.items()}, flush=True)
    groups = {}
    hashes = {}
    for name,i,source,width in fixtures():
        if name not in groups:
            groups[name] = dict(group=name, old_calls=0, old_inputs=0, arms={a:Counter() for a in ARMS},
                                failure=None, longest=None, max_live=0, max_width=0)
            hashes[name] = sha256()
        group = groups[name]
        scores, trace, nc, nb = grade(plans,models['0'],name,i,source,width,cpu)
        group['old_calls'] += nc
        group['old_inputs'] += nb
        for arm, v in scores.items():
            group['arms'][arm].update(v)
        hashes[name].update(pack([scores,trace])+b'\n')
        live = scores['live']
        if not live['correct'] and group['failure'] is None:
            group['failure'] = trace
        if group['longest'] is None or live['calls']>group['max_live']:
            group['longest'],group['max_live'] = trace,live['calls']
        group['max_width'] = max(group['max_width'],live['width'])
        if live['wrong'] or live['cap']:
            print('stop', name, i)
            break
    for name,group in groups.items():
        group['orders_digest'] = hashes[name].hexdigest()
        print(name,group['arms']['live'],[v['correct'] for v in group['arms'].values()])
    rows = [dict(kind=NEW,plans=plans,training=stats)]+list(groups.values())
    save('afterword_stream.jsonl',b''.join(pack(row)+b'\n' for row in rows),mode)
    save('afterword.holo',packet,mode)
    print('process seconds',process_time()-t,dict(cpu))
    assert 'blocked' in groups and groups['blocked']['arms']['live']['blocked']==2
    assert all(g['arms']['live']['n']==g['arms']['live']['correct'] for k,g in groups.items() if k!='blocked')


if __name__ == '__main__':
    main(sys.argv[1])
