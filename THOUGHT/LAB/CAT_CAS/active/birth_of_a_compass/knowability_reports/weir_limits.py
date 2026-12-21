"""Independent checks of the route language, action cuts and feedback lower bound.

FRAME: readout
OFF-FRAME: inferring a reachable interference space and constructing a complete correction
CARRIER: catalytic_tape
REPRO: python3 -B audit_weir.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating measurements from the geometry of failed controls
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact linear software bench, no hardware claim
"""
from fractions import Fraction as Q
from hashlib import sha256
from itertools import product
from pathlib import Path
from time import process_time
import json
from weir_check import colors,stream,apply,Proof


def required(word):
    # A walk from the root which returns to it has a single deepest
    # compatible prefix. Conflicting requirements give the zero test.
    prefix = ''
    position = 0
    for c in word:
        if position and c==prefix[position-1]:
            position -= 1
        else:
            if position==len(prefix):
                prefix += c
            elif prefix[position]!=c:
                return None
            position += 1
    return None if position else prefix


def echo(w,route):
    i = 0
    for c in w:
        if i<len(route) and route[i]==c:
            i += 1
        elif i and route[i-1]==c:
            i -= 1
        else:
            return 0
    return int(i==0)


def small():
    routes = sorted({w[:i] for w in colors(3) for i in range(4)})
    assert len(routes)==53
    count = 0
    for n in range(7):
        for seq in product('0123',repeat=n):
            word = ''.join(seq)
            p = required(word)
            for w in routes:
                assert echo(word,w)==int(p is not None and w.startswith(p))
                count += 1
    return count


def extend(prefix,k):
    if not k:
        yield prefix
    else:
        for c in '0123':
            if c!=prefix[-1:]:
                yield from extend(prefix+c,k-1)


def specialist(route,chunk):
    # chunk 1 needs no length promise. Chunk 6 is only for 47 vs 48.
    prefix = ''
    reads = pulses = rounds = 0
    while True:
        rounds += 1
        matches = []
        for w in extend(prefix,chunk):
            reads += 1
            pulses += 2*len(w)
            if echo(w+w[::-1],route):
                matches.append(w)
        if not matches or (chunk==6 and rounds==8):
            if chunk==1:
                assert prefix==route
            else:
                assert (len(route)==48)==bool(matches)
            return reads,pulses,rounds
        assert len(matches)==1
        prefix = matches[0]


def transcript_cap(rounds,cap=10000):
    # At most q+1 transcripts in a batch of q prefix tests.
    a,b = divmod(cap,rounds)
    return (a+1)**(rounds-b)*(a+2)**b


def recover_route(route):
    # Full control also requires knowing the short final prefix.
    # Ask both lengths in the SAME last batch, with no intermediate reply.
    prefix = ''
    reads = pulses = 0
    for i in range(8):
        batch = [w for k in ((5,6) if i==7 else (6,)) for w in extend(prefix,k)]
        hits = [w for w in batch if echo(w+w[::-1],route)]
        reads += len(batch)
        pulses += 2*sum(map(len,batch))
        prefix = max(hits,key=len)
    assert prefix==route
    return reads,pulses


def raw_cuts(m,words,kind):
    if kind in ('small','line','truncated','unit'):
        # All raw words give either a single axis or zero.
        return len(words),0
    # Look for substitutes among the original basis and all their
    # single-letter extensions. A failure here would be inconclusive.
    n = len(m[0])
    cache = {'':[1]+[0]*(n-1)}
    def vec(w):
        if w not in cache:
            cache[w] = apply(m[int(w[-1])],vec(w[:-1]))
        return cache[w]
    candidates = [vec(w+c) for w in words for c in ('','0','1','2','3')]
    replaced = 0
    for word in words:
        banned = vec(word)
        j = next(i for i,x in enumerate(banned) if x)
        p = Proof()
        for v in candidates:
            if any(a*banned[j]!=b*v[j] for a,b in zip(v,banned)):
                p.add(list(v)+[0])
        replaced += len(p.pivots)==len(words)
    return 0,replaced


def check():
    t = process_time()
    raw = Path(__file__).with_name('weir_stream.jsonl').read_bytes()
    assert sha256(raw).hexdigest()=='d5ccb7ffea7eaaa87968b6a0f435148b1520214dfd7f6e3847eecb8b44d122ad'
    data = list(map(json.loads,raw.splitlines()))
    print('small walks',small())
    cuts = [0,0]
    same = changed = path_reads = path_pulses = 0
    reordered = []
    for job,(kind,w,m) in zip(data,stream(),strict=True):
        assert (job['kind'],job['route'])==(kind,w)
        s = job['live']
        if kind=='leak':
            assert not s['passed'] and data[-2]['live']['log']==s['log']
            continue
        assert s['passed'] and s['words']==job['direct']['words']
        same += s['reads']==job['cold']['reads']
        changed += s['log']!=job['cold']['log']
        cert = raw_cuts(m,s['words'],kind)
        cuts = [a+b for a,b in zip(cuts,cert)]
        if w:
            assert s['words']==[w[:i] for i in range(len(w)+1)]
            assert s['depths']==list(range(len(w)+1))
            for v,z in s['log']:
                p = required(v)
                assert z==int(p is not None and w.startswith(p))
            calls,pulses,batches = specialist(w,1)
            path_reads += calls
            path_pulses += pulses
            if len(w)>=47:
                print('path',len(w),calls,pulses,batches,specialist(w,6))
                print('full identification',recover_route(w))
        if kind=='padded':
            # A warm traversal can change even when the true function is
            # identical. Hold the starting bank fixed for the identity test.
            twin = data[job['index']-1]
            assert job['cold']['log']==twin['cold']['log']
            if s['log']!=twin['live']['log']:
                reordered.append(job['index'])
    print('padded live trace differences',reordered)
    print('raw essential / replaced',cuts,'warm ties / changed logs',same,changed)
    print('all paths specialist',path_reads,path_pulses)
    leaves = 4*3**47
    print('leaves',leaves,'seven round cap',transcript_cap(7))
    assert transcript_cap(7)<leaves<=transcript_cap(8)
    print('accuracy bound',float(Q(leaves+transcript_cap(7),2*leaves)))
    print('seconds',process_time()-t)


if __name__=='__main__':
    assert __debug__
    check()
