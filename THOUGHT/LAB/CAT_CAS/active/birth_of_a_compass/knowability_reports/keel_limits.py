"""Post-run analysis of sealed observations. No calls to the learner or device.

FRAME: readout
OFF-FRAME: choosing which remembered experimental permissions to challenge
CARRIER: catalytic_tape
REPRO: python3 -B audit_keel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring knowledge across silent changes of frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software instrument, no hardware claim
"""
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import process_time
from quay_check import lines,unit,apply,dot
from keel_check import inverse,rank,dominance,panel,plus,Q


def panel_row(d):
    j,c = d['line'],d['case']
    if j==12:
        eye = unit(8)
        g = [[64*x for x in v] for v in eye]
        assert c<7
        return g,plus(g,eye[c+1],eye[c]),eye
    _,g,_ = list(lines())[j]
    _,_,h,m,_ = list(panel(j,g))[c]
    return g,h,m


def inspect(d):
    g,h,m = panel_row(d)
    n = len(g)
    u,y,paid = [],[],[]
    for op,v,z in d['live']['log']:
        if op=='launch':
            u.append(v)
            y.append(z)
            paid.append([])
        else:
            assert op=='read'
            paid[-1].append((v,z))
    # W_i consists of the observed arguments and commands known to
    # survive. Its basis is the suffix u[i:] or u[i+1:].
    view = []
    sums = []
    lower = 0
    cuts = 0
    dual = inverse(y)
    for i,q in enumerate(paid[:-1]):
        z = [sum(col) for col in zip(*y[:i+1])]
        sums.append(z)
        nominal = apply(g,z)
        span = [v for v,_ in q]
        later = u[i+1:]
        w = span+later
        assert rank(w) in (len(later),len(later)+1)
        # Previous columns on W_i can be read from their guaranteed zeros.
        older = [[-dot(v,apply(g,p)) for v in w] for p in sums[:-1]]
        residual = [a-dot(v,nominal) for v,a in q]+[-dot(v,nominal) for v in later]
        assert residual==[dot(v,apply(h,z))-dot(v,nominal) for v in w]
        lower += rank(older+[residual])-rank(older)
        view.append(lower)
        if rank(span+[later[0]])==rank(span):
            continue
        # A single extra direction can change the safety of the very next
        # command. Construct it without altering any paid prefix reply.
        rows = span+[later[0]]
        for e in unit(n):
            if rank(rows+[e])>len(rows):
                rows.append(e)
        a = inverse(rows)[len(span)]
        b = dual[i]
        assert apply(span,a)==[0]*len(span) and dot(later[0],a)==1
        assert apply(y,b)==unit(n)[i]
        bound = 2*n*max(map(abs,a))*max(map(abs,apply(list(zip(*m)),b)))
        eps = Q(dominance(h,m),2)/(1+bound)
        alt = plus(h,[eps*x for x in a],b)
        assert dominance(alt,m)>0 and dot(later[0],apply(alt,y[i]))==eps>0
        assert all(apply(alt,t)==apply(h,t) for t in y[:i])
        assert all(dot(v,apply(alt,z))==t for v,t in q)
        assert d['live']['steps'][i]['route']=='span'
        cuts += 1
    return view,cuts


if __name__=='__main__':
    assert __debug__
    t = process_time()
    raw = Path(__file__).with_name('keel_stream.jsonl').read_bytes()
    assert sha256(raw).hexdigest()=='38d87a24c6ebfcfc96814871a75691273255d7242a8cfabc408ea53684154c42'
    stats = Counter()
    for d in map(json.loads,raw.splitlines()):
        if not d['live']['promised']:
            continue
        view,cuts = inspect(d)
        learned = [s['rank'] for s in d['live']['steps']]
        stats.update(cases=1,decisions=len(view),agree=sum(
            x==z for x,z in zip(view,learned,strict=True)),cuts=cuts,
            affected=int(cuts>0),below_actual=int(view[-1]<d['actual']),
            both_miss=int(not d['erase']['within'] and not d['calibrate']['within']))
        stats['peak'] = max(stats['peak'],cuts)
    print(stats,process_time()-t)
