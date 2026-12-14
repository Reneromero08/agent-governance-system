"""Read only a sealed run, reconstruct the possible interventions and audit each trace.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_bundles.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use an old replacement rule to construct a higher-order sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibrated switch banks and anonymous functional relations
"""
from hashlib import sha256
from collections import Counter,defaultdict
from itertools import combinations
from sys import argv
from evidence import check,source,seal,ident,take
from bundle_rig import prior_book
from bundle_cases import construct,limit,schedules

MODEL = '6e63c1c15535b41b8df5b1d7546e8b6172cea5011ec403742446d1cd07187f4e'


def full_book(rig):
    # Isolated changes alone witness every missing singleton comparison.
    # First find them without using the response or the wiring label.
    n = rig.n
    m = len(rig.columns)
    keys = [r[:-2]+(r[-1],) for r in rig.rows]
    empty = (0,)*(m-1)
    index = {row:i for i,row in enumerate(keys)}
    rows = [rig.rows[index[empty]]]
    for j in range(m-1):
        tied = set(rig.couple) if j in rig.couple else {j}
        row = tuple(int(i in tied) for i in range(m-1))
        rows.append(rig.rows[index[row]])
    # Over this small subset a value determines another precisely when
    # projecting to both does not increase the number of distinct tuples.
    # Only the output has a non-isolated support among these rows.
    supports = [frozenset(i for i,r in enumerate(rows) if r[j]) for j in range(m)]
    check(all(all(x in (0,1) for x in row) for row in rows) and
          all(supports) and len(supports[-2])>=2,'Missing contrast')
    projected = [int(x==y) for x in supports for y in supports]
    task = [int(i==m-1 or j==m-1) for i in range(m) for j in range(m)]
    exact = prior_book(rig)
    check(exact==dict(task=ident(task),comparison=ident(projected),questions=5*m*m),
          'Old interface leaked a distinction')
    return exact


def candidates(rig):
    # For each possible switch compare *all* passive values, then check
    # that a separate intervention would actually distinguish the members.
    n = rig.n
    live, = rig.intervene()
    family = [j for j in range(n) if all(r[j]==r[live] for r in rig.rows)]
    check(all(r[-2]==rig.read(r[:n],r[n:-2]) for r in rig.rows),'Source mismatch')
    return family,live


def grade(rig,run,arm,family):
    p = run['plan']
    n = rig.n
    queries = p['trace']
    account = run['bill']
    tape = account['tape']
    check(tape['pre']==tape['post'] and tape['issued']==tape['disturbed']==len(queries)
          <=limit(n),'Failed loan')
    fields = [] if arm=='no_context' else list(range(n,n+rig.depth))
    line = sha256()
    work = 0
    specs = []
    possible = [(i,) for i in range(n)]+list(combinations(range(n),2))
    matched = True
    for t,(subset,z,*steps) in enumerate(queries):
        check(sorted(set(subset))==subset and subset and 0<=subset[0] and subset[-1]<n,
              'Illegal address')
        cols = subset+fields
        # A different implementation with the unpermuted symbols.
        src = {tuple(row[j] for j in cols) for row in rig.rows}
        joint = {tuple(row[j] for j in cols+[-2]) for row in rig.rows}
        check(z==int(len(src)==len(joint)),'Unsupported sensor reading')
        if arm!='no_context':
            check(z==int(bool(set(subset).intersection(family))),'Broken response model')
        line.update(f'{t},0,{z}|'.encode('ascii'))
        work += (1+len(cols))*len(rig.rows)
        specs.append(([7,8],(cols,[n+rig.depth])))
        if steps:
            before = len(possible)
            selected = set(subset)
            possible = [group for group in possible if bool(selected.intersection(group))==z]
            if not possible:
                matched = False
            check(steps==[before,len(possible)],'Elimination trace mismatch')
    check(tape['log']==line.hexdigest() and work==account['cells'] and
          ident(specs)==account['channel'],'Unaccounted cost')
    if arm in ('learned','no_context') and matched:
        check([list(x) for x in possible]==p['remaining'] and
              p['choices']==sorted(set().union(*possible)),'Abandoned alternatives')
    exact = p['choices']==family
    unsafe = bool(set(family)-set(p['choices'])) and not p['fault']
    return dict(worlds=1,exact=int(exact),unsafe=int(unsafe),paid=len(queries),cells=work,
                single=int(len(p['choices'])==1),fault=int(p['fault']),size=len(p['choices']))


def main(mode,pin):
    record = take('bundle_choices.holo',pin)
    check(record['model']==MODEL and record['source']==source(*record['source']),'Wrong reader')
    totals = defaultdict(Counter)
    results = []
    for task,row in zip(schedules(),record['log'],strict=True):
        rig = construct(task)
        n,style,seed,k,*_ = task
        check(row['task']==list(task) and row['stamp']==rig.stamp,'Different case')
        family,live = candidates(rig)
        check(len(family)==k and live in family,'Mislabeled')
        old = full_book(rig)
        other = next(i for i in range(n) if i not in family)
        counter = construct(task,other)
        check(counter.intervene()==[other] and old==full_book(counter) and
              counter.stamp!=rig.stamp,'Recoverable at baseline')
        for j in family:
            alternate = construct(task,j)
            check(alternate.stamp==rig.stamp and alternate.intervene()==[j],'False ambiguity')
        rows = {name:grade(rig,run,name,family) for name,run in row['runs'].items()}
        check(set(rows)=={'learned','linear','halve','no_context'},'Missing control')
        for group in (('triple',) if k>2 else ('regular','n'+str(n),'k'+str(k),style)):
            for name,score in rows.items():
                totals[group+'_'+name].update(score)
        results.append(dict(task=task,old=old,alternative=counter.stamp,family=family,
                            live=live,scores=rows))
    for key,t in sorted(totals.items()):
        if key.startswith(('regular','triple')) or key.endswith('_learned'):
            print(key,*[t[x] for x in ('worlds','exact','unsafe','paid','cells','single')])
    seal('bundle_result.holo',mode,dict(packet=pin,rows=results,totals=dict(totals),
                                        source=source('bundle_judge.py')))


if __name__=='__main__':
    main(*argv[1:])
