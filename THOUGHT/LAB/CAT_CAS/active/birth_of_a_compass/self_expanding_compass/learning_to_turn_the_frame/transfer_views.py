"""Separate endpoints are scored after the fitted partition has been constructed.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from collections import Counter
from itertools import combinations
from carry import seal,check,hashes,ident
from infer_views import groups,direct,refine,path,word_for,inverse
from signed_views import G,SAMPLE,observed,engine,score,exhaustive,all_moves_verified


def census(code):
    all_moves_verified()
    book = []
    for side in ('right','left'):
        moves = engine(side)
        count = Counter()
        rounds = Counter()
        trials = []
        for a in G:
            response = observed(a)
            layers = direct(code,response,moves)
            check(layers==refine(code,response,moves),'Compiled and direct updates disagree')
            final = groups(layers[-1])
            check(final==exhaustive(a,side),'All-group discrepancy')
            # No sign labels are supplied to either classifier.
            start,end = score(groups(layers[0])),score(final)
            cut = score(groups(layers[min(3,len(layers)-1)]))
            check(set(start['support'])<={'1/2','2/3','3/4','1'},'Outside passive support')
            count.update(cases=1,before=start['forced'],after=end['forced'],three=cut['forced'],
                         former_pairs=start['mixed_pairs'],surviving_pairs=end['mixed_pairs'],
                         violations=int(start['gap']>0),final_violations=int(end['gap']>0),
                         always=int(end['forced']==384),lost=int(end['forced']==0),
                         improved=int(start['forced']<end['forced']))
            rounds[len(layers)-1] += 1
            trials.append(dict(probe=a,start=start,finish=end,partition=layers[-1],
                               blocks=[max(q)+1 for q in layers],three=cut['forced']))
            if a==SAMPLE:
                print(side,'example',start,end,trials[-1]['blocks'],flush=True)
        check(count['violations']==64,'Did not reproduce passive result')
        book.append(dict(access=side,rounds=sorted(rounds.items()),totals=dict(count),probes=trials))
        print(side,dict(count),sorted(rounds.items()),flush=True)
    return book


def rings(code):
    # Two copies of a ring. A single beacon per copy, same position.
    # Matched positions across copies can never be told apart.
    receipts = []
    for size in (16,32,64,128):
        output = [int(x%size==0) for x in range(2*size)]
        moves = [[(x//size)*size+(x+step)%size for x in range(len(output))] for step in (1,-1)]
        layers = direct(code,output,moves)
        check(layers==refine(code,output,moves),'Wrong ring transform')
        check(groups(layers[-1])==[[j,j+size] for j in range(size)],'Ring aliases')
        lengths = Counter()
        undo = list(map(inverse,moves))
        for i,j in combinations(range(len(output)),2):
            w = word_for(layers,moves,i,j)
            if w is None:
                check(i%size==j%size,'False impossibility')
                continue
            expected = min(i%size,j%size,(-i)%size,(-j)%size)
            check(len(w)==expected,'Wrong shortest word')
            a,b = (path(x,moves,w) for x in (i,j))
            check(output[a]!=output[b],'Word failed')
            check((path(a,undo,w[::-1]),path(b,undo,w[::-1]))==(i,j),'No restoration')
            lengths[len(w)] += 1
        receipts.append(dict(n=2*size,depth=len(layers)-1,lengths=sorted(lengths.items()),
                             aliases=groups(layers[-1]),layers=ident(layers)))
        print('ring',size*2,len(layers)-1,sum(lengths.values()),size)
    return receipts


def retrospective(programs):
    from journal import load
    from trees import compile_tree
    from check_costs import validate
    prior,law,control,code = programs
    pin = '69739030bd37ae8de6e11a8820f001d2223b91dc39471ee309f386341b4b0c01'
    records = load('scale.holo',pin)['records']
    out = []
    for item in records:
        if item['scores']['revised']['primary']!='exhausted':
            continue
        t,d = item['t'],item['d']
        row = direct(code,list(zip(*t)),[])[0]
        aliases = [g for g in groups(row) if len(g)>1]
        answer = None if aliases else compile_tree(t,d,prior)
        if answer is not None:
            validate(t,d,answer)
        check(not aliases or item['optimal'] is None,'False alias')
        out.append(dict(seed=item['seed'],aliases=aliases,bill=answer['bill'] if answer else None,
                        achieved=answer is not None and answer['bill'] is not None,
                        matched=answer is not None and answer['bill']==item['optimal']))
    check(len(out)==42,'Other population')
    print('retrospective',sum(bool(z['aliases']) for z in out),sum(z['achieved'] for z in out),
          sum(z['matched'] for z in out))
    return dict(pin=pin,results=out)


def main(mode):
    from recover_view import recover_reader,THIRD
    _,programs = recover_reader()
    code = programs[-1]
    record = dict(reader=THIRD,sources=hashes('carry.py','infer_views.py','transfer_views.py',
                                              'signed_views.py','recover_view.py'),
                  rings=rings(code),earlier=retrospective(programs),frames=census(code))
    seal('transfer.holo',mode,record)


if __name__=='__main__':
    main(argv[1])
