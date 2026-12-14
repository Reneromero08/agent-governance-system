"""Execute derived questions on the named probe. Use all tied frames for verdicts.

FRAME: readout
OFF-FRAME: count classifications after reconstruction of the final observable class
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from collections import Counter
from itertools import combinations,product
from carry import check,seal,hashes,ident
from signed_views import G,SAMPLE,ACTIONS,observed,engine,conjugate,compose
from infer_views import groups,direct,word_for,path,simulate
from trees import compile_tree,follow
from check_costs import validate


def experiment(side,slot,word,bill):
    # Actual moves act on the signed frame. The simulated public lookup
    # tables are never read by the experiment itself.
    initial = G[slot]
    h = ident(initial)
    def apply(m,k):
        a = ACTIONS[k]
        return compose(m,a) if side=='right' else compose(a,m)
    x = initial
    for k in word:
        x = apply(x,k)
    response = conjugate(SAMPLE,x)[:2]
    for k in reversed(word):
        x = apply(x,k)
    check(x==initial and ident(x)==h,'Failed to restore frame')
    bill.update(reads=1,moves=len(word),undo=len(word),restores=1)
    return response


def test(side,programs):
    prior,law,order,code = programs
    moves = engine(side)
    output = observed(SAMPLE)
    layers = direct(code,output,moves)
    small,effort = simulate(output,moves,3)
    for d,truth in enumerate(small):
        z = layers[min(d,len(layers)-1)]
        check(all(bool(truth[i][j])==(z[i]!=z[j]) for i,j in combinations(range(len(G)),2)),
              'Short word mismatch')
    # Generate new questions only from formerly inseparable pairs.
    words = {}
    endpoints = groups(layers[-1])
    proofs = Counter()
    example = None
    for cell in groups(layers[0]):
        for x,y in combinations(cell,2):
            word = word_for(layers,moves,x,y)
            if word is None:
                proofs.update(persistent=1)
                continue
            u,v = [experiment(side,i,word,proofs) for i in (x,y)]
            check(u!=v and output[x]==output[y],'False distinction')
            if example is None or len(word)>len(example['word']):
                example = dict(pair=[x,y],frames=[G[x],G[y]],start=output[x],word=word,replies=[u,v])
            words.setdefault(layers[0][x],set()).add(tuple(word))
            proofs.update(separable=1)
    devices = []
    for key,cell in enumerate(groups(layers[0])):
        columns = sorted(words.get(key,()),key=lambda w:(len(w),w))
        possible = sorted({layers[-1][i] for i in cell})
        t = [[output[path(endpoints[j][0],moves,w)] for j in possible] for w in columns]
        prepared = dict(possible=possible,words=columns,options={})
        if len(possible)>1:
            check(columns,'Empty catalogue')
            for method,cost,tactic in [('greedy',None,[0]*4),('plain',law,[0]*4),('revised',law,order)]:
                plan = compile_tree(t,len(columns),prior,cost,tactic,limit=200*len(possible))
                validate(t,len(columns),plan)
                prepared['options'][method] = plan
        devices.append(prepared)
    receipts = {}
    for method in ('blind','greedy','plain','revised'):
        meter = Counter()
        if method!='blind':
            for device in devices:
                if device['options']:
                    plan = device['options'][method]
                    meter.update(work=plan['meter']['work'],exhausted=int(plan['status']=='exhausted'))
        for x in range(len(G)):
            root = experiment(side,x,(),meter)
            live = [i for i,u in enumerate(output) if u==root]
            # The controller knows only the initial reply and its posterior.
            device = devices[layers[0][live[0]]]
            def question(word):
                y = experiment(side,x,word,meter)
                live[:] = [i for i in live if output[path(i,moves,word)]==y]
                return y
            if method=='blind':
                for d in range(1,len(layers)):
                    for w in product(range(len(moves)),repeat=d):
                        if len({layers[-1][i] for i in live})==1:
                            break
                        question(w)
            elif device['options']:
                tree = device['options'][method]['tree']
                if tree is not None:
                    leaf,_ = follow(tree,lambda j:question(device['words'][j]))
                    check(live==endpoints[device['possible'][leaf]],'Mismatched terminal')
            check(x in live,'Lost true hypothesis')
            meter.update(completed=int(live==endpoints[layers[-1][x]]),
                         decided=int(len({G[i][0]*G[i][1]>0 for i in live})==1))
        receipts[method] = dict(meter)
    print(side,dict(proofs),example,receipts,flush=True)
    return dict(side=side,proofs=dict(proofs),example=example,plans=devices,
                receipts=receipts,short_control=effort)


def main(mode):
    from recover_view import THIRD,recover_reader
    _,programs = recover_reader()
    rows = [test(side,programs) for side in ('right','left')]
    seal('execution.holo',mode,dict(reader=THIRD,rows=rows,
                                  sources=hashes('use_words.py','infer_views.py','signed_views.py')))


if __name__=='__main__':
    main(argv[1])
