"""Use a common unknown actuator for test and reference observations.

FRAME: readout
OFF-FRAME: the decision tests sign agreement after retaining every compatible world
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
from carry import check,ident,hashes,seal
from infer_views import direct,refine,groups,word_for,path
from signed_views import ACTIONS,G,INDEX,BACK,compose,conjugate,signatures,SAMPLE
from trees import compile_tree,follow
from check_costs import validate,oracle

I = (1,2,3,4)


def apparatus():
    # Ordinal labels for a complete catalogue of public predictions.
    # Select one representative per simultaneous sign reversal.
    hs = [h for h in G if h[0]>0 and compose(SAMPLE,h)==compose(h,SAMPLE)]
    worlds = [(h,m) for h in hs for m in G]
    index = {q:i for i,q in enumerate(worlds)}
    actions = {h:[compose(compose(h,g),BACK[INDEX[h]]) for g in ACTIONS] for h in hs}
    moves = [[index[h,compose(actions[h][j],m)] for h,m in worlds] for j in range(len(ACTIONS))]
    output = [conjugate(SAMPLE,m)[0] for h,m in worlds]
    refs = {name:[index[h,reference(h)] for h,m in worlds]
            for name,reference in [('independent',lambda _:I),('attached',lambda h:h)]}
    return worlds,actions,moves,output,refs


def catalogue(rows,layers,moves,output):
    # Only ask about the initial indices of the object being interrogated.
    words = set()
    for i,j in combinations(rows,2):
        w = word_for(layers,moves,i,j)
        if w is not None:
            check(len(w)<=4,'Required move beyond permitted horizon')
            words.add(tuple(w))
    words = sorted(words,key=lambda w:(len(w),w))
    t = [[output[path(i,moves,w)] for i in rows] for w in words]
    return words,t


def sample_devices(layers,moves,output,policy):
    prior,law,order = policy
    devices = {}
    end = groups(layers[-1])
    for block in groups(layers[0]):
        possibilities = sorted({layers[-1][i] for i in block})
        representatives = [end[q][0] for q in possibilities]
        words,t = catalogue(representatives,layers,moves,output)
        plans = {}
        if len(possibilities)>1:
            check(t,'Sample has no distinguishing questions')
            for label,rule,tactic in [('greedy',None,[0]*4),('revised',law,order)]:
                answer = compile_tree(t,len(words),prior,rule,tactic,limit=200*len(possibilities))
                validate(t,len(words),answer)
                plans[label] = answer
            check(plans['greedy']['tree'] is not None,'No feasible sample policy')
        devices[output[block[0]]] = dict(rows=possibilities,words=words,plans=plans)
    return devices


def calibration(reference,layers,moves,output,policy):
    # Group references on equal future observations before constructing a plan.
    prior,law,order = policy
    rows = list(dict.fromkeys(reference))
    refs = {}
    for i in rows:
        refs.setdefault(layers[-1][i],i)
    representatives = list(refs.values())
    words,t = catalogue(representatives,layers,moves,output)
    plans = {}
    if len(refs)>1:
        check(words,'Missing reference actions')
        d = min(4,len(words))
        price,_ = oracle(t,d)
        for label,rule,tactic in [('greedy',None,[0]*4),('revised',law,order)]:
            plan = compile_tree(t,d,prior,rule,tactic)
            validate(t,d,plan)
            if label=='revised':
                check(price==plan['bill'],'Reference price')
            plans[label] = plan
    return dict(groups=len(refs),words=words,plans=plans)


def physical(world,actions,mode):
    h,m = world
    def ask(word,at_reference):
        start = (I if mode=='independent' else h) if at_reference else m
        x = start
        for k in word:
            x = compose(actions[h][k],x)
        out = conjugate(SAMPLE,x)[0]
        for k in reversed(word):
            x = compose(actions[h][k],x)
        check(ident(x)==ident(start),'Unrestored interrogation')
        return out
    return ask


def choose_sample(ask,device,method):
    if not device['plans']:
        return device['rows'][0]
    plan = device['plans']['revised' if method=='revised' else 'greedy']
    if plan['tree'] is None:
        plan = device['plans']['greedy']
    j,_ = follow(plan['tree'],lambda i:ask(device['words'][i],False))
    return device['rows'][j]


def run_trial(query,method,cap,devices,final,cal,ref,moves,output,labels):
    meter = Counter()
    transcript = []
    def ask(w,reference):
        reply = query(w,reference)
        transcript.append([w,reference,reply])
        meter['reference' if reference else 'sample'] += 1
        meter['moves'] += len(w)
        meter['undo'] += len(w)
        return reply
    device = devices[ask((),False)]
    group = choose_sample(ask,device,method)
    check(meter['sample']<=len(device['words'])+1,'Sample budget')
    remaining = final[group]
    # The sample phase identifies its entire observational class.
    # The calibration phase can stop early on unanimous sign agreement.
    schedule = cal['words']
    tree = None if method=='fixed' or not cal['plans'] else cal['plans'][method]['tree']
    for j in range(cap):
        if len({labels[i] for i in remaining})==1:
            break
        if method=='fixed':
            if j>=len(schedule):
                break
            word = schedule[j]
        elif type(tree) is list:
            word = schedule[tree[0]]
        else:
            break
        answer = ask(word,True)
        remaining = [i for i in remaining if output[path(ref[i],moves,word)]==answer]
        check(remaining,'Impossible reply')
        if method!='fixed':
            tree = dict(tree[1])[answer]
    choices = {labels[i] for i in remaining}
    return (next(iter(choices)) if len(choices)==1 else None),remaining,meter,transcript


def run(mode):
    from recover_view import recover_reader,THIRD
    _,programs = recover_reader()
    worlds,actions,moves,output,refs = apparatus()
    layers = direct(programs[-1],output,moves)
    check(layers==refine(programs[-1],output,moves),'Recurrence disagrees')
    final = groups(layers[-1])
    devices = sample_devices(layers,moves,output,programs[:3])
    cals = {k:calibration(ref,layers,moves,output,programs[:3]) for k,ref in refs.items()}
    print('classes',[max(x)+1 for x in layers],len(worlds),flush=True)
    print('reference',[(k,v['groups'],v['words']) for k,v in cals.items()])
    print('devices',[(k,len(v['rows']),len(v['words']),v['plans']['revised']['status'])
                      for k,v in devices.items()])
    # Independent check of the sample prediction after compiling all plans.
    def relative(h,m):
        x = compose(BACK[INDEX[h]],m)
        return tuple(j if x[0]>0 else -j for j in x)
    check(signatures(relative(h,m) for h,m in worlds)==final,'Different sample partition')
    labels = [m[0]*m[1]>0 for h,m in worlds]
    results = []
    for access,cap in [('attached',4),('independent',0),('independent',1),('independent',4)]:
        for method in ('fixed','greedy','revised'):
            stats = Counter()
            populations = Counter()
            logs = []
            for i,world in enumerate(worlds):
                decision,live,meter,trace = run_trial(physical(world,actions,access),method,cap,
                    devices,final,cals[access],refs[access],moves,output,labels)
                check(i in live and (decision is None or decision==labels[i]),'False certificate')
                check(meter['reference']<=cap and meter['moves']==meter['undo'],'Cost')
                stats.update(meter)
                stats['forced'] += int(decision is not None)
                populations[len(live)] += 1
                logs.append([decision,live,trace])
            print(access,cap,method,dict(stats),flush=True)
            results.append(dict(access=access,budget=cap,method=method,stats=dict(stats),
                                populations=sorted(populations.items()),logs=ident(logs)))
    seal('wiring.holo',mode,dict(reader=THIRD,worlds=len(worlds),classes=final,
         devices=sorted(devices.items()),calibration=cals,results=results,
         sources=hashes('WIRING.md','wiring.py','infer_views.py','signed_views.py')))


if __name__=='__main__':
    run(argv[1])
