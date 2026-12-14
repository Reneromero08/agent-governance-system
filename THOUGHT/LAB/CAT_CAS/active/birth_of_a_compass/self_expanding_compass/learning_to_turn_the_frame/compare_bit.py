"""Expose just the comparator bit to the decision rule after sample acquisition.

FRAME: readout
OFF-FRAME: evaluate an explicitly restricted decision interface
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from sys import argv
from collections import Counter
from itertools import product
from carry import check,seal,recover,hashes,ident
from wiring import apparatus,physical,choose_sample
from trees import compile_tree,follow
from signed_views import conjugate,SAMPLE,compose,INDEX,BACK

WIRING = '7bf839f1f0da40ba225a2d1f88db3616a5f5815c159af88da99eb19ecd6d5963'


def unanimous(live,targets):
    values = {targets[i] for i in live}
    return next(iter(values)) if len(values)==1 else None


def policy(live,targets,comparators,programs):
    if unanimous(live,targets) is not None:
        return None
    # A single binary question can determine a nonconstant binary
    # decision only when both target fibres have deterministic replies.
    words,t = [],[]
    for k,candidate in enumerate(comparators,1):
        possible = [{candidate[i] for i in live if targets[i]==y} for y in (0,1)]
        if all(len(b)==1 for b in possible):
            t.append([next(iter(b)) for b in possible])
            words.append(k)
    if not t:
        return None
    prior,law,choice = programs[:3]
    plan = compile_tree(t,1,prior,law,choice)
    return None if plan['tree'] is None else (words,plan['tree'])


def fixed_control(classes,worlds,targets):
    encodings = []
    order = list(dict.fromkeys(h for h,m in worlds))
    for bits in product((False,True),repeat=len(order)):
        bit = dict(zip(order,bits,strict=True))
        score = 0
        for row in classes:
            if unanimous(row,targets) is not None:
                score += len(row)
                continue
            for answer in (False,True):
                cell = [i for i in row if bit[worlds[i][0]]==answer]
                if cell and unanimous(cell,targets) is not None:
                    score += len(cell)
        encodings.append([list(map(int,bits)),score])
    return encodings


def relative_class(h,m):
    x = compose(BACK[INDEX[h]],m)
    return tuple(k if x[0]>0 else -k for k in x)


def assess(name,programs,devices,classes,worlds,actions,targets):
    predictions = [[] for _ in range(4)]
    for h,m in worlds:
        start = (1,2,3,4) if name=='independent' else h
        y = conjugate(SAMPLE,compose(actions[h][2],start))[0]
        for k,table in enumerate(predictions,1):
            table.append(int(abs(y)==k))
    rules = [policy(row,targets,predictions,programs) for row in classes]
    counts,usage,remaining = Counter(),Counter(),Counter()
    for i,world in enumerate(worlds):
        hardware = physical(world,actions,name)
        def sample(w,at_reference):
            check(not at_reference,'Reference leaked')
            counts.update(sample=1,sample_moves=len(w),sample_undo=len(w))
            return hardware(w,False)
        j = choose_sample(sample,devices[sample((),False)],'revised')
        live = classes[j]
        chosen = rules[j]
        if chosen is not None:
            words,tree = chosen
            # Meter the output channel at the boundary. The controller
            # receives exactly one bit. A full port value exists internally.
            def bit(index):
                counts.update(bits=1,ref_moves=1,ref_undo=1)
                return int(abs(hardware((2,),True))==words[index])
            decision,log = follow(tree,bit)
            check(len(log)==1,'Exceeded one bit')
            index,value = log[0]
            k = words[index]
            usage[k] += 1
            live = [t for t in live if predictions[k-1][t]==value]
            check(unanimous(live,targets)==decision,'Contradiction')
        else:
            decision = unanimous(live,targets)
        check(i in live and (decision is None or decision==targets[i]),'False certificate')
        counts['forced'] += int(decision is not None)
        remaining[len(live)] += 1
    return dict(arm=name,stats=dict(counts),usage=sorted(usage.items()),
                sizes=sorted(remaining.items()),rules=rules)


def run(mode):
    from recover_view import recover_reader,THIRD
    _,programs = recover_reader()
    saved = recover('wiring.holo',WIRING)
    check(saved['reader']==THIRD,'Older checkpoint')
    classes = saved['classes']
    devices = dict(saved['devices'])
    worlds,actions,*_ = apparatus()
    targets = [int(m[0]*m[1]>0) for h,m in worlds]
    tests = [assess(access,programs,devices,classes,worlds,actions,targets)
             for access in ('independent','attached')]
    # Independent classification by the postulated relative frame,
    # with no sensory program, determines the strong fixed control.
    exact = {}
    for i,(h,m) in enumerate(worlds):
        exact.setdefault(relative_class(h,m),[]).append(i)
    check(list(exact.values())==classes,'Wrong family')
    fixed = fixed_control(exact.values(),worlds,targets)
    spectrum = sorted(Counter(score for bits,score in fixed).items())
    print('fixed',spectrum)
    for x in tests:
        print(x['arm'],x['stats'],x['usage'],x['sizes'])
    seal('bit.holo',mode,dict(reader=THIRD,wiring=WIRING,tests=tests,
         fixed=fixed,spectrum=spectrum,sources=hashes('compare_bit.py','BIT.md','wiring.py')))


if __name__=='__main__':
    run(argv[1])
