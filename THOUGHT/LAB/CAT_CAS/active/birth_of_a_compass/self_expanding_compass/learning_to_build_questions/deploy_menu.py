"""Decide when to spend planning work on alternative observations.

FRAME: bridge
CONSTRUCTION INPUTS: public signal tables, earlier reader instructions and development observations
VERIFICATION INPUTS: hidden sessions and independent solver withheld from learning
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to construct new questions from individual sensor responses
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite synthetic sensor banks with a supplied composition interface
"""
from probe_history import check,ident
from compose_probe import Instrument,planner,bits,run_tree
from random import Random


def trigger(base,edit):
    j,k,cap = edit[4:]
    counts = [m.bit_count() for m,d in base['stuck']]
    features = [int(base['stats']['miss']>0),min(3,len(counts)),
                min(3,max(counts,default=0)),int(base['stats']['cost']>cap)]
    return features,features[j]>=k


def build(columns,digital,d,programs,method):
    # The controller sees no protocol names, addresses or terminal values.
    order = list(range(len(columns)))
    if method=='permuted':
        Random(817432).shuffle(order)
    device = Instrument([columns[i] for i in order],digital)
    check(method in ('primitive','balanced','revised','permuted','literal','always'),'Unknown control')
    parent = programs[:4]
    op = parent[3][1]
    baseline = planner(device,d,parent,[0]*4,op,True)
    features,rebuild = trigger(baseline,programs[4])
    script = programs[4][:4]
    if method=='primitive':
        rebuild = False
    if method=='balanced':
        # Prefix scan in the given order with binary imbalance as its key.
        script = [1,1,0,2]
        rebuild = True
    if method=='literal':
        script = [3,0,2,2]
        rebuild = baseline['stats']['miss']>0
        parent = [[0,1,-1,1],[3,2,3,3],[2,5,1,1],[3,14,0]]
        op = 14
    if method=='always':
        rebuild = True
    deploy = digital and rebuild
    if deploy:
        after = planner(device,d,parent,script,op,True)
    else:
        after = baseline
    # Translate button indices back to physical ordering at the boundary.
    def undo(tree):
        if not isinstance(tree,list):
            return tree
        fields,edges = tree
        return [[order[i] for i in fields],[[y,undo(child)] for y,child in edges]]
    tree = undo(after['tree'])
    return dict(plan=tree,stats=after['stats'],base=baseline['stats'],features=features,expanded=deploy,
                total_work=baseline['stats']['work']+int(deploy)*after['stats']['work'],
                lengths=after['lengths'],unresolved=[list(bits(m)) for m,_ in after['stuck']])


def validate(t,digital,d,plan):
    # The verifier recomputes physical replies for each row by set
    # membership. It never reads the learner's cached outcome masks.
    group = {}
    lengths = []
    for i,row in enumerate(zip(*t)):
        def query(word):
            check(len(word)==len(set(word))>0 and all(0<=j<len(t) for j in word),'Malformed query')
            if digital:
                return int(any(row[j] for j in word))
            check(len(word)==1,'Invalid joint firing')
            return row[word[0]]
        leaf,trace = run_tree(plan['plan'],query)
        check(len(trace)<=d,'Excess depth')
        if leaf is not None:
            check(leaf==i,'Wrong address')
            lengths.append(len(trace))
        else:
            group.setdefault(ident(trace),[]).append(i)
    s = plan['stats']
    check(sorted(group.values())==sorted(plan['unresolved']) and len(lengths)==s['solved'] and
          sum(lengths)==s['cost'] and max(lengths,default=0)==s['worst'],'Incomplete evidence')
    return len(lengths)
