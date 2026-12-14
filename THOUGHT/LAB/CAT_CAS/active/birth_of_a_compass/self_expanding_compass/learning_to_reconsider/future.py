"""Minimum memory for future open-loop decisions on the four-port atlas.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, test which confidence summaries preserve all later observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public B4 replies and fixed probe sequences
"""
from collections import Counter
from itertools import combinations
from sys import argv

from archive import HERE,check,digest,open_record,ident,emit,source
from decision_cold import TENTH,reopen_decision,extract_locked_skeleton,verify_repair_preserves_lock,proof
from acceptance import dictionary
from transfer_banks import signed

DATA = 'b03423d8b5d65f646a264212c24eb5d23a4e3dc56c4b6b03d0e8b0710bcf5634'
LAW = '24eafa3d44466ae74c8386110e3709078a6a2c3848ebd9bdfc4e83381207af88'


def number(keys):
    book = {}
    return tuple(book.setdefault(k,len(book)) for k in keys)


def machine(labels,arrows):
    layers = [number(labels)]
    while True:
        old = layers[-1]
        new = number((old[i],tuple(old[t] for t in row)) for i,row in enumerate(arrows))
        if new==old:
            break
        layers.append(new)
    # For each pair of different final codes recover a word that forces
    # different outputs. Verify directly in the original state machine.
    final = layers[-1]
    reps = [final.index(j) for j in range(max(final)+1)]
    transitions = [tuple(final[t] for t in arrows[i]) for i in reps]
    for s,c in enumerate(final):
        check(labels[s]==labels[reps[c]] and transitions[c]==tuple(final[t] for t in arrows[s]),
              'Unstable quotient')
    examples = []
    for i,j in combinations(reps,2):
        rank = next(k for k,row in enumerate(layers) if row[i]!=row[j])
        a,b,word = i,j,[]
        for k in reversed(range(rank)):
            r = next(x for x,(u,v) in enumerate(zip(arrows[a],arrows[b],strict=True))
                     if layers[k][u]!=layers[k][v])
            word.append(r)
            a,b = arrows[a][r],arrows[b][r]
        check(labels[a]!=labels[b],'Missing separator')
        examples.append((i,j,word))
    return dict(counts=[len(set(level)) for level in layers],code=final,
                bits=(len(reps)-1).bit_length(),pairs=len(examples),witnesses=ident(examples),
                transitions=ident(transitions),labels=ident(labels))


def atlas():
    data = open_record((HERE.parent/'testing_the_second_question/adaptive.holo').read_bytes(),
                       DATA,'compass.adaptive_tetrahedron.v1')
    lib = signed()
    g = lib.group(4)
    inv = [lib.inverse(f) for f in g]
    literal = [number(lib.replies(p,g,inv)) for p in g]
    partitions,profiles = [],[]
    for record in data['closed']:
        masks = [int(c,16) for c in record['cells']]
        check(sum(m.bit_count() for m in masks)==384,'Wrong cell count')
        ids = number(next(k for k,c in enumerate(masks) if c>>i&1) for i in range(384))
        partitions.append(ids)
        profiles.append(tuple(record['profile']))
    index = {p:i for i,p in enumerate(partitions)}
    check(len(index)==len(partitions)==175,'Wrong archive')
    # Use no centralizer or orbit compression. Each arrow is a literal
    # intersection of the two response partitions, including repeats.
    transitions = [[index[number(zip(p,r,strict=True))] for r in literal] for p in partitions]
    first = [index[r] for r in literal]
    hist = Counter(profiles[t] for i in first for t in transitions[i])
    check([[list(k),v] for k,v in sorted(hist.items())]==data['stats']['pairs'],'Pair audit')
    return g,partitions,profiles,transitions,first


def cover(rule,want,p):
    decisions = dictionary(rule,want,[(x,) for x in p])
    yes = Counter(x for x,v in zip(p,want,strict=True) if v)
    totals = Counter(p)
    posterior = tuple((yes[x],totals[x]) for x in p)
    exact = all(a in (0,b) for a,b in posterior)
    check(exact==(decisions is not None),'Wrong sufficiency')
    summary = tuple(sum(d*max(a,b-a)>=n*b for a,b in posterior) for n,d in ((2,3),(3,4),(1,1)))
    return exact,summary,posterior


def bridge(rule):
    g,p,profiles,arrows,first = atlas()
    votes = [f[0]*f[1]>0 for f in g]
    audit = [cover(rule,votes,row) for row in p]
    check(profiles==[x[1] for x in audit],'Wrong confidence')
    yes = [x[0] for x in audit]
    chosen = {}
    for name,labels in [('resolved',yes),('profile',profiles),
                        ('size',[len(set(row)) for row in p]),
                        ('posterior',[tuple((384*a)//b for a,b in x[2]) for x in audit])]:
        chosen[name] = machine(labels,arrows)
        print(name,chosen[name]['counts'],chosen[name]['bits'],flush=True)
    # Seek histories indistinguishable even given current posterior per
    # possible frame, equal block size and number of answers.
    costs,witness = Counter(),None
    for i,j in combinations(sorted(set(first)),2):
        if profiles[i]!=profiles[j]:
            continue
        costs['same_profile'] += 1
        same = audit[i][2]==audit[j][2]
        costs['same_posterior'] += int(same)
        diffs = [k for k,(a,b) in enumerate(zip(arrows[i],arrows[j],strict=True)) if yes[a]!=yes[b]]
        if not diffs:
            continue
        costs['one_step'] += 1
        costs['strong'] += int(same)
        for k in diffs:
            a,b = arrows[i][k],arrows[j][k]
            key = (int(same),abs(profiles[a][2]-profiles[b][2]),len(diffs),-i,-j,-k)
            if witness is None or key>witness[0]:
                witness = key,dict(first=g[first.index(i)],alternative=g[first.index(j)],next=g[k],
                         states=[i,j],after=[a,b],same=same,profile=profiles[i],
                         cells=[len(set(p[t])) for t in (i,j)],next_profiles=[profiles[a],profiles[b]],
                         different=len(diffs))
    check(witness is not None,'No separator')
    print(dict(costs),witness[1],flush=True)
    return dict(costs=dict(costs),example=witness[1],machines=chosen,graph=ident(arrows),
                groups=[(i,profiles[i]) for i in range(175)])


def main(mode):
    _,code = reopen_decision()
    evidence = bridge(code[-1])
    path = HERE/'Futures.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==2 and
          verify_repair_preserves_lock(skeleton,src)[0] and not verify_repair_preserves_lock(
          skeleton,src.replace('code s \u2260 code t','code s = code t'))[0],'Changed implication')
    result = proof(path,['Futures.stable','Futures.separate'])
    check(result['sha256']==LAW and result['status']=='lean_kernel_verified','Proof failed')
    emit('futures.holo',mode,dict(reader=TENTH,archive=DATA,evidence=evidence,lock=lock,proof=result,
                                   source=source('future.py','acceptance.py','transfer_banks.py')))


if __name__=='__main__':
    main(argv[1])
