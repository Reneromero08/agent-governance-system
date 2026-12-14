"""A truth-table recurrence fit on counterfactual short experiments.

FRAME: bridge
CONSTRUCTION INPUTS: public moves, anonymous passive readings, fitted instructions and inferences on equivalence classes
VERIFICATION INPUTS: sign questions, full replies and exhaustive word comparisons excluded from training
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which observation failures can be repaired by reversible changes of view
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public permutation actions and noiseless observations
"""
from itertools import product,combinations
from random import Random

from carry import check,ident


def inverse(p):
    check(sorted(p)==list(range(len(p))),'Irreversible')
    q = [0]*len(p)
    for x,y in enumerate(p):
        q[y] = x
    return q


def path(start,moves,word):
    for i in word:
        start = moves[i][start]
    return start


def table(seed):
    rng = Random(seed)
    n = rng.randrange(5,10)
    output = [rng.randrange(2) for _ in range(n)]
    return output,[rng.sample(range(n),n) for _ in range(rng.choice((2,3)))]


def simulate(output,moves,horizon):
    # Generate labels from observations, without recursion on pairs.
    transcripts = [[] for _ in output]
    records = []
    trials = 0
    for d in range(horizon+1):
        for word in product(range(len(moves)),repeat=d):
            for x,trace in enumerate(transcripts):
                trace.append(output[path(x,moves,word)])
                trials += 1
        records.append([[int(x!=y) for y in transcripts] for x in transcripts])
    return records,trials


def advance(code,diff,forward,reverse):
    seed,op,direction = code
    bit = (0,1,1-diff,diff)[seed]
    for value in (forward,reverse)[direction]:
        bit = op>>(2*bit+value)&1
    return bit


def learn():
    live = list(product(range(4),range(16),range(2)))
    history,examples,obstacle = [],[],None
    count = tests = 0
    for seed in range(709001,709033):
        output,moves = table(seed)
        experiments,paid = simulate(output,moves,3)
        count += paid
        backs = list(map(inverse,moves))
        for i,j in combinations(range(len(output)),2):
            for d,obs in enumerate(experiments):
                prev = experiments[d-1] if d else None
                def shifted(words):
                    return [prev[p[i]][p[j]] for p in words] if d else []
                row = [experiments[0][i][j],shifted(moves),shifted(backs)]
                target = obs[i][j]
                if obstacle is None and d==3 and target and not prev[i][j]:
                    obstacle = dict(seed=seed,pair=[i,j],output=output,moves=moves)
                tests += len(live)
                rest = [p for p in live if advance(p,*row)==target]
                if len(rest)!=len(live):
                    history.append([seed,i,j,d,row,target,len(live),len(rest)])
                live = rest
                examples.append([seed,i,j,d,row,target])
    check(len(live)==1 and obstacle,'Need a unique recurrence and obstruction')
    return dict(program=list(live[0]),history=history,exposures=count,checks=tests,
                cases=len(examples),digest=ident(examples),obstacle=obstacle)


def verify_implementation(code):
    # Permit the tuple optimization only when its inequality operation
    # implements the fitted transition exactly, including the empty tuple.
    check(all(advance(code,i,[],[])==i for i in (0,1)),'Wrong passive test')
    for i,j,k in product(range(2),repeat=3):
        check(advance(code,i,[j],[k])==int((0,0)!=(i,j)),'Unsafe tuple compiler')


def partition(labels):
    classes = {}
    return [classes.setdefault(y,len(classes)) for y in labels]


def groups(row):
    out = {}
    for i,z in enumerate(row):
        out.setdefault(z,[]).append(i)
    return list(out.values())


def refine(code,output,moves):
    verify_implementation(code)
    layers = [partition(output)]
    for p in moves:
        inverse(p)
        check(len(p)==len(output),'Width')
    while True:
        last = layers[-1]
        new = partition((x,*(last[p[i]] for p in moves)) for i,x in enumerate(output))
        if new==last:
            return layers
        check(max(new)>max(last),'Nonmonotone')
        layers.append(new)


def word_for(layers,moves,x,y):
    if layers[-1][x]==layers[-1][y]:
        return None
    d = next(i for i,u in enumerate(layers) if u[x]!=u[y])
    plan = []
    while d:
        for k,p in enumerate(moves):
            if layers[d-1][p[x]]!=layers[d-1][p[y]]:
                plan.append(k)
                x,y = p[x],p[y]
                break
        else:
            raise ValueError('Broken backward link')
        d -= 1
    return plan


if __name__=='__main__':
    a = learn()
    print(a)
    verify_implementation(a['program'])

def direct(code,output,moves):
    # No optimized tuple compiler here. Evaluate the actual binary
    # instruction on every state pair, including inverse-action rivals.
    import numpy as np
    initial,op,direction = code
    lut = np.array([(op>>k)&1 for k in range(4)],dtype=np.uint8)
    rows = np.array(partition(output))
    same = rows[:,None]==rows[None,:]
    seed = (np.zeros_like(same),np.ones_like(same),same,~same)[initial].astype(np.uint8)
    actions = [np.asarray(inverse(p) if direction else p) for p in moves]
    matrix = seed
    layers = []
    for _ in range(len(output)+1):
        # A pair is inseparable when its relation bit is zero.
        reps = (matrix==0).argmax(axis=1)
        check(np.array_equal(matrix,reps[:,None]!=reps[None,:]),'No equivalence relation')
        layers.append(partition(reps.tolist()))
        new = seed
        for p in actions:
            shifted = matrix[p,:][:,p]
            new = lut[(new<<1)|shifted]
        if np.array_equal(matrix,new):
            return layers
        check(not np.any(matrix>new),'Distinctions lost')
        matrix = new
    raise ValueError('No closure')
