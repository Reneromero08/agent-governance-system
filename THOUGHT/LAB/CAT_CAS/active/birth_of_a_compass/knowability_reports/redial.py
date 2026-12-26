"""Online synthesis with feedback only from the declared committee.

FRAME: readout
OFF-FRAME: identify the original tape batch within a declared finite model set
CARRIER: catalytic_tape
REPRO: bash redial.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 generate a separating experiment from compatible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer contract, no deployment or general identifiability claim
"""
import numpy as np

METHODS = ('learned','direct','uniform','corners','local','fixed','shuffle','cold')
LIMIT = 524288
ROWS = 64
ROUNDS = 8
AUTHORS = 8


def score(replies,different):
    # replies: question, author, tape coordinate. Compare tuples exactly.
    same = (replies[:,:,None,:]==replies[:,None,:,:]).all(axis=-1)
    conflicts = same & different
    identified = ~conflicts.any(axis=2)
    pairs = (different&~same).sum(axis=(1,2))//2
    return identified,pairs


def execute(code,history):
    op,i,j,k = code
    ix,x = history[i]
    iy,y = history[j]
    if op==0:
        out = x+y
    elif op==1:
        out = x-y
    elif op==2:
        out = 2*x-y
    elif op==3:
        out = np.concatenate((x[:k],y[k:]))
    elif op==4:
        out = x.copy()
        out[abs(k)-1] += np.sign(k)
    elif op==5:
        return iy,x.copy()
    else:
        raise ValueError(op)
    return ix,np.clip(out,-LIMIT,LIMIT)


def order(scores):
    return sorted(range(len(scores)),key=scores.__getitem__,reverse=True)


def synthesize(method,seed,origins,priority,simulate):
    if method not in METHODS or origins.shape[:2]!=(AUTHORS,ROWS):
        raise ValueError('bad problem')
    rng = np.random.default_rng(seed+8000000)
    sham = np.random.default_rng(seed+9000000)
    different = (origins[:,None]!=origins[None,:]).any(axis=(2,3))
    width = origins.shape[-1]
    history,program,grades,progress,responses = [],[],[],[],[]
    for g in range(ROUNDS):
        if g:
            ranking = grades
            if method=='shuffle':
                ranking = [grades[i] for i in sham.permutation(len(grades))]
            parents = list(range(8)) if method=='fixed' else order(ranking)[:8]
        batch = []
        for i in range(ROWS):
            if method in ('uniform','corners'):
                tape = (rng.integers(-LIMIT,LIMIT+1,width) if method=='uniform'
                        else rng.choice([-LIMIT,LIMIT],width))
                query,expr = (i,tape),[-2,i,*tape.tolist()]
            elif method=='direct' or not g:
                query,expr = (i,origins[g,i]),[-1,g,i]
            else:
                a,b = rng.choice(parents,2,replace=True).tolist()
                op = 4 if method=='local' else int(rng.integers(6))
                k = 0
                if op==3:
                    k = int(rng.integers(1,width))
                if op==4:
                    k = int(rng.integers(1,width+1))*int(rng.choice([-1,1]))
                expr = [op,a,b,k]
                query = execute(expr,history)
            batch.append(query)
            program.append(expr)
        ans = simulate(g,batch)
        ok,pairs = score(ans,different)
        history.extend(batch)
        responses.extend(ans)
        for q,(row,_) in enumerate(batch):
            grades.append((int(ok[q].sum()),int(pairs[q]),0 if method=='cold' else int(priority[row])))
        progress.append(max(grades)[0])
    pick = order(grades)[0]
    chosen = history[pick]
    # Save an executable subgraph, retaining original node numbers.
    nodes = {}
    def visit(i):
        if i in nodes:
            return
        expr = program[i]
        if expr[0]>=0:
            visit(expr[1])
            visit(expr[2])
        nodes[i] = expr
    visit(pick)
    fresh = not any(i==chosen[0] and np.array_equal(t,chosen[1]) for i,t in history[:ROWS])
    return chosen,dict(pick=pick,graph=[[i,nodes[i]] for i in sorted(nodes)],
                    curve=progress,grade=list(grades[pick]),fresh=fresh,
                    predictions=responses[pick].tolist())


def reconstruct(plan,origins):
    nodes = {}
    for i,expr in plan['graph']:
        if expr[0]==-2:
            query = expr[1],np.array(expr[2:],dtype=np.int64)
        elif expr[0]==-1:
            query = expr[2],origins[expr[1],expr[2]]
        else:
            query = execute(expr,nodes)
        nodes[i] = query
    return nodes[plan['pick']]
