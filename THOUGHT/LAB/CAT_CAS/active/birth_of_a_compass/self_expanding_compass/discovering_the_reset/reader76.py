"""Standalone receiver. Never imports the world, its seeds, families or grader.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from collections import defaultdict
from itertools import combinations,product
import json
import sys
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parent.parent/"finding_the_reference"))
from reader75 import key as inherited


def partition(labels,rule=5):
    return inherited(list(labels),rule,120)


def identify(env,rows,labels,rule=5):
    table,inv = env
    width = len(rows[0])
    first,pairs = {},[]
    for i,v in enumerate(labels):
        j = first.setdefault(v,i)
        if j!=i:
            pairs.append((j,i))
    if not pairs:
        return dict(fit=None,reason="no collision",tested=0,parts=0)
    # Split each program exactly once with up to five trailing symbols.
    # Match cuts on a few repeated responses, then check the whole record.
    selected = pairs[:9]
    trials = [rows[i] for pair in selected for i in pair]
    level = [((),[0]*len(trials))]
    heads = defaultdict(list)
    tails = []
    short = []
    count = 0
    for length in range(6):
        nxt = []
        for w,v in level:
            count += 1
            left = tuple(table[inv[b]][a] for a,b in zip(v[::2],v[1::2]))
            heads[left].append(w)
            if length:
                right = tuple(table[b][inv[a]] for a,b in zip(v[::2],v[1::2]))
                if length==5:
                    tails.append((right,w))
                # A shorter word is the entire product. Its empty
                # prefix has identity fingerprint on each collision.
                elif not any(right):
                    short.append(w)
            if length<5:
                for port in range(width):
                    nxt.append((w+(port,),[table[state][r[port]] for state,r in zip(v,trials)]))
        level = nxt
    def candidates():
        yield from short
        for key,w in tails:
            for u in heads.get(key,()):
                yield u+w
    def read(w,x):
        y = 0
        for i in w:
            y = table[y][x[i]]
        return y
    target = partition(labels,rule)
    fit = []
    tested = 0
    for w in candidates():
        tested += 1
        if partition([read(w,x) for x in rows],rule)==target:
            fit.append(list(w))
            if len(fit)>1:
                break
    return dict(fit=fit[0] if len(fit)==1 else None,parts=count,tested=tested,
                reason=("missing","unique","ambiguous")[len(fit)])


def responses(laws,controls):
    # Evaluate a row in two formal symbols. Free cancellation is safe
    # for all groups. Distinct strings can still agree on a real device.
    out = []
    for law in laws:
        stack = []
        for i in law:
            for j in controls[i]:
                if stack and j==-stack[-1]:
                    stack.pop()
                else:
                    stack.append(j)
        out.append(tuple(stack))
    return tuple(out)


def row(width,moves):
    arrays = [[] for _ in range(width)]
    for port,token in moves:
        arrays[port].append(token)
    return arrays

def catalogue(width,laws,radius):
    # Branch on all signed command edits at every port. The two inputs
    # are predictions, and a port may use both. Work only with the
    # measured effect of a move on the calibration games.
    edits = []
    for i in range(width):
        for j in (1,2,-1,-2):
            joint = responses(laws,row(width,[(i,j)]))
            # Two basis trials on the product clock. The routing model
            # assumes composition of the observed changes on clocks.
            effect = tuple(sum(inputs[v] for v in w)%210
                           for w in joint for inputs in ((0,1,0,0,-1),(0,0,1,-1,0)))
            edits.append(((i,j),effect))
    seen = {(0,0,0,0):()}
    front = list(seen)
    for _ in range(radius):
        nxt = []
        for state in front:
            for move,change in edits:
                child = tuple((x+y)%210 for x,y in zip(state,change))
                if child not in seen:
                    seen[child] = seen[state]+(move,)
                    nxt.append(child)
        front = nxt
    return seen


def games(orders):
    # Columns correspond to all possible pairs of predictions, including
    # equality. Class 2 means the challenge cannot tell the sources apart.
    tasks = [(q,i,j,t) for q in orders for i in range(q) for j in range(q) for t in (0,1)]
    def pack(answers):
        mask = [0]*max(orders).bit_length()
        for idx,v in enumerate(answers):
            for k in range(v.bit_length()):
                if (v>>k)&1:
                    mask[k] |= 1<<idx
        return tuple(mask)
    truth = [0,0,0]
    for ix,(_,i,j,t) in enumerate(tasks):
        truth[2 if i==j else t] |= 1<<ix
    def encode(effect):
        return pack((i*effect[2*t]+j*effect[2*t+1])%q for q,i,j,t in tasks)
    return truth,encode,pack(i if t==0 else j for q,i,j,t in tasks)


def matches(a,b,full):
    different = 0
    for i,j in zip(a,b):
        different |= i^j
    return full^different


def decode(truth,full,left,right,same):
    # The five possible equality partitions of three answers. No
    # partition is assigned a meaning until the game labels agree.
    masks = (left&right,left&~right,right&~left,same&~left,full&~(left|right|same))
    tags = []
    for mask in masks:
        owners = [i for i,t in enumerate(truth) if mask&t]
        if len(owners)>1:
            return None
        tags.append(owners[0] if owners else -1)
    return tags


def design(width,laws,radius,orders):
    truth,encode,first = games(orders)
    full = sum(truth)
    seen = catalogue(width,laws,radius)
    options = []
    for effect,program in seen.items():
        record = encode(effect)
        options.append((program,record,matches(record,first,full)))
    tested = 0
    best = None
    for i,(a,m,u) in enumerate(options):
        if best and 2*len(a)>=best[0]:
            break
        for k in range(i+1,len(options)):
            b,n,v = options[k]
            if best and len(a)+len(b)>=best[0]:
                break
            tested += 1
            decoder = decode(truth,full,u,v,matches(m,n,full))
            if decoder is not None:
                best = (len(a)+len(b),a,b,decoder)
    return dict(states=len(seen),tested=tested,program=None if best is None else
                dict(moves=[best[1],best[2]],decoder=best[3]))


def challenge(width,laws,train):
    # No access to test buttons. Rank legal challenges on calibration
    # examples by how often our fitted laws predict different replies.
    table,rows = train
    def merit(x):
        words = responses(laws,[[i] if i else [] for i in x])
        def predict(w,r):
            y = 0
            for i in w:
                y = table[y][r[i-1]]
            return y
        return sum(predict(words[0],r)!=predict(words[1],r) for r in rows)
    choices = list(product(range(3),repeat=width))
    return sorted(choices,key=lambda x:(-merit(x),sum(i!=0 for i in x),x))

def next_read(answers):
    # The reporting channel alone may corrupt one reply. Spend the last
    # repeat on the inconsistent pair. After that the fault is spent.
    # A call with the history so far returns the index to request.
    # The caller must query that setting, even if it repeats.
    raw = iter(answers)
    spent = False
    restored = []
    for i in range(3):
        try:
            a = next(raw)
            if not spent:
                b = next(raw)
                if a!=b:
                    c = next(raw)
                    if c!=a and c!=b:
                        return None,None
                    a,spent = c,True
            restored.append(a)
        except StopIteration:
            return i,None
    return None,restored


def read(answers,code):
    idx,recovered = next_read(answers)
    if recovered is None:
        return [idx,-1]
    classes = [(0,0,0),(0,0,1),(0,1,0),(0,1,1),(0,1,2)]
    return [None,code[classes.index(partition(recovered))]]


def fit(table,packets,rule):
    return [[identify(table,rows,v,rule) for v in two] for rows,two in packets]


def plans(table,given):
    results = []
    for rows,laws in given:
        if None in laws:
            results.append(None)
            continue
        width = len(rows[0])
        options = [design(width,laws,radius,orders) for radius,orders in
                   [(3,(2,3,5,7)),(1,(2,3,5,7)),(3,(2,))]]
        results.append(dict(laws=laws,options=options,menu=challenge(width,laws,(table,rows))))
    return results


if __name__=="__main__":
    for request in sys.stdin:
        op,data = json.loads(request)
        result = {"fit":fit,"plans":plans,"read":read}[op](*data)
        print(json.dumps(result,separators=(",",":")),flush=True)
