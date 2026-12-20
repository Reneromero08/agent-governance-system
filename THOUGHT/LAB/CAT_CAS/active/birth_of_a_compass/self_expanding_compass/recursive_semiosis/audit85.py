"""Check historical feasibility, replay with only packed bits and score by role.

FRAME: bridge
CONSTRUCTION INPUTS: historical anonymous rows and goals, visible source context, one bit, later anonymous readings
VERIFICATION INPUTS: unseen switch responses and terminal outcomes
CARRIER: catalytic_tape
REPRO: python -B run85.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer cross-view identity before selecting failure memory
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from collections import Counter
from itertools import permutations
from math import comb,prod
from random import Random
import json
from reader82 import MASKS
from reader85 import decoder,select
from source85 import history,environment,scene,source,TEST,TRAIN,COLS,HERE,check
from run85 import ARMS


def verify_fit(b,block):
    past,goals = history(b)
    check(set(TEST).isdisjoint(TRAIN) and all(pair in TRAIN for pair,_ in goals))
    matrix = [[1]*6 for _ in COLS]
    for s,d in past:
        check(len({x for x,_ in s+d})==16)
        for i in COLS:
            for j in COLS:
                data = [(x,v[i]) for x,v in s]+[(x,v[j]) for x,v in d]
                edges = {x^y for x,u in data for y,v in data if u!=v}
                weights = [(280//comb(8,m.bit_count())) << (16-len({x&m for x,_ in data}))
                           for m in MASKS if all(e&m for e in edges)]
                matrix[j][i] *= sum(weights)
    scores = {p:prod(matrix[j][i] for j,i in enumerate(p)) for p in permutations(COLS)}
    best = max(scores,key=scores.get)
    votes = Counter(pair.index(best[j]) for pair,j in goals if best[j] in pair)
    check(block["fits"][0]==[list(best),int(votes[1]>votes[0])])
    check(block["unique"]==(sum(v==scores[best] for v in scores.values())==1))
    reverse = {p:prod(matrix[5-j][i] for j,i in enumerate(p)) for p in scores}
    check(all(reverse[p[::-1]]==v for p,v in scores.items()))
    return sum(v>0 for v in scores.values())


def pack(blocks):
    # Discard other policies, old outcomes and future metadata.
    contexts,stream = [],[]
    for b,block in enumerate(blocks):
        mapping,r = block["fits"][0]
        bits = block["streams"][0]
        ptr = 0
        records = iter(block["records"])
        for seed in range(786004+12*b,786012+12*b):
            w,order = scene(seed)
            for t,g in TEST:
                a,h = next(records)
                check(h==sum((w[order[0]][j]^w[order[0]^(1<<a)][j])*k
                             for j,k in ((t,2),(g,1))))
                if h!=2:
                    value = int(bits[ptr])
                    check(value==(h%2 if r else h//2))
                    ptr += 1
                    contexts.append((b,seed,t,g,a,mapping,r))
                    stream.append(value)
        check(ptr==len(bits) and next(records,None) is None)
    return contexts,bytes(sum(v<<k for k,v in enumerate(stream[i:i+8]))
                          for i in range(0,len(stream),8))


def replay(contexts,bits):
    last = None
    for index,(b,seed,t,g,a,mapping,r) in enumerate(contexts):
        _,truth,bias = environment(b)
        if seed!=last:
            last = seed
            w,order = scene(seed)
            rows = source(w,order)
            x = order[0]
            z = next(u for u in order if (u^x).bit_count()==(3 if b<32 else 5)
                     and all((u^v).bit_count()>=2 for v,_ in rows))
            fn = decoder(rows,z,[w[z][j] for j in truth],mapping)
        check((z^(x^(1<<a))).bit_count()>=2)
        rng = Random(seed*100+6*t+g)
        role = bias^int(rng.randrange(8)==0)
        target = (t,g)[role]
        guard = rng.choice(sorted(set(COLS)-{t,g}))
        T,G = truth.index(target),truth.index(guard)
        bit = (bits[index//8]>>(index%8))&1
        i = select(fn(t,g,a,T,G),r,bit)
        yield [seed,t,g,z,T,G],i,role,r,w


if __name__=="__main__":
    blocks = json.loads((HERE/"source85.json").read_text())
    print("feasible maps",Counter(verify_fit(b,block) for b,block in enumerate(blocks)))
    print("patterns",Counter(h for block in blocks for _,h in block["records"]))
    contexts,bits = pack(blocks)
    logs = json.loads((HERE/"traces85.json").read_text())
    counts = json.loads((HERE/"counts85.json").read_text())
    stream = replay(contexts,bits)
    for name in ("near85","far85"):
        c,roles,by_role = Counter(),Counter(),Counter()
        for row in logs[name]:
            key,i,actual,predicted,w = next(stream)
            check(key==row[:6] and i==row[6][0])
            seed,t,g,z,T,G = key
            _,truth,_ = environment((seed-786000)//12)
            target,guard = truth[T],truth[G]
            wins = [int(w[z][target]!=w[z^(1<<a)][target] and w[z][guard]==w[z^(1<<a)][guard])
                    for a in row[6]]
            check(wins==row[7])
            for arm,win in zip(ARMS,wins,strict=True):
                c[arm]+=win
            roles[actual,predicted] += 1
            check(row[6][3+actual]==row[6][-1])
            by_role[actual,"net over guard"] += wins[0]-wins[4]
            by_role[actual,"fixed codes disagree"] += row[6][3]!=row[6][4]
            c["forecast"]+=int(actual==predicted)
            if actual==predicted:
                check(i==row[6][-1])
            else:
                c["mismatch_delta"]+=wins[-1]-wins[0]
        print(name,roles,c,by_role)
        check(all(counts[name][k]==v for k,v in c.items() if k!="mismatch_delta"))
    check(next(stream,None) is None)
    print(len(contexts),"replayed from",len(bits),"bytes plus context")
