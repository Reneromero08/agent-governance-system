"""Keep both programs readable, then try the acquired search on independent wiring.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter
from importlib.util import spec_from_file_location,module_from_spec
from itertools import combinations
from math import comb
from random import Random
import sys
from source61 import HERE,pin,require,fetch,seal
from search61 import Book,common
from run61 import READER,files

NET = HERE.parents[1]/"neon_compass_aids/wall_followups/wall4_noisy_3xor_lpn_benchmark.py"
SHA = "4dd34810bc79161fdcdc4fdc71b965c0dc2cd07bd7be58b3008e031f6195eb62"


def topology():
    require(pin(NET)==SHA,"topology changed")
    spec = spec_from_file_location("graph61",NET)
    src = module_from_spec(spec)
    spec.loader.exec_module(src)
    return src.generate_noisy_3xor


def routes(generator,n,m,t,k,seed):
    # Take only the incidence triples. Discard both the source labels
    # and its planted assignment. Predict changes on other routes.
    _,triples = generator(n,2*(m+t),0.,seed)
    wire = list(dict.fromkeys((a,b,c) for a,b,c,_ in triples))[:m+t]
    require(len(wire)==m+t,"insufficient distinct routes")
    columns = [0]*n
    for j,row in enumerate(wire):
        for x in row:
            columns[x] |= 1<<j
    changed = set(Random(seed+71291).sample(range(n),k))
    def change(row):
        return len(changed.intersection(row))%2
    past = sum(change(row)<<j for j,row in enumerate(wire[:m]))
    future = sum(change(row)<<(j+m) for j,row in enumerate(wire[m:]))
    return columns,past,future


def brute(columns,seen,target,y,k):
    tried = 0
    for d in range(k+1):
        truths = set()
        for action in combinations(columns,d):
            guess = 0
            for v in action:
                guess ^= v
            tried += 1
            if guess&seen==y:
                truths.add(guess&target)
        if truths:
            return (d,tuple(sorted(truths))),tried
    return None,tried


def greedy(columns,seen,target,y,k,work):
    answer = 0
    W = (max(seen,target).bit_length()+63)//64
    for j in range(k):
        if not y:
            break
        x = min(columns,key=lambda a:((a&seen)^y).bit_count())
        work["greedy_words"] += 3*len(columns)*W
        answer ^= x
        y ^= x&seen
    return None if y else answer&target


def spin(code,n,m,t,k,seed,generator):
    columns,y,truth = routes(generator,n,m,t,k,seed)
    seen = (1<<m)-1
    target = ((1<<t)-1)<<m
    work = Counter()
    book = Book(columns,m+t,work)
    answer = book.solve(seen,target,y,k,code,work,True)
    require(answer is not None,"lost cause")
    prediction = common(answer)
    outcome = Counter(n=1,right=int(prediction==truth),ambiguous=int(prediction is None),
                      wrong=int(prediction is not None and prediction!=truth),
                      cheaper=int(answer[0]<k),possibilities=sum(comb(n,i) for i in range(k+1)),
                      branches=work["branches"],nodes=work["nodes"],work=sum(work.values()))
    foil = greedy(columns,seen,target,y,k,work)
    shuffled = columns[:]
    Random(seed+1051).shuffle(shuffled)
    shuffled = [(x&seen)|(z&target) for x,z in zip(columns,shuffled,strict=True)]
    broken = common(Book(shuffled,m+t,Counter()).solve(seen,target,y,k,code,Counter(),True))
    outcome.update(greedy=int(foil==truth),greedy_wrong=int(foil is not None and foil!=truth),
                   greedy_words=work["greedy_words"],shuffled=int(broken==truth))
    if n<=16:
        ref,tried = brute(columns,seen,target,y,k)
        cost = Counter()
        alt = book.solve(seen,target,y,k,(code&255)|0xf00,cost)
        plain = Counter()
        unassisted = book.solve(seen,target,y,k,code,plain)
        require(answer==ref==alt==unassisted,"uncertified minimum")
        outcome.update(checked=1,enumerated=tried,wide=cost["branches"],plain=plain["branches"])
    return outcome


def networks(code):
    gen = topology()
    totals = {}
    for n,m,t,k,N in [(12,9,9,4,128),(16,18,14,5,128),
                      (256,1280,256,8,32),(512,2560,512,16,16)]:
        row = Counter()
        peaks = 0
        for i in range(N):
            c = spin(code,n,m,t,k,61206050+n*1000+i,gen)
            peaks = max(peaks,c["branches"])
            row.update(c)
        row["max_branches"] = peaks
        totals[str(n)] = row
        print("transfer",n,dict(row),flush=True)
    return totals


def physical():
    from stack61 import calibration,check,shift,read
    parent,source,table = calibration()
    low,high,_ = read(parent["snapshot"],source,table)
    require(high==0,"nonempty parent")
    rng = Random(61631240)
    words = [sum(((i+j)%4)<<(j*2) for j in range(8)) for i in range(4)]
    words.extend(rng.sample(range(65536),60))
    totals = Counter()
    for code in words:
        raw,n = shift(parent["snapshot"],source[3],source[5],code)
        a,b,p,moved = check(raw,parent,source,table)
        require((a,b,n)==(low,code,moved),"lost layer")
        bad = read(raw,source,table,True)
        rev = read(raw,source,table,False,True)
        totals.update(n=1,checks=1016,probes=p,touched=n,commuting=int(bad[:2]==(a,b)),
                      reversed_low=int(rev[0]==a),reversed_high=int(rev[1]==b))
    print("retention",dict(totals),flush=True)
    return dict(counts=totals,words=words,strides=[t[1] for t in table])


def collisions(code):
    # A second copy of each hidden effect. Tests see their difference
    # in phase. The target may depend on either their product or one alone.
    tally = Counter()
    rng = Random(61828391)
    for n in (7,17,31):
        for _ in range(64):
            m = 2*n
            order = list(range(n))
            rng.shuffle(order)
            mixed = [1<<j for j in order]
            u = rng.randrange(n)
            y = mixed[u]
            for resolved in (0,1):
                goal = 1<<m
                observed = []
                for i,x in enumerate(mixed):
                    difference = x|(x<<n)
                    observed.extend([difference|goal,difference|(goal if resolved else 0)])
                seen = goal-1
                check = Book(observed,m+1,Counter()).solve(seen,goal,y|(y<<n),2,code,Counter())
                require(check==(1,(goal,) if resolved else (0,goal)),"alias control")
                tally["agreed" if resolved else "ambiguous"] += 1
    return tally


def run(mode):
    from writer61 import load
    code,*_,key = load()
    require(key==READER and fetch("reader61")[1]==key,"reader")
    data = dict(reader=key,inputs=files(),topology=SHA,physical=physical(),
                collisions=collisions(code),networks=networks(code))
    seal("transfer61",data,mode)


if __name__=="__main__":
    run(sys.argv[1])
