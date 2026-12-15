"""Reapply the proposed observation rule for both replies until the target is forced.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B ledger61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter
from itertools import combinations
import sys
from source61 import require,pin,seal,fetch,HERE
from writer61 import load
from design61 import propose,encode,topology,Book,READER,MENU,witness


def plan(wire,n,m,t,k,y,code,work):
    # Additional probes are inserted after the prefix and before the
    # targets. The original menu remains unavailable for this test.
    seen,target = (1<<m)-1,((1<<t)-1)<<m
    book = Book(encode(n,wire),len(wire),work)
    a,b,*_ = witness(book,seen,y,target,0,k,code,work)
    if b is None:
        return dict(answer=a>>m)
    item = propose(wire,n,m,t,k,y,code)
    work.update(item["work"])
    q = item["probe"]
    require(q not in wire and len(set(q))==3,"ineligible")
    extended = [*wire[:m],q,*wire[m:]]
    return dict(probe=q,children=[plan(extended,n,m+1,t,k,y|(bit<<m),code,work) for bit in (0,1)])


def audit(tree,wire,n,m,t,k,y):
    def read(row):
        return sum(x in sites for x in row)%2
    def word(rows):
        return sum(read(r)<<i for i,r in enumerate(rows))
    costs = []
    outcomes = set()
    paths = set()
    for c in range(k+1):
        for sites in combinations(range(n),c):
            if word(wire[:m])!=y:
                continue
            node = tree
            path = ()
            while "probe" in node:
                bit = read(node["probe"])
                path += (bit,)
                node = node["children"][bit]
            answer = word(wire[m:m+t])
            require(node["answer"]==answer,"bad leaf")
            costs.append(len(path))
            outcomes.add(answer)
            paths.add(path)
    def leaves(node):
        return 1 if "answer" in node else sum(map(leaves,node["children"]))
    require(len(paths)==leaves(tree),"unreached branch")
    return dict(worst=max(costs),worlds=len(costs),leaves=len(paths),
                floor=(len(outcomes)-1).bit_length(),distinct=len(outcomes))


def run(mode):
    data,key = fetch("oppose61")
    limits,tag = fetch("limits61")
    first,ref = fetch("design61")
    require(first["source"]==tag and limits["source"]==key,"chain")
    code,*_,reader = load()
    require(reader==READER==first["reader"],"reader")
    gen = topology()
    reports = []
    for n,i,seed,info in limits["cases"]:
        if "blocked" not in info["perfect"]:
            continue
        m,t,k = {14:(13,10,4),16:(18,14,5)}[n]
        _,rows = gen(n,4*(m+t+MENU),0.,seed)
        wire = list(dict.fromkeys(tuple(z[:3]) for z in rows))[:m+t+MENU]
        y = data["record"][str(n)][i]["directed"]["trace"][0][1]
        work = Counter()
        tree = plan(wire,n,m,t,k,y,code,work)
        require(list(tree["probe"])==next(doc["probe"] for nn,j,doc in first["reports"]
                                           if (nn,j)==(n,i)),"first probe")
        report = dict(tree=tree,work=work,**audit(tree,wire,n,m,t,k,y))
        print(n,i,report)
        reports.append([n,i,report])
    seal("tree61",dict(source=ref,code=pin(HERE/"tree61.py"),reader=reader,reports=reports),mode)


if __name__=="__main__":
    run(sys.argv[1])
