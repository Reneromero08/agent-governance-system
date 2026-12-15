"""Post-grade construction on the two menus that fail even with perfect replies.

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
from oppose61 import topology,Book,READER,MENU,witness


def encode(n,wire):
    return [sum(1<<i for i,row in enumerate(wire) if j in row) for j in range(n)]


def propose(wire,n,m,t,k,y,code):
    # Add private output bits for the candidate sites. They are predicted
    # by the learner and never observed. No menus, targets or true site
    # values are revealed beyond the public topology and opening signs.
    extra = len(wire)
    seen = (1<<m)-1
    target = ((1<<t)-1)<<m
    options = ((1<<MENU)-1)<<(m+t)
    ids = ((1<<n)-1)<<extra
    work = Counter()
    cols = [row|(1<<(extra+j)) for j,row in enumerate(encode(n,wire))]
    book = Book(cols,extra+n,work)
    a,b,c,d = witness(book,seen,y,target,options|ids,k,code,work)
    require(b is not None and (a^b)&target,"missing rival")
    delta = (a^b)>>extra
    # Supplied synthesis rule. For triples, one or three differing sites
    # distinguish the pair. Try a single difference and two equal sites.
    diff = [j for j in range(n) if delta>>j&1]
    common = [j for j in range(n) if j not in diff]
    proposals = (tuple(sorted((j,x,z))) for j in diff for x,z in combinations(common,2))
    selected = next(row for row in proposals if row not in wire)
    return dict(change=diff,sites=[a>>extra,b>>extra],cost=[c,d],probe=selected,
                menu_splits=((a^b)&options).bit_count(),work=work)


def verify(wire,n,m,t,k,y,result):
    probe = result["probe"]
    require(len(set(probe))==3 and probe not in wire,"existing probe")
    rows = []
    for j in range(k+1):
        for choice in combinations(range(n),j):
            def read(row):
                return len(set(choice).intersection(row))%2
            bits = [read(row) for row in wire]
            if sum(bit<<i for i,bit in enumerate(bits[:m]))!=y:
                continue
            rows.append((sum(1<<i for i in choice),bits[m:m+t],bits[m+t:],read(probe)))
    pair = [next(row for row in rows if row[0]==x) for x in result["sites"]]
    require(pair[0][1]!=pair[1][1] and pair[0][3]!=pair[1][3],"test failed")
    require(all(row[0].bit_count()==d for row,d in zip(pair,result["cost"],strict=True)),"cost")
    answers = {}
    for bit in (0,1):
        answers[bit] = sorted({tuple(row[1]) for row in rows if row[3]==bit})
    result.update(worlds=len(rows),outcomes=[len(answers[b]) for b in (0,1)],
                  forced=all(len(answers[b])==1 for b in (0,1)),
                  blind=pair[0][2]==pair[1][2],answers=[answers[0],answers[1]])


def run(mode):
    data,key = fetch("oppose61")
    limits,tag = fetch("limits61")
    require(limits["source"]==key,"lineage")
    code,*_,reader = load()
    require(reader==READER,"reader")
    gen = topology()
    reports = []
    for n,i,seed,info in limits["cases"]:
        if "blocked" not in info["perfect"]:
            continue
        m,t,k = {14:(13,10,4),16:(18,14,5)}[n]
        _,data_rows = gen(n,4*(m+t+MENU),0.,seed)
        wire = list(dict.fromkeys(tuple(z[:3]) for z in data_rows))[:m+t+MENU]
        mask,y = data["record"][str(n)][i]["directed"]["trace"][0][:2]
        require(mask==(1<<m)-1 and len(wire)==m+t+MENU,"opening")
        result = propose(wire,n,m,t,k,y,code)
        verify(wire,n,m,t,k,y,result)
        print(n,i,result)
        reports.append([n,i,result])
    require(len(reports)==2,"post-grade subset")
    seal("design61",dict(source=tag,code=pin(HERE/"design61.py"),reader=reader,reports=reports),mode)


if __name__=="__main__":
    run(sys.argv[1])
