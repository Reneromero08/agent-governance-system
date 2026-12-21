"""Common optimal search on the discovered model, plus disjoint relaxations.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_climb.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, testing recursive construction of certified search bounds
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sliding puzzles, no hardware claim
"""
from collections import deque
from hashlib import sha256
from heapq import heappop, heappush
from climb import swap

CAP = 8000


def tables(g):
    slots=[i for i in g.goal if i!=g.p]
    patterns=[]
    generated=0
    for i in range(0,len(slots),2):
        tiles=tuple(slots[i:i+2])
        root=(g.p,)+tiles
        todo=deque([root])
        d={root:0}
        settled=set()
        while todo:
            key=todo.popleft()
            if key in settled:
                continue
            settled.add(key)
            b=key[0]
            for _,c in g.edges[b]:
                generated+=1
                paid=int(c in key[1:])
                dest=(c,)+tuple(b if x==c else x for x in key[1:])
                if dest not in d or d[dest]>d[key]+paid:
                    d[dest]=d[key]+paid
                    (todo.append if paid else todo.appendleft)(dest)
        assert len(settled)==len(d)
        # Verify all one-move inequalities independently.
        for state,value in d.items():
            for _,v in g.edges[state[0]]:
                target=list(state)
                target[0]=v
                if v in state[1:]:
                    target[state.index(v)]=state[0]
                assert value<=d[tuple(target)]+int(v in state[1:])
        patterns.append((tiles,d))
    return patterns,generated


class Fast:
    def __init__(self,bank):
        # Each bit represents a rule. Larger correction, then earlier id wins.
        self.order=sorted(range(len(bank.rules)),key=lambda i:(bank.rules[i]['gain'],-i))
        self.gains=[0]+[bank.rules[i]['gain'] for i in self.order]
        self.start=(1<<len(self.order))-1
        self.bits=[[0]*bank.g.n for _ in bank.g.goal]
        for pos,i in enumerate(self.order):
            for slot,mask in enumerate(bank.rules[i]['mask']):
                for item in bank.g.goal:
                    if mask>>item&1:
                        self.bits[slot][item] |= 1<<pos
        for r in bank.rules:
            assert self(r['state'])==bank.value(r['state'])[0]

    def __call__(self,s):
        keep=self.start
        for i,t in enumerate(s):
            keep &= self.bits[i][t]
            if not keep:
                return 0
        return self.gains[keep.bit_length()]


def solve(g, start, method, data):
    best={start:0}
    queue=[]
    trace=sha256()
    checked=look=generated=serial=peak=0
    def put(s,d,path):
        nonlocal serial,checked,look
        checked+=1
        if method=='pair':
            h=sum(table[(s.index(g.p),)+tuple(s.index(v) for v in tiles)] for tiles,table in data)
        else:
            h=g.base(s)
            if method=='local' and s!=g.goal:
                b=s.index(g.p)
                h+=min(g.slack[b,c][s[c]] for _,c in g.edges[b])
                look+=len(g.edges[b])
            elif data is not None:
                h+=data(s)
        serial+=1
        heappush(queue,(d+h,h,serial,s,path))
    put(start,0,b'')
    result=None
    while queue:
        peak=max(peak,len(queue))
        f,h,_,s,path=heappop(queue)
        if len(path)!=best[s]:
            continue
        trace.update(bytes(s))
        if s==g.goal:
            assert f==len(path)
            result=list(path)
            break
        b=s.index(g.p)
        d=len(path)+1
        for a,c in g.edges[b]:
            if generated+look==CAP:
                break
            generated+=1
            child=swap(s,b,c)
            if d<best.get(child,CAP+1):
                if method=='local' and child!=g.goal and generated+look+len(g.edges[c])>CAP:
                    break
                best[child]=d
                put(child,d,path+bytes([a]))
        else:
            continue
        break
    return dict(path=result,trace=trace.hexdigest(),generated=generated,look=look,
                checked=checked,distinct=len(best),peak=peak)
