"""Step-by-step integer oracle for the standalone signed-triple solver.

FRAME: readout (OFF-FRAME)
MOONSHOT_BRANCH: Catalytic QEMU V16
CORE_TARGET: recompute all signed messages, magnetizations and diagnostic tape states independently
BRANCH_STATUS: OPEN
OFF_MOONSHOT: full signed-triple solver with witness readout
CARRIER: catalytic_tape
GEOMETRY: two 4096-word tapes, at most 600 variables and 4096 triples
TAPE-NATIVE LOOP: update signed messages in order, unwind each stage and verify the occupied tape
REPRO: nice -n 15 ionice -c 3 repository Python -B -W error v16/check_cavity_steps.py
HARDWARE DEPENDENCY: Linux x86-64, GCC and libLLVM 21.1 for native checks
"""

from functools import lru_cache
from itertools import product
import random
import struct

import cavity_build as b
from cavity_build import require

MASK=(1<<32)-1
CUBE=list(product((1,-1),(2,-2),(3,-3)))
KNOTS=b.knots()


def clip(x,k=32767):
    return min(k,max(-k,x))


def divide(x):
    return x//100 if x>=0 else -((-x)//100)


def nonlinearity(k,x):
    if not k and abs(x)>=32768:
        return -32767 if x<0 else 32767
    if k==2 and x<=0:
        return 0
    i,f=divmod(min(abs(x),32752 if k else 32767),128)
    table=KNOTS[k]
    y=table[i]+(table[i+1]-table[i])*f//128
    return -y if x<0 else y


def draw(seed,n,m,hard=True,duplicates=True):
    rng=random.Random(seed)
    edge=(-32768,32767,0,-1,1,-32752,32601,32600,32752)
    soft=[rng.choice(edge) if j%2==0 else rng.randrange(-32768,32768) for j in range(n)]
    rows=CUBE.copy() if hard else []
    require(n>=3 and len(rows)<=m<=4096 and n<=600,"Shape")
    while len(rows)<m:
        idx=([rng.randrange(1,n+1) for _ in range(3)] if duplicates else rng.sample(range(1,n+1),3))
        rows.append(tuple(v*rng.choice((1,-1)) for v in idx))
    rng.shuffle(rows)
    return soft,rows


def pack(problem,bethe,bp):
    soft,rows=problem
    return (struct.pack("<4I",len(soft),len(rows),bethe,bp)+struct.pack("<%dh"%len(soft),*soft)
            +bytes((len(soft)%2)*2)+b"".join(struct.pack("<3h",*row) for row in rows))


def errors(rows,spins):
    return sum(all(x*spins[abs(x)-1]<0 for x in clause) for clause in rows)


def solve(problem,tape,bethe,bp,temps,corrupt=False,skip=False,trace=None,occupied=True):
    """Emulate the original Q32 encoding. Sum the resulting messages from
    scratch on every step. The trace optionally includes expected *physical*
    words for a schedule carrying the sum through the stage."""
    soft,rows=problem
    n,m=len(soft),len(rows)
    base=list(struct.unpack("<4096I",tape))
    def raw(i,x):
        return (base[i]+(1<<30)-clip(x)*32768)&MASK
    def signed_delta(i,word):
        return (word-base[i])&MASK
    def spin(i,word):
        d=signed_delta(i,word)
        return -1 if (1<<30)<=d<(3<<30) else 1
    def read(i,word):
        d=(1<<30)-signed_delta(i,word)
        return clip(((d+(1<<31))% (1<<32)-(1<<31))//32768)
    start=[raw(i,v) for i,v in enumerate(soft)]
    words=start[:]
    witness=[spin(i,w) for i,w in enumerate(words)]
    best=after=initial=errors(rows,witness)
    for t in range(temps):
        if best==0:
            break
        words=start[:]
        for stage,steps in enumerate((bethe,bp)):
            if not best:
                break
            u=[[0,0,0] for _ in rows]
            prior=[nonlinearity(1,clip(read(i,w),32600)) for i,w in enumerate(words)]
            feedback=[divide(v*35) if stage else 0 for v in prior]
            for s in range(steps):
                if not best:
                    break
                if stage:
                    scale=22938+9502*s//max(1,steps-1)
                    rho=(2130,1720,1475,3072,1229,1024)[t]*max(0,s-6)//max(1,steps-6)
                    weight=1228*max(0,8-s)//8
                else:
                    if corrupt and s==steps//2:
                        words=[v^(0x3a5c1234+(i%2)*(1<<31)) for i,v in enumerate(words)]
                    scale=(19005,17039,15401,22282,13763,11796)[t]+7864*s//max(1,steps-1)
                    weight=1024*max(0,6-s)//6
                    rho=0
                h=[nonlinearity(1,read(i,v))+prior[i]*weight//4096+feedback[i]*rho//4096
                   for i,v in enumerate(words)]
                for j in (reversed(range(m)) if s%2 else range(m)):
                    idx=[abs(x)-1 for x in rows[j]]
                    sign=[1 if x>0 else -1 for x in rows[j]]
                    cost=[nonlinearity(0,h[v]-u[j][a]) for a,v in enumerate(idx)]
                    if stage:
                        cost=[(32768-q*x)//2 for q,x in zip(sign,cost,strict=True)]
                    new=[]
                    for a in range(3):
                        field=scale*(cost[a-1]*cost[a-2]//32768)//32768
                        if stage:
                            target=sign[a]*nonlinearity(2,field)
                            new.append(divide(58*target+42*u[j][a]))
                        else:
                            target=nonlinearity(1,sign[0]*sign[1]*sign[2]*field)
                            new.append(divide(65*target+35*u[j][a]))
                    for a,v in enumerate(idx):
                        h[v]+=new[a]-u[j][a]
                    u[j]=new
                total=[0]*n
                for clause,msg in zip(rows,u,strict=True):
                    for x,y in zip(clause,msg,strict=True):
                        total[abs(x)-1]+=y
                for i,v in enumerate(total):
                    f=clip(v+rho*feedback[i]//4096,26624 if stage else 24576)
                    if stage:
                        feedback[i]=(3*feedback[i]+f)//4
                    words[i]=raw(i,nonlinearity(0,f))
                hard=[spin(i,v) for i,v in enumerate(words)]
                if trace is not None:
                    trace.extend([t,stage,s,*[a for row in u for a in row]])
                    for i,v in enumerate(words):
                        trace.extend([read(i,v),hard[i],total[i],prior[i],feedback[i],
                                      base[i]+(total[i] if occupied else 0)])
                count=errors(rows,hard)
                if count<best:
                    witness,best=hard,count
            if steps and trace is not None:
                trace.extend([t,stage,-1,*base[:n]])
            if not stage:
                after=min(after,best)
    if corrupt:
        words=[w^((1<<31) if i%2==0 else 0) for i,w in enumerate(words)]
        witness=[spin(i,v) for i,v in enumerate(words)]
        best=errors(rows,witness)
    if skip:
        base[:n]=words
    return (initial,after,best,*witness),struct.pack("<4096I",*base)
