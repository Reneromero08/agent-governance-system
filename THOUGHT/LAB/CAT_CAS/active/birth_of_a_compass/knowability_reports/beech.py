"""Infer a pulse word and a two-register program from terminal bits.

FRAME: readout
OFF-FRAME: signed loss interventions on isolated Eigen Buddy adapter readouts with warm optimizer state
CARRIER: catalytic_tape
REPRO: OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ../../../../../../.venv-linux/bin/python -B -W error audit_beech.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, can discovered experimental programs force a feedback loop against every fixed plan
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled training dynamics on software copies, no semantic or deployed model claim
"""
from itertools import product

COEFF = (0,1,-1,.5,-.5,2,-2)
ALIGN = (0,1,-1)
SMALL = list(range(-7,8,2))


def words():
    for size in range(1,5):
        for w in product((1,-1,2,-2),repeat=size):
            yield list(w)


def find(read):
    paid = []
    for w in words():
        answer = read(w)
        paid.append([w,answer])
        if answer[0]!=answer[1]:
            return paid
    raise ValueError('no separator within grammar')


def reference(bits):
    changes = [j-256+.5 for j in range(len(bits)-1) if bits[j]!=bits[j+1]]
    assert len(bits)==513 and len(changes)==1
    return changes[0]


def update(prog,p,h,y):
    a,b,c0,c1,d = prog
    return b*p+(c1 if y else c0)*h,d*h


def passes(prog,table):
    for col,target in enumerate(SMALL):
        p,h = 0,len(SMALL)
        for _ in range(3):
            if abs(p)>8 or int(p)!=p:
                return False
            p,h = update(prog,p,h,table[int(p)+8][col])
        if p!=target:
            return False
    return True


def infer(tables,sham=False):
    solutions = []
    for a,t in zip(ALIGN,tables,strict=True):
        if sham:
            t = [v[1:]+v[:1] for v in t]
        for body in product(COEFF,repeat=4):
            p = [a,*body]
            if passes(p,t):
                solutions.append(p)
    return dict(first=solutions[0] if solutions else None,count=len(solutions))


def compile_rule(d):
    it = iter(d['attempts'])
    def answer(w):
        key,value = next(it)
        assert key==w
        return value
    attempts = find(answer)
    assert next(it,None) is None
    return dict(word=attempts[-1][0],L=reference(d['references']),
                program=infer(d['tables']),sham=infer(d['tables'],True))


def apply(rule,n,L,read):
    prog = rule['program']['first']
    p,h = [0]*n,[n]*n
    tape = []
    for _ in range(n.bit_length()-1):
        settings = [prog[0]*L+x for x in p]
        bits = read(rule['word'],settings)
        tape.append(dict(p=p,h=h,settings=settings,bits=bits))
        p,h = map(list,zip(*(update(prog,x,z,y)
                           for x,z,y in zip(p,h,bits,strict=True)),strict=True))
    return dict(tape=tape,out=p)
