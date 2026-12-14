"""Expose the four-way sampler, never a graph or search outcome.

FRAME: bridge
CONSTRUCTION INPUTS: sampler arithmetic, two-bit output relabeling and inherited probing programs
VERIFICATION INPUTS: arbitrary shifts, original graph search, traces and BFS
CARRIER: catalytic_tape
REPRO: python -B phase_six.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover equivalent encodings of the island sampler from failed merges
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a pinned software sampler with four choices, synthetic graph families and a supplied rotation
"""
import ast
import z3 as z
from evidence import check,digest
from projected_machine import Symbolic
from joint_changes import refine,directions,read
from hop_bits import CORE,OWNERS,MASK

SIX = CORE/'candidates'/'cand_stconn_eigen_buddy_gen6_distilled.py'
PIN = 'a03c6cef78d79ab21f11106dd1ae2c36fd027de75a5fb59a0677774e0e210ae8'


def constants():
    check(all(digest(p.read_bytes())==v for p,v in {**OWNERS,SIX:PIN}.items()),'Source drift')
    tree = ast.parse(SIX.read_text())
    fixed = {a.targets[0].id:a.value.value for a in tree.body if
             isinstance(a,ast.Assign) and isinstance(a.targets[0],ast.Name)
             and isinstance(a.value,ast.Constant)}
    ports = [op for op in ast.walk(tree) if isinstance(op,ast.BinOp) and
             isinstance(op.op,ast.Mod) and isinstance(op.left,ast.BinOp)
             and ast.unparse(op.left.left)=='w']
    check(fixed['_MASK32']==MASK and len(ports)==16 and
          all(ast.unparse(op)=='(w >> 16) % deg' for op in ports),'Different port')
    return fixed['_LCG_A'],fixed['_LCG_C'],ports[0].left.right.value


def parity(word,r):
    bit = z.BoolVal(False)
    while r:
        k = (r&-r).bit_length()-1
        bit = z.Xor(bit,z.Extract(k,k,word)==1)
        r &= r-1
    return bit


class Machine:
    def __init__(self):
        self.a,self.c,self.k = constants()
        self.oracle = Symbolic(34,self.emit,self.step)
        self.symbolic = 0

    def emit(self,x):
        return [(z.LShR(x,self.k)+z.LShR(x,32))&3]

    def step(self,x):
        band = x&(3<<32)
        return [band|((x*self.a+self.c)&MASK),band|((x+1)&MASK)]

    def point(self,rows,x):
        # Integer implementation of the public reading, independent of SMT.
        y = ((x>>self.k)+(x>>32))%4
        for j,t in enumerate(self.step(x)):
            y |= read(rows,t)<<(2+j*len(rows))
        return y

    def challenge(self,rows,d):
        for x in (0,*((1<<k)-1 for k in range(1,35))):
            if self.point(rows,x)!=self.point(rows,x^d):
                return x,x^d
        self.symbolic += 1
        u = z.BitVec('u',34)
        bad = [self.emit(u)[0]!=self.emit(u^d)[0]]
        for a,b in zip(self.step(u),self.step(u^d),strict=True):
            bad.extend(parity(a^b,r) for r in rows)
        s = z.SolverFor('QF_BV')
        s.add(z.simplify(z.Or(bad)))
        if s.check()==z.unsat:
            return None
        # Canonicalize so the result never depends on solver witness order.
        x = 0
        for k in reversed(range(34)):
            clear = z.Extract(k,k,u)==0
            status = s.check(clear)
            check(status in (z.sat,z.unsat),'Unknown witness')
            if status==z.sat:
                s.add(clear)
            else:
                s.add(z.Not(clear))
                x |= 1<<k
        check(self.point(rows,x)!=self.point(rows,x^d),'False solver witness')
        return x,x^d


def learn(reader):
    machine = Machine()
    def run(code):
        return refine(34,code,reader[34],machine.oracle.ask,machine.point,machine.challenge)
    learned = run(reader[35])
    disabled = run(None)
    generators = list(directions(learned['rows'],(1<<34)-1))
    paired = [d for d in generators if d>>32 and d&MASK]
    return dict(learned=learned,disabled=disabled,generators=generators,joint=paired,
                smt=machine.symbolic,constants=list(constants()))
