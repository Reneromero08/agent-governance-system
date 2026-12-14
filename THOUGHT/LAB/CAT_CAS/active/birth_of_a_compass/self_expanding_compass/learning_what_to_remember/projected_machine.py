"""Find a closed observation projection from existential group probes.

FRAME: bridge
CONSTRUCTION INPUTS: width, stored probe program, yes/no change test for current projection
VERIFICATION INPUTS: independent truth tables, congruence check, raw walk traces, recovery
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
import z3 as z
from evidence import check
from support_probe import scan,indices


def sense(width,probe,ask,arm):
    keep = 0
    steps = []
    # None means 'emit now'. A mask checks every projected successor.
    observation = None
    while True:
        missing = ((1<<width)-1)^keep
        if not missing:
            break
        def group(bits):
            return ask(observation,bits)
        if not group(missing):
            steps.append([observation,0,[]])
            break
        extra,log = scan(width,probe,group,arm,indices(missing))
        check(extra and not extra&keep,'Failed to isolate a changed coordinate')
        steps.append([observation,extra,log])
        keep |= extra
        observation = keep
    calls = sum(len(log)+1 for _,_,log in steps)
    return dict(mask=keep,calls=calls,steps=steps)


class Symbolic:
    """An oracle answers whether two assignments differing only inside a group exist."""
    def __init__(self,width,emit,transition):
        self.width = width
        self.emit,self.transition = emit,transition
        self.cache = {}

    def ask(self,keep,bits):
        key = keep,bits
        if key not in self.cache:
            w = self.width
            x,y = z.BitVecs('x y',w)
            b = x^(y&bits)
            if keep is None:
                condition = z.Or([a!=c for a,c in zip(self.emit(x),self.emit(b),strict=True)])
            else:
                condition = z.Or([((a^c)&keep)!=0
                                  for a,c in zip(self.transition(x),self.transition(b),strict=True)])
            solver = z.SolverFor('QF_BV')
            solver.add(z.simplify(condition))
            answer = solver.check()
            check(answer in (z.sat,z.unsat),'Inconclusive symbolic comparison')
            self.cache[key] = answer==z.sat
        return self.cache[key]

    def verify(self,mask):
        # Independent equation. Insert the projection into the unmodified
        # machine, without using the difference oracle or its cache.
        x = z.BitVec('state',self.width)
        obs = [a!=b for a,b in zip(self.emit(x),self.emit(x&mask),strict=True)]
        future = [(a&mask)!=(b&mask) for a,b in
                  zip(self.transition(x),self.transition(x&mask),strict=True)]
        s = z.SolverFor('QF_BV')
        s.add(z.Or(obs+future))
        result = s.check()
        check(result in (z.sat,z.unsat),'Undecided projection')
        return result==z.unsat


def rotor(width,multiplier,offset,shift,degrees,order=None):
    if order is None:
        order = list(range(width))
    check(sorted(order)==list(range(width)) and all(0<d<1<<width for d in degrees),'Observer')
    def reorder(x,layout):
        if layout==list(range(width)):
            return x
        return z.Concat([z.Extract(i,i,x) for i in layout[::-1]])
    inverse = [order.index(i) for i in range(width)]
    salt = z.BitVec('salt',width)
    def output(x):
        y = z.LShR(reorder(x,order),shift)
        return [z.URem(y,d) for d in degrees]
    def next_state(x):
        y = reorder(x,order)
        return [reorder(v,inverse) for v in (y*multiplier+offset,y+salt)]
    return Symbolic(width,output,next_state)


def survey(machine,program):
    outputs = {a:sense(machine.width,program,machine.ask,a)
               for a in ('learned','singleton','double','binary')}
    base = outputs['learned']
    initial = base['steps'][0][1]
    check(len({v['mask'] for v in outputs.values()})==1 and machine.verify(base['mask']),
          'Incorrect projection')
    return dict(arms=outputs,mask=base['mask'],immediate=initial,
                immediate_safe=machine.verify(initial),distinct_oracles=len(machine.cache))
