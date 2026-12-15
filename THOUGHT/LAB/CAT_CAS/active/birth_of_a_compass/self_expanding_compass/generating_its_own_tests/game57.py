"""A school in which the examiner must fool a specific buyer with the same evidence.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from dataclasses import dataclass,replace
from random import Random
from engine57 import expand
from union56 import expand as old
from induct56 import learn


@dataclass(frozen=True)
class World:
    d: int
    p: int
    tape: tuple
    prefix: tuple
    seed: int
    hits: int
    draws: int

    def sign(self,t):
        return self.tape[t%len(self.tape)]*self.p**((t//self.d)%2)


def reconstruct(records,level,spec,work):
    rng = Random(57251)
    bank,proofs = [],[]
    for idx,(events,visits) in enumerate(records):
        proposal = learn(events,level,work)
        if not proposal:
            continue
        d,p,_,_,*rest = proposal
        proofs.append([idx,*proposal])
        sign = [0]*d
        for t,x in events:
            sign[t%d] += x*p**((t//d)%2)
        base = [1 if x>0 else -1 if x<0 else rng.choice((-1,1)) for x in sign]
        work["base"] += len(events)*6+4*d
        for m,_ in spec:
            if d*m>639:
                continue
            # Plant a witnessed contradiction in an otherwise clean copy.
            # A favorable starting condition for a buyer, never fed to deployment.
            a = rng.randrange(640,640+d)
            b = a+d
            tape = base*m
            tape[b%len(tape)] *= -1
            prefix = tuple(sorted({a,b}|{t for t,x in events if t<=b}))
            bank.append(World(d,p,tuple(tape),prefix,rng.randrange(1<<30),len(events),visits))
            work["start"] += len(tape)+8+len(events)+len(prefix)*(2+len(prefix).bit_length())
    return bank,proofs


def play(world,inst,spec,work):
    w = world
    events = [(t,w.sign(t)) for t in w.prefix]
    if inst is None:
        buyer = old(events,w.d,w.p,spec,work)
    else:
        buyer = expand(events,w.d,w.p,inst,work)
    rng = Random(w.seed)
    purchases = len(events)
    for t in range(w.prefix[-1]+1,4095):
        audit = t>=4063
        if not buyer.alive:
            break
        work["time"] += 4
        # Common potential erasures indexed by date, independent of the buyer.
        ok = rng.randrange(w.draws)<w.hits
        if not audit and (purchases>=607 or buyer.locked or not buyer.query(t)):
            continue
        purchases += 1
        if ok:
            x = w.sign(t)
            events.append((t,x))
            buyer.add(t,x)
            if not audit and len(events)%32==0:
                buyer.forecast()
    forecast = buyer.forecast() if buyer.alive else None
    status = 0 if not forecast else (1 if all(x==w.sign(4096+i)
               for i,x in enumerate(forecast)) else -1)
    work["simulate"] += 7*len(events)+8*purchases+8*128
    work["synthetic_purchases"] += purchases
    return status,purchases,tuple(t for t,x in events)


def attack(world,seen,work):
    # Duplicate the strip if necessary. Flip an entire class only if
    # the buyer has never observed it and its future contains the class.
    for r in range(1,640//len(world.tape)+1):
        width = len(world.tape)*r
        if width>639:
            break
        paid = {t%width for t in seen}
        work["attack"] += 6+len(seen)*2
        for t in range(4096,4224):
            work["attack"] += 2
            if t%width in paid:
                continue
            tape = list(world.tape*r)
            tape[t%width] *= -1
            work["attack"] += width+14*len(seen)+16
            other = replace(world,tape=tuple(tape))
            if other.sign(t)==world.sign(t) or any(other.sign(q)!=world.sign(q) for q in seen):
                raise ValueError("unchanged transcript")
            return other,[r,t,width]
