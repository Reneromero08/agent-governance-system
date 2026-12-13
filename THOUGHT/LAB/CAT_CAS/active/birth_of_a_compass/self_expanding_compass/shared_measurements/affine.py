"""Compile reusable affine families before any mask restrictions are selected.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
from random import Random
import sys

from share_base import (FAMILIES,SOLUTIONS,check,cli,ident,load,pack,save,seal)
from fibers import batch,outcomes,parity
from fit_share import CLAUSES,baseline,recover,transmit,types


def compile_family(world,program,policy):
    fibers = world["fibers"]
    plain = baseline(len(fibers),policy)[0]
    systems = []
    if plain is None:
        for k in program:
            system = []
            for item,(center,generators) in zip(CLAUSES[k],fibers,strict=True):
                if item==-1:
                    continue
                system.append((center<<1)|item)
                system.extend(x<<1 for x in generators)
            check(any(v&1 for v in system),"All-zero member")
            systems.append(system)
    return dict(device=ident(world),width=world["width"], stop=plain, systems=systems)


def freeze(write,pin):
    reader,program,policy = recover(pin)
    check(reader["retained"],"No promoted rule")
    families = [compile_family(world,program,policy) for kind,world in batch()]
    data = dict(parent=pin,program=ident(program),families=families)
    print(len(families),"systems",sum(len(f["systems"]) for f in families),flush=True)
    save("families.holo",seal(FAMILIES,data),write)


def reduce_system(rows):
    # Store the RHS in bit zero and maintain an XOR expression for each pivot.
    basis,cost = {},0
    for i,entry in enumerate(rows):
        x,source = entry,1<<i
        while x>1:
            k = x.bit_length()-1
            if k not in basis:
                basis[k] = x,source
                break
            row,bits = basis[k]
            x ^= row
            source ^= bits
            cost += 1
        if x==1:
            return None,source,cost
    mask = 0
    for k in sorted(basis):
        row = basis[k][0]
        if parity(row>>1,mask) != row&1:
            mask |= 1<<(k-1)
        cost += 1
    return mask,None,cost


def requests(pin,index,width):
    r = Random(ident([pin,index,"restriction"]))
    for n in (0,2,4,width):
        fixed = r.sample(range(width),n)
        pins = [(2<<i)|(r.randrange(2) if n<width else 0) for i in fixed]
        while True:
            guess = r.getrandbits(width)
            for instruction in pins:
                bit = instruction>>1
                if instruction&1:
                    guess |= bit
                else:
                    guess &= ~bit
            if guess or n==width:
                break
        yield pins,guess


def select(world,family,pins):
    if family["stop"] is not None:
        return dict(mask=0,code=[family["stop"]]*2,proofs=[],cost=0)
    proofs,cost = [],0
    for system in family["systems"]:
        mask,proof,actions = reduce_system(system+pins)
        cost += actions
        if mask is not None:
            columns = types([set(outcomes(mask,fiber)) for fiber in world["fibers"]])
            code = transmit(columns)[0]
            check(mask and code is not None, "False instrument")
            return dict(mask=mask,code=code,proofs=proofs,cost=cost)
        proofs.append(proof)
    return dict(mask=None,code=None,proofs=proofs,cost=cost)


def singles(family):
    # For each fixed mask, retain the first violated equation in each
    # alternative. A missing violation is a witness of membership.
    return [[next((i for i,row in enumerate(system) if ((row>>(j+1)) ^ row)&1), -1)
             for system in family["systems"]] for j in range(family["width"])]


def answer(write,pin):
    sealed = load("families.holo",FAMILIES,pin)
    _,program,policy = recover(sealed["parent"])
    results = []
    for i,((kind,w),f) in enumerate(zip(batch(),sealed["families"],strict=True)):
        check(f==compile_family(w,program,policy),"Family substitution")
        replies = [select(w,f,pins) for pins,_ in requests(pin,i,w["width"])]
        results.append(dict(replies=replies,singles=singles(f)))
    packet = dict(parent=pin,answers=results)
    save("instruments.holo",seal(SOLUTIONS,packet),write)


if __name__=="__main__":
    check(len(sys.argv)==4 and sys.argv[1] in ("freeze","answer"), "Use phase, mode and pin")
    action = sys.argv.pop(1)
    (freeze if action=="freeze" else answer)(*cli(1))
