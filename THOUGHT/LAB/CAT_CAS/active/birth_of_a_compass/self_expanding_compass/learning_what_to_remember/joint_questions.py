"""Generate distinct legal masks for the same required split, without searching the mask cube.

FRAME: bridge
CONSTRUCTION INPUTS: public possibilities, recovered sensor model, target mask and probe instructions
VERIFICATION INPUTS: independent sensor implementation, cross-distance, all hidden choices and corruptions
CARRIER: catalytic_tape
REPRO: python -B run_joint_moves.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, revise a coordinate model with experimentally invisible joint changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary observation systems, supplied group oracle and linear projection language
"""
from random import Random
from evidence import check
from build_query import response
from joint_changes import directions,pivot,refine,eliminate


class Public:
    """Exact shift tests for the supplied four sensor types. No hidden choice here."""
    def __init__(self,reader,n,bank):
        self.reader,self.bank,self.n = reader,bank,n
        self.mask = (1<<n)-1
        self.union = 0
        for s,_ in bank:
            self.union |= s
        self.cache = {}
        self.calls = 0

    def column(self,q):
        self.calls += 1
        if q not in self.cache:
            self.cache[q] = sum(response(self.reader,s,d,q)<<j for j,(s,d) in enumerate(self.bank))
        return self.cache[q]

    def group(self,keep,subset):
        # The transition is identity. For each sensor, changing any
        # participating bit affects its output on some assignment.
        return (self.union if keep is None else keep)&subset

    def point(self,rows,x):
        return self.column(x)

    def challenge(self,rows,move):
        # Return a concrete separating input pair or prove invariance
        # per sensor. Skip a disjoint change. At exactly two hits a
        # third untouched member witnesses the exactly-one violation.
        for s,rule in self.bank:
            f = s&move
            if not f:
                continue
            if rule==0:
                x = self.mask
            elif rule==1:
                x = 0
            elif rule==2:
                if f.bit_count()%2==0:
                    continue
                x = 0
            elif f.bit_count()==1:
                x = 0
            elif f.bit_count()==2:
                if s==f:
                    continue
                x = pivot(s&~f)
            else:
                x = pivot(f)
            check(self.column(x)!=self.column(x^move),'False witness')
            return x,x^move
        return None


def copies(n,rows,target):
    # Four more required. Two forbidden endpoints can consume at most
    # two ranks in the generated family. Do not enumerate the family.
    generators = list(directions(rows,(1<<n)-1))
    plan = [target]
    for code in range(1,min(7,1<<len(generators))):
        value = target
        for i,d in enumerate(generators[:code.bit_length()]):
            if code>>i&1:
                value ^= d
        if value and value!=(1<<n)-1:
            plan.append(value)
        if len(plan)==5:
            break
    return plan


def algebra(bank):
    # Strong public-formula baseline. Constrain all nonlinear inputs
    # individually, and each parity by its single generating row.
    rows = ()
    for s,d in bank:
        equations = ([s] if d==2 or (d==3 and s.bit_count()==2) else
                     [1<<j for j in range(s.bit_length()) if s>>j&1])
        for z in equations:
            for r in rows:
                if z&pivot(r):
                    z ^= r
            if z:
                rows = eliminate(rows,z)
    return rows


def propose(reader,n,bank,target,seed):
    data = Public(reader,n,bank)
    found = refine(n,reader[35],reader[34],data.group,data.point,data.challenge)
    calls = found['bill'][0]+found['bill'][1]+found['support']['calls']
    charged,distinct = data.calls,len(data.cache)
    control = Public(reader,n,bank)
    simple = refine(n,None,reader[34],control.group,control.point,control.challenge,False)
    direct = algebra(bank)
    lists = dict(learned=copies(n,found['rows'],target),coordinates=copies(n,simple['rows'],target),
                 direct=copies(n,direct,target))
    random = Random(seed+14253)
    # Distinct draws without replacement for both random controls.
    # Draw around excluded ranks even when n exceeds platform word size.
    y = data.column(target)
    goal = {y,y^((1<<len(bank))-1)}
    blocked = [target]
    remap = {}
    lists['sample'] = [target]
    budget = 1
    while budget<calls and len(blocked)<data.mask-1:
        # Sparse Fisher-Yates over ranks 1 through full minus two.
        last = data.mask-1-len(blocked)
        index = random.randrange(1,last+1)
        rank = remap.get(index,index)
        remap[index] = remap.get(last,last)
        q = rank+int(rank>=target)
        blocked.append(q)
        budget += 1
        if data.column(q) in goal:
            lists['sample'].append(q)
        if len(blocked)==5:
            lists['random'] = list(blocked)
        if len(lists['sample'])==5:
            break
    check('random' in lists,'Insufficient control budget')
    return dict(model=found,control=simple['rows'],direct=list(direct),lists=lists,
                logical=calls,points=charged,unique=distinct,sample=budget)
