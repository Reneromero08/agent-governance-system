"""Run an acquired local program on an arbitrary dictionary of sign changes.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from functools import lru_cache


def field(code,k):
    return (code>>(4*k))&15


def bitop(t,a,b,mask):
    # Parallel truth table on ordered pairs. No operation omitted.
    return mask & (0,~(a|b),~a&b,~a,a&~b,~b,a^b,~(a&b),
                   a&b,~(a^b),b,~a|b,a,a|~b,a|b,-1)[t]


def indices(x):
    while x:
        bit = x&-x
        yield bit.bit_length()-1
        x -= bit


class Book:
    def __init__(self,atoms,width,work):
        self.atoms = tuple(dict.fromkeys(atoms))
        self.all = (1<<len(self.atoms))-1
        self.post = [0]*width
        self.width = width
        self.words = (width+63)//64
        self.size = (len(self.atoms)+63)//64
        count = 0
        for i,x in enumerate(self.atoms):
            bit = 1<<i
            for j in indices(x):
                self.post[j] |= bit
                count += 1
        work["index"] += width+len(self.atoms)*(1+self.words)+count*(3+self.size+self.words)

    def solve(self,mask,target,y,depth,code,work,pack=False):
        u,h,b = (field(code,i) for i in range(3))
        if y&~mask:
            raise ValueError("unobserved demand")
        # Rotation of the branch table, e.g. a zero demand can
        # filter either sign or neither. Check both kinds of row.
        action = (b&3,b>>2)
        W,V = self.words,self.size
        @lru_cache(None)
        def step(demand,left):
            work["nodes"] += 1
            work["scan"] += W*3
            if not demand:
                return (0,(0,))
            if not left:
                return None
            allowed = self.all
            best = len(self.atoms)
            pile = []
            for value,group in enumerate((mask^demand,demand)):
                rule = action[value]
                if rule==3:
                    continue
                for j in indices(group):
                    options = self.post[j]
                    if rule==1:
                        options ^= self.all
                    elif not rule:
                        options = 0
                    work["scan"] += 4+W+2*V
                    if not options:
                        return None
                    num = options.bit_count()
                    if num<best:
                        best,allowed = num,options
                    if pack:
                        pile.append(options)
            if pack:
                taken = lb = 0
                for row in pile:
                    work["pack"] += 3*V
                    if not taken&row:
                        lb += 1
                        taken |= row
                        if lb>left:
                            return None
            lower = left+1
            proposals = set()
            for i in indices(allowed):
                x = self.atoms[i]
                nxt = bitop(u,demand,x,mask)
                work["branches"] += 1
                work["update"] += V+W*23+6
                ans = step(nxt,min(left,lower)-1)
                if ans is None:
                    continue
                count,masks = ans
                if count+1<lower:
                    lower = count+1
                    proposals.clear()
                if count+1==lower:
                    for predicted in masks:
                        proposals.add(bitop(h,predicted,x,target))
                        work["combine"] += W*23+2
            if not proposals:
                return None
            work["sort"] += len(proposals)*(W+len(proposals).bit_length())
            return lower,tuple(sorted(proposals))
        for limit in range(depth+1):
            out = step(y,limit)
            if out is not None:
                break
        step.cache_clear()
        return out


def summary(ans,requested):
    if ans is None:
        return None
    k,forecasts = ans
    return k,tuple(sorted({z&requested for z in forecasts}))


def common(ans):
    if ans is None or len(ans[1])!=1:
        return None
    return ans[1][0]


def offer(ans,goal,available,policy,work):
    # Four cells describe the obstructions: do the cheapest worlds
    # disagree on the goal, and do they disagree at the offered date?
    if not ans:
        return 0
    _,rows = ans
    one,allone = 0,available
    for z in rows:
        one |= z
        allone &= z
    split = (one^allone)&available
    dispute = bool((one^rows[0])&goal) or any((z^rows[0])&goal for z in rows)
    rule = policy>>(2*int(dispute))
    work["offer"] += (5*len(rows)+7)*max(1,(available.bit_length()+63)//64)
    return (split if rule&2 else 0)|((available^split) if rule&1 else 0)
