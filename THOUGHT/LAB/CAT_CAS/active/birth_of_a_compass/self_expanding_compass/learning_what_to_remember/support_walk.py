"""In-memory adapter of the frozen solver. Undo outstanding draws on a cap exit.

FRAME: bridge
CONSTRUCTION INPUTS: active coordinate mask, public seed proposals, pinned solver and oracle
VERIFICATION INPUTS: completed/cap classification, directed trace, restoration and exact distances
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
from hashlib import sha256
from random import Random
from evidence import check,digest
from hop_bits import FIVE,OWNERS,PACK,MASK,initial


class Register:
    def __init__(self,tape,keep):
        check(keep and keep&(keep+1)==0,'Need a certified low-bit projection')
        self.keep = keep
        self.data = tape
        self.before = sha256(tape).digest()
        self.loans = self.total_draws = self.total_reversals = 0
        self.busy = None
        self.count = 0

    def change(self,a,b):
        word = int.from_bytes(self.data,'little')
        new = ((a*word+b)&self.keep)|(word&~self.keep)
        self.data[:] = new.to_bytes(4,'little')
        return new&self.keep

    def begin(self,salt):
        check(self.busy is None,'Nested stream')
        self.busy = salt&self.keep
        self.loans += 1
        self.change(1,self.busy)
        return self.busy

    def draw(self):
        self.count += 1
        self.total_draws += 1
        return self.change(1664525,1013904223)

    def end(self,salt,draws):
        check((salt,draws)==(self.busy,self.count),'Out-of-order stream')
        for _ in range(draws):
            self.change(4276115653,634785765)
        self.total_reversals += draws
        self.change(1,-salt)
        self.busy = None
        self.count = 0

    def flush_to_tape(self):
        check(self.busy is None and self.total_draws==self.total_reversals and
              sha256(self.data).digest()==self.before,'Register drift')

    def close(self):
        pending = self.count
        if self.busy is not None:
            self.end(self.busy,pending)
        self.flush_to_tape()
        return [self.loans,self.total_draws,self.total_reversals,pending]


def candidate(keep):
    check(digest(FIVE.read_bytes())==OWNERS[FIVE],'Changed candidate')
    code = FIVE.read_text()
    env = dict(__name__='support_walk_control',__file__=str(FIVE))
    if keep is not None:
        # Keep the observation, decision and budget code intact.
        check(code.count('(32, catalytic=True)')==2,'Changed meter')
        code = code.replace('(32, catalytic=True)','(%d, catalytic=True)'%keep.bit_count())
    exec(compile(code,str(FIVE),'exec'),env)
    return env


def walk(h,env,g,word,keep,limit=2500000):
    n,adj,radj,edges,s,t = g
    trace = sha256()
    class Trace(h.GraphView):
        def out_neighbor(self,u,idx):
            trace.update(PACK(0,u,idx))
            return super().out_neighbor(u,idx)

        def in_neighbor(self,u,idx):
            trace.update(PACK(1,u,idx))
            return super().in_neighbor(u,idx)
    loans = []
    def opened(tape):
        register = Register(tape,keep)
        loans.append(register)
        return register
    if keep is not None:
        env['_CatalyticLCG'] = opened
    counter,meter = h.StepCounter(max_ops=limit),h.SpaceMeter()
    view = Trace(n,adj,radj,edges,counter)
    cap,receipt = False,None
    try:
        out = env['solve_stconn'](view,s,t,meter,counter,tape_init=word)
    except h.OpBudgetExceeded:
        out,cap = None,True
    finally:
        if keep is not None:
            register, = loans
            receipt = register.close()
            if cap:
                # Only the two top-level pools are reserved by this candidate.
                check(meter.live_cat_bits==keep.bit_count() and
                      meter.live_clean_bits+meter.live_cat_bits==meter.peak_total_bits,
                      'Unrecognized outstanding reservation')
                meter.free_reg(keep.bit_count(),catalytic=True)
                meter.free_reg(meter.live_clean_bits)
            meter.assert_balanced()
        elif not cap:
            meter.assert_balanced()
    return [out,counter.ops,trace.hexdigest(),receipt]


def controls(h,g,keep):
    register = Register(bytearray(b'WIDE'),keep)
    register.begin(215)
    for _ in range(17):
        register.draw()
    check(sha256(register.data).digest()!=register.before,'Invisible disturbance')
    try:
        register.flush_to_tape()
    except ValueError:
        pass
    else:
        raise ValueError('Undetected missing reversal')
    register.close()
    env = candidate(keep)
    tests = [walk(h,env,g,initial(g[0]),keep,b) for b in (5,47,333,512,1370,3001,6002,13230)]
    check(all(v[0] is None and v[3][1]==v[3][2] for v in tests) and
          any(v[3][3] for v in tests),'No mid-draw interruption')
    return tests


def choices(n,i,keep):
    # Same public permutation for both local mutation policies.
    rng = Random('compass-visible-words-v1-%d-%d'%(n,i))
    order = list(range(32))
    rng.shuffle(order)
    base = initial(n)
    blind = order[0]
    informed = next(j for j in order if keep>>j&1)
    return dict(single=base^(1<<blind),projected=base^(1<<informed),
                uniform=rng.getrandbits(32),previous=0x243F6A88)
