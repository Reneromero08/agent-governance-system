"""Paired graph trials for joint sampler symmetries at four neighbors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B phase_six.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover equivalent encodings of the island sampler from failed merges
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a pinned software sampler with four choices, synthetic graph families and a supplied rotation
"""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import subprocess
import sys
from evidence import seal,source,check,digest
from hop_bits import PACK,MASK,external,factories,initial
from phase_machine import SIX,PIN,constants


def audit(data):
    # Independent reference. Addition in the observed window commutes
    # with every salt. Check the draw and the explicit inverse as well.
    import z3 as z
    a,c,k = constants()
    word,salt = z.BitVecs('word salt',32)
    f = z.BitVec('rotation',32)
    mask = (4<<k)-1
    def equiv(x,p,y,q):
        def key(w,h):
            return (w+(h<<k))&mask
        return z.And(*(key(op(x),p)==key(op(y),q) for op in (
            lambda u:u, lambda u:u+salt, lambda u:u*a+c, lambda u:u*4276115653+634785765)))
    def universal(law):
        s = z.SolverFor('QF_BV')
        s.add(z.Not(law))
        result = s.check()
        check(result in (z.sat,z.unsat),'Undecided')
        return result==z.unsat
    for d in data['generators']:
        check(universal(equiv(word,f,word^(d&MASK),f^(d>>32))),'Invalid translation')
    check(universal(equiv(word,f,word+(1<<k),f-1)),'Quarter turn')
    check(not universal(equiv(word,f,word^(1<<k),f^1)),'Undetected carry')
    # Every nonzero low-window difference can be observed by some salt.
    # For equal upper labels translate the larger residue to the next port.
    x,y = z.BitVecs('x y',32)
    step = 1<<k
    u,v = x&mask,y&mask
    offset = step-(z.If(z.UGT(u,v),u,v)&(step-1))
    def port(w):
        return z.LShR(w,k)&3
    check(universal(z.Implies(u!=v,z.Or(port(x)!=port(y),
                                            port(x+offset)!=port(y+offset)))),'Incomplete key')
    return dict(states=1<<(k+2),verified=len(data['generators']),solver=z.get_version_string())


def trial(h,env,g,word,turn,cap=2500000):
    n,adj,radj,edges,s,t = g
    trace = sha256()
    class Calls(h.GraphView):
        def out_neighbor(self,u,i):
            trace.update(PACK(0,u,i))
            return super().out_neighbor(u,i)

        def in_neighbor(self,u,i):
            trace.update(PACK(1,u,i))
            return super().in_neighbor(u,i)
    registers = []
    class Observed(env['raw']):
        def __init__(self,tape):
            super().__init__(tape)
            registers.append(self)
            self.first = digest(tape)

        def draw(self):
            raw = super().draw()
            return (raw+(turn<<16))&MASK
    env['_CatalyticLCG'] = Observed
    meter,counter = h.SpaceMeter(),h.StepCounter(max_ops=cap)
    view = Calls(n,adj,radj,edges,counter)
    try:
        value = env['solve_stconn'](view,s,t,meter,counter,tape_init=word)
    except h.OpBudgetExceeded:
        value = None
    # No unwind, register fixup or free on the audit side.
    meter.assert_balanced()
    register, = registers
    check(register.total_draws==register.total_reversals and register.word==word and
          register.first==digest(register.tape)==digest(word.to_bytes(4,'little')),
          'Unrestored loan')
    return dict(value=value,ops=counter.ops,calls=trace.hexdigest(),draws=register.total_draws,
                peak=meter.peak_total_bits,restored=register.first)


def panel(size,positive,d):
    constants()
    h,_ = external()
    chain,_ = factories(h)
    env = dict(__name__='compass_phase',__file__=str(SIX))
    exec(compile(SIX.read_text(),str(SIX),'exec'),env)
    env['raw'] = env['_CatalyticLCG']
    tests = []
    if size==1200 and positive:
        tiny = chain(20,16,True,28774)
        for cap in (1,500,1000,5000,25000):
            tests.append(trial(h,env,tiny,3735928559,0,cap))
        check(any(t['value'] is None and t['draws'] for t in tests),'Missed interruption')
    trials = []
    for i in range(8):
        seed = int.from_bytes(sha256(('new-phase-six-%d-%d'%(size,i)).encode()).digest()[:8],'big')
        g = chain(size,10,positive,seed)
        check(all(len(v)==4 for both in g[1:3] for v in both),'Not four neighbors')
        x = initial(g[0])
        turns = dict(base=(x,0),word=(x^(d&MASK),0),frame=(x,d>>32),
                     both=(x^(d&MASK),d>>32),direct=((x+65536)&MASK,3))
        arms = {name:trial(h,env,g,*pair) for name,pair in turns.items()}
        check(h.oracle_bfs_reachable(g[1],*g[-2:])==positive,'Wrong graph truth')
        def signature(name):
            return [v for k,v in arms[name].items() if k!='restored']
        check(signature('base')==signature('both')==signature('direct') and
              signature('word')==signature('frame'),'Compensation failed')
        trials.append(dict(i=i,truth=positive,size=size,seed=seed,turns=turns,arms=arms))
        print(size,positive,i,[(a['value'],a['ops']) for key,a in arms.items()
                                if key in ('base','word')],file=sys.stderr,flush=True)
    return dict(trials=trials,interruptions=tests)


def counts(rows,arm):
    def count(pos,ans):
        return sum(row['truth']==pos and row['arms'][arm]['value'] is ans for row in rows)
    return dict(yes=count(True,True),miss=count(True,False),fp=count(False,True),
                no=count(False,False),poscap=count(True,None),negcap=count(False,None),
                calls=sum(r['arms'][arm]['ops'] for r in rows))


def main(mode):
    from joint_cold import latest,MODEL
    from phase_machine import learn
    _,reader = latest()
    data = learn(reader)
    checks = audit(data)
    joint = data['joint']
    delta = joint[0] if joint else (2<<32)|(2<<16)
    print('ranks',len(data['disabled']['rows']),len(data['learned']['rows']),
          'joint shifts',list(map(hex,joint)),checks,flush=True)
    def launch(cfg):
        n,truth = cfg
        result = subprocess.run([sys.executable,'-B',__file__,'panel',str(n),str(truth),str(delta)],
                                stdout=subprocess.PIPE,check=True,text=True)
        return json.loads(result.stdout)
    configs = [(n,pos) for n in (1200,1400) for pos in (1,0)]
    with ThreadPoolExecutor(max_workers=len(configs)) as pool:
        panels = list(pool.map(launch,configs))
    totals = {}
    for n in (1200,1400):
        rows = [r for group in panels for r in group['trials'] if r['size']==n]
        totals[n] = {name:counts(rows,name) for name in rows[0]['arms']}
        totals[n]['different'] = sum(r['arms']['base']['calls']!=r['arms']['word']['calls'] for r in rows)
        print(n,totals[n],flush=True)
    seal('phase_six.holo',mode,dict(model=MODEL,owner=PIN,relation=data,audit=checks,panels=panels,
         totals=totals,inputs=source('phase_six.py','phase_machine.py','PHASE_SIX_PLAN.md',
                'joint_cold.py','joint_changes.py','hop_bits.py','island_check.py',
                'projected_machine.py','support_probe.py')))


if __name__=='__main__':
    check(not sys.flags.optimize,'Need assertions')
    if sys.argv[1]=='panel':
        print(json.dumps(panel(int(sys.argv[2]),bool(int(sys.argv[3])),int(sys.argv[4]))))
    else:
        main(sys.argv[1])
