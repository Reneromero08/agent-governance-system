"""Expose only paid answers to the controller and replay actual follow-ups.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_horizon.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to change how the next probe is chosen
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary set queries with a supplied two-error envelope
"""
from itertools import product
from random import Random
from sys import path
from evidence import digest,ident,check
from match_extra import OWNER,FOREIGN,PIN
from bundle_machine import terminal
from sensor_program import indices,mask
from unlabeled_meter import bit
from continue_reading import live,move,start,Follow
from horizon_logic import select,Forecast,unique


def load_outside():
    for stem,pin in [('compass_reader16_cold_handoff',PIN),
                     ('compass_reader23_extra_question_upgrade',OWNER)]:
        check(digest((FOREIGN/(stem+'.py')).read_bytes())==pin,'Outside code drift')
    path.insert(0,str(FOREIGN))
    import compass_reader16_cold_handoff as owner
    import compass_reader23_extra_question_upgrade as neon
    check(all(module.__file__==str(FOREIGN/(module.__name__+'.py'))
              for module in (owner,neon)),'Module collision')
    return owner,neon


def fixtures(owner,n):
    for i,(d,f,t,r) in enumerate(product(range(2),range(3),range(4),range(4))):
        seed = 93500000+n*1000+i
        rng = Random(seed)
        active = sorted(rng.sample(range(n),(1,2,2,3)[r]))
        family = ('xor_syndrome','mod_weighted_poly','nonlinear_threshold')[f]
        mode = ('independent_causal','twin_coupled')[d]
        bank = owner.IndependentSwitchBank(n,active,family,seed,mode=mode)
        flips = ([],[rng.randrange(5)],sorted(rng.sample(range(5),2)),
                 sorted(rng.sample(range(n+11),2)))[t]
        yield bank,seed,d,t,flips


def device(reader,wire,bank,seed,d,flips):
    send,finish = terminal(bank,wire,bank.n+11,seed)
    log = []
    def ask(q):
        z = send(set(indices(q)),reader[14][:2])^int(len(log) in flips)
        log.append((q,z))
        return z
    def bill():
        invoice = finish()
        truth = mask(bank.true_intervene())
        check(invoice['tape']['issued']==len(log) and len(log)==len(dict(log))
              and truth==mask(bank.active) and invoice['tape']['pre']==invoice['tape']['post']
              and all(bit(truth,q,d)^int(j in flips)==z for j,(q,z) in enumerate(log)),
              'Bad raw response, inversion or tape')
        return truth,tuple(log),ident(invoice),invoice['cells']
    return ask,bill


def inputs(m,log):
    return start(m,log),m.allq^sum(1<<q for q,_ in log)


def online(m,rule,prefix,k,ask):
    # No preview of either plan or access to the grader.
    state,left = inputs(m,prefix)
    driver = Forecast(m)
    initial = select(rule,m,state,k)
    while k and not unique(live(state)):
        code = select(rule,m,state,k) if rule[2] else initial
        q = driver.query(state,left,k,code)
        state = move(m,state,q,ask(q))
        left ^= 1<<q
        k -= 1
    return unique(live(state)) or 0,driver.work


def baseline(reader,m,arm,prefix,k,ask):
    # Original independent implementation of the two component strategies.
    policy = Follow(m,reader,arm)
    state = start(m,prefix)
    used = set(dict(prefix))
    while k and not unique(live(state)):
        q = policy.ask(state,used,k)
        state = move(m,state,q,ask(q))
        used.add(q)
        k -= 1
    return unique(live(state)) or 0,[policy.nodes,policy.candidates,policy.scored]


def sample_tree(neon,n,prefix,k):
    # Same prefix seeding as the matched control. Restore the PRNG state
    # before each sibling so the sampler only depends on its own path.
    rng = Random(2026121413+int(ident(prefix)[:16],16))
    def visit(history,h):
        answer,rivals = neon.solve_and_sample_rivals(n,history,2)
        if answer or not h or not rivals:
            return answer or 0
        q = neon.choose_separating_query(n,set(dict(history)),rivals,rng)
        snapshot = rng.getstate()
        children = []
        for z in (0,1):
            rng.setstate(snapshot)
            children.append(visit(history+((q,z),),h-1))
        return [q,*children]
    return visit(prefix,k)


def replay(tree,ask):
    while isinstance(tree,list):
        tree = tree[1+ask(tree[0])]
    return tree
