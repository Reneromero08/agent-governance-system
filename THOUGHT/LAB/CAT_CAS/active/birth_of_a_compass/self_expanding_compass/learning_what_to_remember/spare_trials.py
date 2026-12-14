"""Collect new switch tests with a cap and all prior programs frozen.

FRAME: bridge
CONSTRUCTION INPUTS: inherited challenge and observation model, shape of a query and a bit limit
VERIFICATION INPUTS: literal support enumeration and separately generated passive banks
CARRIER: catalytic_tape
REPRO: python -B run_spare.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to spend a short remaining query budget
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded residual inquiries in the noiseless overlap game
"""
from random import Random
from sys import argv
from evidence import seal,source,check
from bundle_machine import wiring,terminal
from bundle_rig import Rig
from short_budget import controller
from spare_cold import sixteen,SIXTEEN

METHODS = ('parent','single','learned','hand')


def tasks():
    for n in (16,32,64,128,256,512):
        for j,k in enumerate((1,2,3,3,3,4,7)):
            yield n,k,85511000+n*50+j


def create(task):
    n,k,seed = task
    rng = Random(seed+111)
    order = rng.sample(range(n),max(2,k)+1)
    return Rig(n,rng.choice((3,5,7)),rng.randrange(1,7),seed,
               order[-1] if k==1 else order[0],order[:-1],
               rng.choice(('sum','square','max')))


def play(world,seed,cap,reader,method):
    wire = wiring(reader[:-3])
    model,stop,edit = reader[-3:]
    submit,receipt = terminal(world,wire,cap,seed)
    trace = []
    def issue(xs,op):
        z = submit(xs,op)
        trace.append([sorted(xs),z])
        return z
    if method=='hand':
        # Explicit control with the same positive residual group and
        # a different deterministic omission order, starting at zero.
        from reconsider_stop import search
        replay = search(world.n,cap,model,stop[:2]+[0],issue)
        answer = replay['answer']
        if answer is None and replay['passes'] and replay['passes'][0].get('reading')==1:
            prefix = replay['passes'][0]
            options = prefix['probe']
            spare = cap-len(trace)
            if len(options)==1:
                answer = sorted(prefix['choice']+options)
            elif len(options)<=spare:
                answer = sorted(prefix['choice']+[x for x in options if issue({x},model[:2])])
            else:
                for x in options[:spare]:
                    if issue(set(options)-{x},model[:2])==0:
                        answer = sorted(prefix['choice']+[x])
                        break
    else:
        answer = controller(world.n,cap,model,stop,edit,issue,method)
    account = receipt()
    check(len(trace)==account['tape']['issued']<=cap,'Wrong spending')
    return dict(trace=trace,answer=answer,accounts={'original':account})


def main(mode):
    _,reader = sixteen()
    rows = []
    for task in tasks():
        n,k,seed = task
        world = create(task)
        cap = 2*(n-1).bit_length()+1
        arms = {name:play(world,seed,cap,reader,name) for name in METHODS}
        rows.append(dict(task=task,world=world.stamp,arms=arms,cap=cap))
        if len(rows)%7==0:
            print(n,len(rows),flush=True)
    seal('spare_choices.holo',mode,dict(rows=rows,reader=SIXTEEN,
              source=source('short_budget.py','spare_trials.py','SPARE_PLAN.md',
                            'reconsider_stop.py','bundle_rig.py','bundle_search.py')))


if __name__=='__main__':
    main(argv[1])
