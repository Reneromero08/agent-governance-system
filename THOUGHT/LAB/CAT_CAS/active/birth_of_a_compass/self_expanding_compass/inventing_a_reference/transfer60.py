"""Blinded new layouts, distinct measurement families, and a local derivative trap.

FRAME: bridge
CONSTRUCTION INPUTS: an anonymous response matrix, public past programs, self-generated rivals and paid signs
VERIFICATION INPUTS: escrowed coordinates, independent instruments, sealed fresh grades and controls
CARRIER: catalytic_tape
REPRO: python -B run60.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover transformations and references for unobserved changes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: local derivatives, exact synthetic calibration and finite signed clocks
"""
from random import Random
import sys
import numpy as np
from collections import Counter
from source60 import HERE,require,pin,fetch,seal
from backend60 import (parent,reopen,readouts,design,write,read,point,torch,mask,
                       vector,w,m)
from anonymous60 import generators,instrument,measure
from run60 import READER,files


def neural():
    # Inputs for inference contain only permuted reals and derivatives.
    # Geometry names re-enter after the inferred groups have been frozen.
    from gauge59 import gauges,columns
    wr,old = parent()
    ids = wr["addresses"]
    rng = Random(60601030)
    net = reopen(wr["weights"])
    orig = readouts(net,old,ids)
    stats = Counter()
    worst = 0.
    cases = []
    for trial in range(4):
        seed = 60601030+trial
        x,perm,prompts,groups,rank,ops,J,K = design(net,old,ids,seed)
        require(len(ops)==len(groups)==8 and rank==len(orig),"discovery")
        expected = {frozenset(np.flatnonzero(c.flatten().numpy())) for c in gauges(columns(net))}
        inferred = {frozenset(perm[g["sites"]]) for g in groups}
        require(inferred==expected,"withheld support")
        # A scale symmetry may involve more than two columns. Check
        # the tempting shortcut of finding parallel columns directly.
        A = J*x
        Q = A/np.linalg.norm(A,axis=0)
        correlations = abs(Q.T@Q)
        np.fill_diagonal(correlations,0)
        stats["parallel"] += int((correlations>1-1.e-9).sum()//2)
        # A fresh reference row for every proposed device.
        touched = 0
        trial_data = []
        for j in range(len(ops)):
            i,c,v = ops[j]["device"]
            require(v==0,"probe")
            touched += int(perm[rng.randrange(len(perm))] in set().union(*expected))
            trial_data.append([i,int(perm[c]),v])
        stats.update(layouts=1,individual_random_hits=touched)
        cases.append(trial_data)
        test = w.random_phasors(64,32,seed+19999)
        with torch.no_grad():
            ref = w.observe_wide_view(net,test)
        for j in range(32):
            # A balanced sweep followed by held-out combinations.
            message = [(j+t*3)%16 if j<16 else rng.randrange(16) for t in range(8)]
            write(net,perm,point(x,groups,message))
            image = net.export()
            cold = reopen(image)
            result,error = read(image,perm,prompts,ops)
            wrong = read(image,perm,prompts,ops,commute=True)[0]
            mirror = read(image,perm,prompts,ops,reverse=True)[0]
            worst = max(error,worst)
            stats.update(words=1,exact=int(result==message),commuting=int(wrong==message),
                         mirror=int(mirror==message),checks=len(orig),novel=len(test))
            require(torch.equal(orig,readouts(cold,old,ids)),"retention")
            with torch.no_grad():
                require(torch.equal(ref,w.observe_wide_view(cold,test)),"transfer output")
            # Verify the candidate inverse using actual decoded values.
            u = vector(cold)[mask(cold)].numpy()[perm]
            write(net,perm,point(u,groups,result,True))
            require(net.export()==wr["weights"] and cold.export()==image,"rollback")
    return dict(stats=stats,maximum=worst.hex(),cases=cases)


def validate(sensor,old,new):
    return np.array_equal(sensor(old),sensor(new))


def synthetic():
    # Additive sensor differences, multiplicative products, and
    # observed distractors in mixed coordinates. A derivative alone
    # cannot certify finite invisibility. All group labels stay here.
    gen = np.random.default_rng(6067231)
    counts = Counter()
    worst = 0.
    for trial in range(128):
        n = int(gen.integers(1,13))
        kinds = gen.integers(0,2,size=n)
        x = gen.choice([-1.,1.],size=3*n)*gen.choice([.25,.5,1.,2.],size=3*n)
        # Avoid a tie between the shift and scale templates.
        for j in range(n):
            x[n+j] = 2*x[j]
        perm = gen.permutation(len(x))
        mix = gen.normal(size=(2*n,2*n))
        def observe(z):
            a,b,c = np.split(z,3)
            return mix@np.concatenate([np.where(kinds,a*b,a-b),c])
        gradient = np.zeros((2*n,3*n))
        for i in range(n):
            gradient[i,i] = x[n+i] if kinds[i] else 1.
            gradient[i,n+i] = x[i] if kinds[i] else -1.
            gradient[n+i,2*n+i] = 1.
        J = (mix@gradient)[:,perm]
        groups,rank = generators(x[perm],J)
        ops = instrument(x[perm],J,groups)
        require(rank==2*n and len(groups)==len(ops)==n,"synthetic rank")
        z = gen.integers(0,16,size=n).tolist()
        y = point(x[perm],groups,z)
        inv = np.argsort(perm)
        require(validate(observe,x,y[inv]),"invariance")
        def oracle(i,j,v,e):
            u = y.copy()
            u[j] += e*u[j]**v
            return observe(u[inv])[i]
        result,err = measure(ops,oracle)
        worst = max(worst,err)
        require(result==z and np.array_equal(x,point(y,groups,result,True)[inv]),"decoding")
        counts.update(trials=1,groups=n,products=int(sum(kinds)),translations=n-int(sum(kinds)))
        # A second sensor has exactly the same Jacobian at the origin
        # of the test and a quadratic penalty on any motion.
        moved = point(x[perm],groups,[11]*n)[inv]
        def curved(v):
            return observe(v)+(v-x)@(v-x)
        require(validate(observe,x,moved) and not validate(curved,x,moved),"curvature")
        counts["rejected"] += 1
    return dict(stats=counts,maximum=worst.hex())


def run(mode):
    _,tag = fetch("reader60")
    require(tag==READER,"reader")
    other = synthetic()
    print("independent",other,flush=True)
    physical = neural()
    print("physical",physical["stats"],float.fromhex(physical["maximum"]),flush=True)
    seal("transfer60",dict(reader=tag,inputs=files(),physical=physical,other=other,
         check=pin(HERE.parent/"learning_to_question_agreement"/"gauge59.py")),mode)


if __name__=="__main__":
    run(sys.argv[1])
