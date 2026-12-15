"""Learn a coarse code from the full interval predictions and replay erasures.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify270.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 certify a nonempty wave family and recover an invariant after erasure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four existing odd Picard seed windows, no spectral search
OFF-FRAME: mathematical calibration of partial measurements on a Dirichlet billiard
"""
from itertools import product
from grade254 import load
from peel227 import need,mode,save,encoded,digest

TARGETS=("mode10","mode13")
LIMIT=1200


def sign(box):
    lo,hi=box
    need(lo<=hi,"Reversed interval")
    return 1 if lo>0 else -1 if hi<0 else 0


def absolute(box):
    a,b=box
    need(sign(box)!=0,"Undecided sign")
    return sorted((abs(a),abs(b)))


def question(rows):
    # The public encoder gets only possible log differences. No hidden
    # modes, truth labels, midpoint estimates or eigenparameters enter.
    minus,plus=[],[]
    for interval in rows:
        (plus if sign(interval)>0 else minus).append(absolute(interval))
    groups=[sorted(g) for g in (minus,plus)]
    need([len(g) for g in groups]==[2,2],"Unbalanced signs")
    small=max(g[0][1] for g in groups)
    large=min(g[1][0] for g in groups)
    need(small<large,"No shared split")
    return (small+large)//2


def code(interval,cut):
    a,b=interval
    need(sign(interval)!=0,"No orientation")
    lo,hi=absolute(interval)
    need(hi<cut or lo>cut,"Ambiguous size")
    return int(a>0)*2+int(lo>cut)


def report(rows,indices):
    out={}
    for t in TARGETS:
        bounds=[rows[i][t] for i in indices]
        options=sorted({sign(q) for q in bounds})
        need(0 not in options,"Unresolved target sign")
        out[t]=dict(signs=options,interval=[min(x for x,y in bounds),max(y for x,y in bounds)])
    return dict(windows=indices,answers=out)


def reader(rows,codes,known):
    choices={}
    for i,k in enumerate(codes):
        choices.setdefault(k&known,[]).append(i)
    return {str(k):report(rows,v) for k,v in choices.items()}


def tape(x,y,cut):
    # Subtraction, observation and restoration in the same borrowed words.
    b=bytearray(x.to_bytes(8,"little",signed=True)+y.to_bytes(8,"little",signed=True))
    original=bytes(b)
    def shift(s):
        a=int.from_bytes(b[:8],"little")
        other=int.from_bytes(b[8:],"little")
        b[:8]=((a+s*other)%2**64).to_bytes(8,"little")
    shift(-1)
    d=int.from_bytes(b[:8],"little",signed=True)
    need(d==x-y and original!=b,"Subtraction")
    reply=code([d,d],cut)
    shift(1)
    need(original==b,"Failed restoration")
    return [reply,digest(b)]


def run():
    panel=load("field270.json")
    rows=panel["rows"]
    proof=load("simple270.json")["rows"]
    need(len(rows)==4 and panel["unit"]==100000 and all(x["simple"] and
        x["seed"]==y["seed"] for x,y in zip(proof,rows,strict=True)),"Missing population")
    data=[r["log_difference"] for r in rows]
    cut=question(data)
    codes=[]
    trials=[]
    safety=[]
    for a,b in data:
        lo,hi=absolute([a,b])
        safety.append([lo,cut-hi if hi<cut else lo-cut])
        c=code([a-2*LIMIT,b+2*LIMIT],cut)
        codes.append(c)
        for d,g,x,y in product((a,b),(-500001,1973,912341),(-LIMIT,LIMIT),(-LIMIT,LIMIT)):
            out=tape(d+g+x,g+y,cut)
            need(out[0]==c,"Shift or corner")
            trials.append(out)
    need(sorted(codes)==list(range(4)),"Information loss")
    tables={str(k):reader(rows,codes,k) for k in range(4)}
    target=[tuple(sign(row[t]) for t in TARGETS) for row in rows]
    # All 16 maps from four windows to a single bit, including constants.
    successes=[sum(len({t for t,c in zip(target,bits,strict=True) if c==i})<=1 for i in (0,1))==2
               for bits in product((0,1),repeat=4)]
    need(len(set(target))==4 and not any(successes),"One bit sufficient")
    for k,visible,hidden in ((1,"mode13","mode10"),(2,"mode10","mode13")):
        for branch in tables[str(k)].values():
            z=branch["answers"]
            need(len(branch["windows"])==2 and len(z[visible]["signs"])==1
                 and z[hidden]["signs"]==[-1,1],"Failed erasure test")
    # A contrast can be physically impossible even if it has a valid code.
    # A two-bit decoder alone cannot perform the continuous consistency check.
    false=5*panel["unit"]
    need(not any(a-2*LIMIT<=false<=b+2*LIMIT for a,b in data),"Invalid control")
    return dict(unit=panel["unit"],threshold=cut,per_log=LIMIT,code=codes,margin=safety,
                least_sign=min(a for a,b in safety),least_size=min(b for a,b in safety),
                target=target,branches=tables,tests=len(trials),restored=digest(encoded(trials)),
                one_bit_recover_both=sum(successes),impossible=dict(raw=false,code=code([false,false],cut)))


if __name__=="__main__":
    result=run()
    print({k:v for k,v in result.items() if k!="branches"})
    save("read270.json",encoded(result),mode())
