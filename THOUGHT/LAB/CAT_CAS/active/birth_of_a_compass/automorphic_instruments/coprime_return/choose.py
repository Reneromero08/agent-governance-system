"""Post-test eight-query demonstrator. Choose before reading the eighth reply.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 distinguish global arithmetic compatibility from finite observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: separate repeated prime action from the prime square coefficient on signed waves
OFF-FRAME: level one holomorphic ring, even bounded weight, exact scalar observations, supplied coprime factorization for interpretation
"""
from source import series,basis
from design import *
guard(["singles","minimum"],"chosen")
forms=series(61)
models={}
for k in range(12,95,2):
    if k==14:
        continue
    g=basis(k,forms,61)
    full=Mat([[f[n] for f in g] for n in primes])
    prefix=Mat(full.tolist()[:7])
    I=piv(prefix.transpose())
    solve=Mat([prefix.tolist()[i] for i in I]).inv()
    models[k]=(I,full*solve)
def plan(first):
    need(len(first)==7 and any(first),"prefix")
    predictions={}
    for k,(I,m) in models.items():
        x=m*Mat([[first[i]] for i in I])
        if [x[i,0] for i in range(7)]==first:
            predictions[k]=x
    need(len(predictions)>0,"out of class")
    for j in range(7,len(primes)):
        values={str(x[j,0]):k for k,x in predictions.items()}
        if len(values)==len(predictions):
            return j,values
    raise ValueError("menu exhausted")
def apply(row):
    j,decoder=plan(row[:7])
    return [len(decoder),primes[j],decoder[str(row[j])]]
w=load("minimum")
sample=[apply(row) for row in load("singles")]
tie=[apply([x[0] for x in w[t]]) for t in ("left","right")]
save("chosen",dict(sample=sample,tie=tie))
print("wave path summaries",sorted(set(tuple(x[:2]) for x in sample)),"witness",tie)
