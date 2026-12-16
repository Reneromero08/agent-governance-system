"""Rekey the anonymous bench and verify the learned basis by integer rank.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from flint import fmpz_mat,ctx
from bench276 import rig,table
from symmetry276 import learn
from grade276 import load, need, mode, save, encoded


def trial(seed,n):
    l,r,_,permutation = rig(seed,n)
    observed = table(seed,n)
    passive,active = observed["passive"],observed["active"]
    result = learn(observed)
    if (seed,n)==(276,26):
        need(encoded(result)==encoded(load("symmetry")),"blind transcript")
    old = fmpz_mat(passive)
    new = fmpz_mat(active)
    # Rows from the active crossbar span the passive rows as well.
    for b,rank,mat in ((result["before"],result["rank"],old),
                       (result["remaining"],result["rank"]+result["lift"],new)):
        basis = fmpz_mat(b)
        need(mat.rank()==rank and (mat*basis.transpose()).is_zero() and
             basis.rank()+rank==2*n+2,"kernel")
    choices = {divmod(k,2*n) for k in result["actions"]}
    expected = {(i,j) for i,x in enumerate(l) for j,y in enumerate(r) if x==y}
    need(choices==expected and set(result["support"])==set(permutation[-2:]),"wrong routing")
    null = learn(dict(passive=passive,active=passive))
    need(null["lift"]==0 and not null["actions"],"false positive")
    different = [a for k,a in enumerate(active) if divmod(k,2*n) not in choices]
    no_copy = learn(dict(passive=passive,active=different))
    need(no_copy["lift"]==1 and len(no_copy["support"])>len(result["support"]),"no-copy control")
    return dict(seed=seed,per_arm=n,rank=result["rank"],lift=result["lift"],
                count=len(choices),lifting=result["lifting"],no_copy=len(no_copy["support"]))


def run():
    ctx.threads = 1
    tests = [trial(s,n) for s,n in ((276,26),(0,26),(271,26),(17,11),(19,5))]
    print(tests)
    return tests


if __name__=="__main__":
    create = mode()
    save("audit276.json",encoded(run()),create)
