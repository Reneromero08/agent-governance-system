"""Test logical scope independently of the clock bank and compare the 37 earlier repairs.

FRAME: bridge
CONSTRUCTION INPUTS: inherited clocks, paid signs and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run51.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover which hidden choices can change a forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from itertools import product
from collections import defaultdict
from frame51 import HERE,require,fetch,previous,cw,HISTORY
from identify51 import identify,apply,missing,disagree
from reference51 import binary_reference,INPUTS
from quotient51 import test
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "316518ae96dd018cda36d6fa9520b132b3596341296852f1c61402c11a4b8b5a"
FIXED = "fc0204b0aa0673014c7d99462bc8d40a7ec15c6a7c15d007ee927be9cc48037e"


def certify():
    source = (HERE/"Critical.lean").read_text()
    skeleton,ref = extract_locked_skeleton(source)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"changed statement")
    for a,b in (("Bool.xor","Bool.and"),("fill c false","fill c true"),
                ("= none","= some true"),("fits c y","fits c x")):
        altered = source.replace(a,b)
        require(source!=altered and not verify_repair_preserves_lock(skeleton,altered)[0],"lock")
    r = certify_lean_source(source,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Critical51.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def tree():
    """Independently optimize a distinct continuation in each first-response branch."""
    def parts(routes,x):
        result = defaultdict(list)
        for r in routes:
            result[cw.act(r,x)].append(r)
        return list(result.values())
    choices = []
    for x in INPUTS:
        left = parts(cw.GROUP,x)
        require(len(left)==16 and all(len(v)==24 for v in left),"branch size")
        worst = []
        for live in left:
            outcomes = [parts(live,y) for y in INPUTS]
            require(all(len(z)>=4 for branches in outcomes for z in branches),"singleton")
            worst.append(min(max(map(len,branches)) for branches in outcomes))
        choices.append(max(worst))
    require(set(choices)=={4},"adaptive tree")
    print("adaptive residual",min(choices),"singleton routes 0/384",flush=True)


def exhaustive():
    maps = states = 0
    for d in range(1,5):
        values = tuple(product((-1,1),repeat=d))
        partial = list(product((-1,0,1),repeat=d))
        matches = {c:[x for x in values if all(not v or x[i]==v for i,v in enumerate(c))]
                   for c in partial}
        for truth in product(tuple(range(-d,0))+tuple(range(1,d+1)),repeat=3):
            def forward(x):
                return tuple(x[j-1] if j>0 else -x[-j-1] for j in truth)
            found,n,_ = identify(d,forward)
            require(found==binary_reference(d,forward)==truth and n<=1+(d-1).bit_length(),"map")
            maps += 1
            for c in partial:
                ys = {forward(x) for x in matches[c]}
                blanks = missing(found,c)
                pair = disagree(found,c)
                lo,hi = (tuple(a or b for a in c) for b in (-1,1))
                require(len(ys)==1<<len(blanks) and
                        (pair is None)==(len(ys)==1)==(forward(lo)==forward(hi)),"free rank")
                if pair:
                    i,x,y = pair
                    require(tuple(x) in matches[c] and tuple(y) in matches[c] and
                            forward(x)!=forward(y) and [j for j in range(d) if x[j]!=y[j]]==[i],
                            "witness")
                states += 1
    print("selectors",maps,"partial assignments",states,flush=True)


def classify():
    forecast,tag = fetch("predict51")
    verdict,ref = fetch("results51")
    old,sha = previous("fixed50")
    require(sha==FIXED and old["prediction"]==HISTORY and verdict["source"]==tag,"lineage")
    fixes = {(i,k) for i,k,*_ in old["fixes"]}
    forced = {(i,k) for i,k,a in forecast["history"] if a["alternative"]}
    risky = {(i,k) for i,k,a in forecast["history"] if a["steps"][-1]["revealing"]}
    require(forced.isdisjoint(risky) and forced|risky==fixes,"division of fixes")
    require(forced=={(i,k) for i,k,d,n,r in verdict["history"]["cases"] if r["verified"]},"grade")
    print("post hoc fixes",len(fixes),"determined",len(forced),"admit rivals",len(risky),flush=True)


if __name__=="__main__":
    certify()
    tree()
    test()
    exhaustive()
    classify()
