"""Verify the test generator, small signed tapes and the school attack paths.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run57.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate independent tests of inherited limits and invent a new neural readout
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from dataclasses import replace
from source57 import HERE,require,fetch,checksum,anonymous
from run57 import SCHOOL
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock
from scalar57 import direct_words,possible
from engine57 import Planner
from game57 import play,reconstruct
from verify56 import exhaustive


LOCK = "077692f470d36581222f814c75941b71448bda092f72bbd4a98bb6f93dd101a5"


def lean():
    src = (HERE/"Tests.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==4,"lock")
    for a,b in (("\u00ac \u2203 t","\u2203 t"),("u \u2260 sign","u = sign"),
                ("paid t \u2227","paid t \u2228"),("width * r","width + r")):
        bad = src.replace(a,b)
        require(src!=bad and not verify_repair_preserves_lock(skeleton,bad)[0],"statement mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Tests57.")==4
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"four mutations rejected",r.compiler_output,flush=True)


def small():
    states,options,ans = possible([(0,1),(6,1)],2,-1,[8,10])
    words = {m:a for (m,k,g),a in zip(states,options,strict=True)}
    require(3 not in words and words[2][0]==1 and words[5][1]==-1 and ans is None,"signed")
    before = [(0,1),(2,-1),(4,1)]
    after = before+[(6,1)]
    # The 3-fold rival still disagrees at 14. All survivors agree at 22.
    require(possible(before,2,1,[22],8)[2] is None and
            possible(after,2,1,[22],8)[2]==[1] and
            possible(after,2,1,[14],8)[2] is None,"one test")
    require(all((4104-3762)%(m*57)==0 for m in (2,3,6)),"overlap")
    count = total = touched = 0
    targets = range(4096,4224)
    for d,p in product((1,2),(1,-1)):
        for signs in product((-1,0,1),repeat=5):
            events = [(t,x) for t,x in zip((0,1,2,4,7),signs,strict=True) if x]
            n,out = direct_words(events,d,p,targets,6)
            count += 1
            total += n
            exact = list(next(iter(out))) if len(out)==1 else None
            r = Planner(d,p,(2,0,1,0),Counter(),6)
            for t,x in events:
                if not r.add(t,x):
                    break
            states,options,ans = possible(events,d,p,targets,6)
            require(states==r.state() and bool(n)==bool(r.alive),"widths")
            require(r.forecast()==exact==ans,"full words")
            if n:
                for i,t in enumerate(targets):
                    choices = {a[i] for a in out}
                    require(r.value(t)==(next(iter(choices)) if len(choices)==1 else 0),"symbol")
                    touched += 1
    print("small histories",count,"explicit compatible tapes",total,"signs",touched,flush=True)


def curriculum():
    src,key = fetch("school57")
    records,grammar,bill = anonymous()
    require(key==SCHOOL and src["histories"]==checksum(records) and
            src["bill"]==bill and checksum(grammar)==checksum(src["grammar"]),"packet")
    data = src["study"]
    spec,level = grammar
    proofs = []
    for i,(seq,n) in enumerate(records):
        law = exhaustive(seq,level)
        if law:
            proofs.append([i,*law])
    bank,_ = reconstruct(records,level,spec,Counter())
    first = len(bank)
    require(proofs==data["certificates"] and first==data["first"],"parents")
    for i,(k,program,r,t,width) in enumerate(data["edits"]):
        require(0<=k<len(bank) and 4096<=t<4224,"ancestry")
        src = bank[k]
        good,spent,seen = play(src,program,spec,Counter())
        require(good==1 and width==r*len(src.tape)<=639,"not an attack")
        # Check the unpaid class and the minimal width without consulting attack().
        for s in range(1,r+1):
            w = s*len(src.tape)
            missing = {v for v in range(4096,4224) if all((v-q)%w for q in seen)}
            require((not missing if s<r else t==min(missing)),"ranking")
        child = replace(src,tape=tuple(src.tape[j%len(src.tape)]*(-1 if j==t%width else 1)
                                      for j in range(width)))
        require(child not in bank and src.sign(t)!=child.sign(t) and
                all(child.sign(u)==src.sign(u) for u in seen),"bad witnesses")
        require(play(child,program,spec,Counter())==(-1,spent,seen),"observable")
        bank.append(child)
    require(len(bank)==data["total"],"missing challenge")
    choices = []
    for table in data["tables"]:
        choices.append(min((bad*3-good,bad,paid,k) for k,good,bad,paid in table if k is not None)[3])
    require(choices==[[0,1,1,1],[1,2,1,0],[2,0,1,0]] and choices[-1]==data["program"],"winner")
    # Independent closure test. A new challenge requires a missing target
    # class at a lift of an exactly answered word.
    final = []
    for k in (None,*choices):
        rows = [play(w,k,spec,Counter()) for w in bank]
        final.append([k,sum(s==1 for s,n,t in rows),sum(s==-1 for s,n,t in rows),sum(n for s,n,t in rows)])
        require(final[-1] in data["tables"][-1],"score")
    for w,(z,_,seen) in zip(bank,rows,strict=True):
        if z==1:
            for width in range(len(w.tape),640,len(w.tape)):
                require({u%width for u in range(4096,4224)}<={t%width for t in seen},"missed lift")
    print("certificates",len(proofs),"checked attacks",len(bank)-first,"scores",final,flush=True)


if __name__=="__main__":
    lean()
    small()
    curriculum()
