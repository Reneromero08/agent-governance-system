"""Check the representation limit and independently reconstruct the teaching signals.

FRAME: bridge
CONSTRUCTION INPUTS: inherited reader, charged comparisons and forced signs on paid histories
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run49.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn a measurement for the holes in the inherited sensor
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import combinations,product
from random import Random
from bridge49 import HERE,pin,require,fetch,lineage,practice,port,PREV
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock
from fit49 import sources
from audit47 import scalar,expand
from contrast49 import read,test
from apprentice49 import force,search
from rivals47 import select
from run49 import READER

LOCK = "f90f4e727061c2b093840326dde0bbd8cf38d94e742b0c28c262515eee05d871"


def proof():
    src = (HERE/"Relation.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==5,"different theorem")
    for a,b in (("rule x = 0","rule x = 1"),("r (r k) = k","r (r k) = r k"),
                ("-score r x i j","score r x i j"),("equalPattern x (turned r x)","equalPattern x x")):
        mutant = src.replace(a,b)
        require(src!=mutant and not verify_repair_preserves_lock(skeleton,mutant)[0],"weak lock")
    verdict = certify_lean_source(src,original_locked_source=skeleton)
    require(verdict.passed and verdict.status=="lean_kernel_verified" and
            verdict.compiler_output.count("'Relation49.")==5 and "sorry" not in verdict.compiler_output,
            str((verdict.audit_errors,verdict.compiler_output[:1000])))
    print(verdict.status,verdict.certificate_sha256,"four rejected mutants",flush=True)
    print(verdict.compiler_output,flush=True)


def partitions():
    test()
    totals = Counter()
    for n in range(2,8):
        for word in product((0,1,2),repeat=n):
            forward,_ = port(word,0,197049)
            backward,_ = port(word[::-1],0,103049)
            equal = {(i,j) for i in range(n) for j in range(n) if word[i]==word[j]}
            fixed = equal=={(n-1-j,n-1-i) for i,j in equal}
            silent = True
            for pair in combinations(range(n),2):
                i,j = pair
                v = int((i,j) in equal)-int((n-1-i,n-1-j) in equal)
                require(read(forward,pair)==(v,2) and read(backward,pair)==(-v,2),"orientation")
                silent &= v==0
                totals["pair"] += 1
            require(fixed==silent,"partition")
            totals.update(rows=1,silent=int(silent))
    print("ternary",totals,flush=True)


def reproduce():
    obj,sha = fetch("school49")
    reader,ref = fetch("reader49")
    require(ref==READER and obj["source"]==reader["source"]==PREV and
            obj["files"]==reader["files"]==sources() and sha==reader["lesson"] and
            reader["writer_code"]==pin(HERE/"tenth49.py"),"wrong lesson")
    (atoms,_),_,(base,memory,_,ranking) = lineage()
    streams,charges = practice(atoms,base)
    require(obj["costs"]==charges,"training cost")
    labels = []
    for idx,rows in enumerate(streams):
        xs = [x for x,obs in rows]
        best,_,_ = select(xs,memory,ranking)
        answers = {}
        if best:
            start = len(xs)-224 if best["start"] else 0
            laws = scalar([(t-len(xs),xs[t]) for t in range(start,len(xs)) if xs[t]])
            for t in range(start,len(xs)):
                if xs[t] or not laws:
                    continue
                possible = {expand(r,t-len(xs)) for r in laws}
                if possible in ({-1},{1}):
                    answers[t] = possible.pop()
        require(answers==force(xs,memory,ranking,Counter()),"different scalar supervision")
        labels.extend((idx//3,y,rows[t][1]) for t,y in answers.items())
    truth = obj["study"]
    result = search(labels,Counter())
    require(result==(truth["message"],truth["votes"]) and
            len(labels)==truth["forced"] and all(z==result[0] for z in truth["without"])
            and not truth["shuffled"],"fit")
    # An equivariance diagnostic only, with a new arbitrary codebook per replay.
    # The induction code has access to the remapped responses but no decoder.
    seen = sorted({(i,j) for _,_,obs in labels for i,j,v in obs})
    names = list(combinations(range(11),2))
    rng = Random(490818)
    remaps = 32
    for k in range(remaps):
        rng.shuffle(names)
        change = {f:(*n,rng.choice((-1,1))) for f,n in zip(seen,names)}
        def renamed(i,j,v):
            a,b,flip = change[i,j]
            return a,b,v*flip
        changed = [(b,y,[renamed(*item) for item in obs]) for b,y,obs in labels]
        answer,_ = search(changed,Counter())
        i,j,bit = result[0]
        a,b,sign = renamed(i,j,2*bit-1)
        require(answer==[a,b,int(sign>0)],"depends on port names")
    print("scalar support",len(labels),result,"renamings",remaps)


if __name__=="__main__":
    proof()
    partitions()
    reproduce()
