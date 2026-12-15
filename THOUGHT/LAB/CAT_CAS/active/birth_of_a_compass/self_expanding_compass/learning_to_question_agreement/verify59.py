"""Blind truth table, witness traces and statement-locked induction on arbitrary calendars.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
from itertools import product
from collections import Counter
from math import gcd,lcm
from random import Random
from source59 import HERE,fetch,require
from grammar59 import compute,fields,expand,EDGES,BANK,BOOK
from run59 import SCHOOL
from scalar58 import oracle,explicit
from ask59 import pack,forecast,possible,agenda,AUDIT
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "9a35b8c6485cfe142765dca9ff1218b02b0b350bea446a85d8fe96b6bc7604e5"


def formal(program):
    src = (HERE/"Questions.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==5,"lock")
    def term(x,y):
        require(x in (0,1) and y in (2,3),"unbound wire")
        slot = "e."+str(y-1)
        return "r u "+slot if x==0 else "r "+slot+" v"
    body = " \u2228 ".join("("+" \u2227 ".join(term(*edge) for edge in clause)+")"
                              for clause in fields(program))
    actual = src.split("def localRule")[1].split(":=")[1].split("def plan")[0]
    require(actual.split()==body.split(),"different rule proved")
    for x,y in (("r e.1 v \u2227","r e.1 v \u2228"),("plan es d v u","plan es d u u"),
                ("game es (d+1) p n","game es d p n"),("more p e","more n e"),
                ("cross (plan es d) p n","cross (plan es d) p p")):
        mutant = src.replace(x,y)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    require(r.passed and r.status=="lean_kernel_verified" and r.compiler_output.count("'Questions59.")==5
            and "sorry" not in r.compiler_output,str((r.audit_errors,r.compiler_output[:1200])))
    print(r.status,r.certificate_sha256,"five mutations rejected",r.compiler_output,flush=True)


def teach(pinned=True):
    # Flash suggested checking complete sign assignments, but one has
    # to fix both labeled pins. Allowing a global swap after the reply
    # changes which follow-up the examiner knows it can use.
    states = [s for s in product((-1,1),repeat=6)
              if s[0]!=s[1] and (not pinned or s[0]>0) and s[2]==s[3]]
    spaces = [[s for s in states if s[2]==v] for v in (-1,1)]
    return [all(any((m>>i)&1 and not any(s[a]==s[b] for s in group)
                    for i,(a,b) in enumerate(EDGES)) for group in spaces) for m in range(256)]


def school():
    data,key = fetch("school59")
    require(key==SCHOOL,"school")
    study = data["study"]
    k = study["program"]
    answers = teach()
    terms = []
    seen = {}
    mismatches = []
    def ask(m):
        seen[m] = int(answers[m])
        return answers[m]
    def maxima():
        lose = {m for m in range(256) if not compute(terms,m)}
        mismatches.append(sum(answers[m] for m in lose))
        choices = [m for m in lose if all((m|(1<<i)) not in lose for i in range(8) if not m>>i&1)]
        return sorted(choices,key=lambda m:(-m.bit_count(),m))
    for x,y,count in study["path"]:
        champ = next(m for m in maxima() if ask(m))
        require(champ==x,"unexpected exam")
        for j in range(8):
            if champ>>j&1 and ask(champ^(1<<j)):
                champ ^= 1<<j
        require(champ==y and count==len(seen),"shrink")
        terms.append(champ)
    last = maxima()
    require(last==study["exhausted"] and not any(ask(z) for z in last),"closure")
    require([list(pair) for pair in seen.items()]==study["events"] and len(seen)<=64,"exam list")
    require(sorted(terms)==list(expand(k))==study["terms"] and
            all(compute(terms,m)==answers[m] for m in range(256)),"truth table")
    require(len(BANK)==70 and len(BOOK)==len(set(BOOK))==168 and
            len({tuple(compute(t,m) for m in range(16)) for t in BOOK})==168,"codec")
    print("menus",len(seen),256-len(seen),"mistakes by generation",mismatches,
          "hidden orientation misses",sum(a!=b for a,b in zip(answers,teach(False))),flush=True)
    return k


def check(k):
    events = [(3570+u*122+i,(-1)**u) for u in range(3) for i in range(7)]
    require(explicit(events,13,639)==[(14,122,-1)] and
            oracle(events,183,1,[3936])==(0,[1]) and oracle(events,122,-1,[3936])==(14,[-1]),
            "minority clock")
    require(max(t for t,x in events)<3936<AUDIT and gcd(122,183)==61,"time")
    checked = 0
    for h,j,p,q in product(range(1,12),range(1,12),(-1,1),(-1,1)):
        period = lcm(h,j)
        same = p**(period//h)==q**(period//j)
        for t in range(period):
            agree = p**(t//h)==q**(t//j)
            after = p**((t+period)//h)==q**((t+period)//j)
            require((agree==after)==same,"phase")
            checked += 1
    rng = Random(596481)
    counts = Counter()
    work = Counter()
    for h in range(1,640):
        require(possible(h,work)==[j for j in range(1,640) if gcd(h,j)>=57],"rival")
        for p in (1,-1):
            word = [rng.choice((-1,1)) for _ in range(h)]
            seq = [(t,word[t%h]*p**(t//h%2)) for t in sorted(rng.sample(range(3000),132))]
            bits,n = forecast(pack(seq,work),h,p,seq[-1][0]+1,work)
            g,expected = oracle(seq,h,p,range(AUDIT))
            require(g==len(seq)-n,"support")
            for t,x in enumerate(expected):
                z = ((bits[0]>>t)&1)-((bits[1]>>t)&1)
                require(x==z,"absolute phase")
            u,x = seq[0]
            fail = [(u,x),(u+2*h,-x)]
            require(forecast(pack(fail,work),h,p,u+2*h+1,work) is None,"missed gap")
            counts.update(checked=AUDIT,rejected=1)
    a,b = (forecast(pack(events,work),h,p,3821,work)[0] for h,p in ((122,-1),(183,1)))
    dates,kind = agenda(fields(k),a,b,122,-1,183,1,3821,work,"full")
    require(kind==1 and dates>>3936&1,"missed disagreement")
    print("crt",checked,"predictions",dict(counts),flush=True)


if __name__=="__main__":
    k = school()
    formal(k)
    check(k)
