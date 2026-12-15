"""Bind the recovered operator to the proof and exhaust small anonymous dictionaries.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous composition games, prior weight images, available probes and paid signs
VERIFICATION INPUTS: independent networks, complete tiny games, held out schedules, cold checks and ablations
CARRIER: catalytic_tape
REPRO: python -B run61.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover a search program for superposed causes and their consequences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite sign actions, sparse programs, single reference calibration and signed clocks
"""
from collections import Counter
from itertools import combinations
from source61 import HERE,require,fetch
from writer61 import load
from search61 import Book,bitop,field
from transfer61 import brute
from run61 import READER
from verify45 import certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock

LOCK = "317e428678b2e2c80c1620d31b62c9acffdeced6fed67e9b9ae2c1e8602fdd71"


def formal(code):
    src = (HERE/"Inverse.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==6,"skeleton")
    for name,definition,k in (("undo","p != q",0),("mix","p != q",1),("admissible","!p || q",2)):
        require(src.count("def "+name+" (p q : Bool) : Bool := "+definition+"\n")==1,"program text")
        table = field(code,k)
        for p in (0,1):
            for q in (0,1):
                result = (p!=q) if definition=="p != q" else (not p or q)
                require(bitop(table,p,q,1)==result==((table>>(2*p+q))&1),"table binding")
    for a,b in (("p != q","p == q"),("!p || q","p || q"),("xs.length = n","xs.length = n+1"),
                ("step m t pick xs.length","step m t pick 0"),
                ("pivots.length \u2264 xs.length","pivots.length < xs.length")):
        mutant = src.replace(a,b)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1200],flush=True)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Inverse61.")==6 and "sorry" not in r.compiler_output,
            str(r.audit_errors))


def check(code):
    data,tag = fetch("school61")
    require(fetch("reader61")[0]["school"]==tag and data["study"]["code"]==code,"program")
    for game,answer,*_ in data["study"]["questions"]:
        n,atoms,mask,goal,y,k = game
        ref = brute(atoms,mask,goal,y,k)[0]
        require(ref is not None and [ref[0],list(ref[1])]==answer,"teacher")
    counter = Counter()
    for subset in range(1<<7):
        atoms = [a for a in range(1,8) if subset>>(a-1)&1]
        book = Book(atoms,3,Counter())
        for mask in range(8):
            target = 7^mask
            for y in range(8):
                if y&~mask:
                    continue
                for depth in range(4):
                    ref,_ = brute(atoms,mask,target,y,depth)
                    out = book.solve(mask,target,y,depth,code,Counter())
                    fast = book.solve(mask,target,y,depth,code,Counter(),True)
                    require(out==ref==fast,"enumeration")
                    counter.update(tests=1,impossible=int(out is None),
                                   ambiguous=int(out is not None and len(out[1])>1))
    print("enumerated",dict(counter),flush=True)


if __name__=="__main__":
    code,*_,key = load()
    require(key==READER,"binding")
    formal(code)
    check(code)
