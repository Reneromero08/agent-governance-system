"""Lock the two-frame result and compare the compiler with explicit completions.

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
from collections import Counter
from itertools import combinations_with_replacement
from formal60 import HERE,require,extract_locked_skeleton,verify_repair_preserves_lock,certify_lean_source
from construct60 import forest,TARGET

LOCK = "c97ea347d7ccff1e28edc47c08766fe09abd8010962663194e8edf3a884a483e"


def formal():
    src = (HERE/"Calendar.lean").read_text()
    skeleton,ref = extract_locked_skeleton(src)
    require(LOCK==ref and skeleton.count("<PROOF_SLOT:")==3,"changed graph")
    for a,b in (("f hi = true","f hi = false"),("Walk E lo hi \u2228 Walk E u v","Walk E u v"),
                ("f u = f v","f u = f u"),("E x y \u2192 f x","E x x \u2192 f x")):
        mutant = src.replace(a,b)
        require(mutant!=src and not verify_repair_preserves_lock(skeleton,mutant)[0],"mutation")
    r = certify_lean_source(src,original_locked_source=skeleton)
    print(r.status,r.certificate_sha256,r.compiler_output[:1200],flush=True)
    require(r.passed and r.status=="lean_kernel_verified" and
            r.compiler_output.count("'Calendar60.")==3 and "sorry" not in r.compiler_output,
            str(r.audit_errors))


def brute():
    # Exhaust every width pair, including self-pairs, every compatible
    # prefix with the last sign contrary, and every six-date mask.
    s = 3
    count = Counter()
    for a,b in combinations_with_replacement(range(1,6),2):
        for m in range(1<<s):
            known = [t for t in range(s) if (m>>t)&1]+[s]
            def models(h):
                return [w for w in range(1<<h)
                        if all(((w>>(t%h))&1)==(t==s) for t in known)]
            xs,ys = models(a),models(b)
            if not xs or not ys:
                continue
            def differences(x,y):
                return lambda t: ((x>>(t%a))^(y>>(t%b)))&1
            pairs = [differences(x,y) for x in xs for y in ys]
            possibilities = [(sum(f(s+1+j)<<j for j in range(6)),any(map(f,TARGET))) for f in pairs]
            for mask in range(64):
                dates = [s+1+j for j in range(6) if (mask>>j)&1]
                left = [bad for diff,bad in possibilities if not diff&mask]
                status = "ambiguous" if any(left) else "agree" if left else "clash"
                require(forest(a,b,s,known,dates)[0]==status,"compiler vs enumeration")
                count[status] += 1
    print("explicit",dict(count),flush=True)


if __name__=="__main__":
    formal()
    brute()
