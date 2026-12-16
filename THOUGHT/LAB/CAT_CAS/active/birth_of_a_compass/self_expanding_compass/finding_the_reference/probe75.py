"""Post-transfer experiment. Compile a comparison from two candidate words.

FRAME: bridge
CONSTRUCTION INPUTS: candidate laws, composable commands, neutral input and an opaque sensor
VERIFICATION INPUTS: a common section, fixed injective relabelling and the hidden order of multiplication
CARRIER: catalytic_tape
REPRO: python -B probe75.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn a disagreement into an observable equality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analyst extension after transfer with additional control of both inputs
"""
from collections import Counter
from itertools import combinations, product
from pathlib import Path
from random import Random
import sys

from hypercube75 import E, M

# A command is a word of primitive operations. The empty word is identity.
# The compiler sees port indices only, with no access to the group.
def compile_probe(laws, width):
    if not laws or width < 1 or any(i not in range(width) for w in laws for i in w):
        raise ValueError("invalid law")
    port = next((i for i in range(width) if all(w.count(i)==1 for w in laws)),None)
    if port is None:
        return None
    normal = tuple((i,) for i in range(width))
    return [normal]+[tuple(w if i==port else () for i in range(width)) for w in laws]


def infer(outputs):
    return tuple(i for i,x in enumerate(outputs[1:]) if x==outputs[0])


def diagnose(probe,measure):
    if probe is None:
        return None
    return infer([measure(row) for row in probe])


def lab(a,b,reverse,alphabet):
    # The instrument accepts strings of commands, never an output label.
    def word(seq):
        v = 0
        for i in seq:
            v = M[v][(a,b)[i]]
        return v
    def measure(row):
        t,d = map(word,row)
        return alphabet[M[M[d][t] if reverse else M[t][d]][t]]
    return measure


def check():
    # Freeze the programs before supplying a pair of opaque commands.
    probe = compile_probe([(0,1,0),(1,0,0)],2)
    assert probe==[((0,),(1,)),((),(0,1,0)),((),(1,0,0))]
    assert compile_probe([(0,0,1,1),(1,1,0,0)],2) is None
    assert compile_probe([(1,0),(0,1)],2)[1]==((1,0),())
    assert infer([1,2,3])==()  # Neither model explains this reading.
    rng = Random(7538)
    labels = [rng.sample(range(384),384) for _ in range(2)]
    counts = Counter()
    for a,b in product(range(384),repeat=2):
        actual = [diagnose(probe,lab(a,b,i,labels[i])) for i in range(2)]
        commute = M[a][b]==M[b][a]
        assert actual==([(0,1),(0,1)] if commute else [(0,),(1,)])
        counts["abstain" if commute else "separate"] += 1
    assert counts==dict(abstain=7680,separate=139776)
    print("Two orders, ordered command pairs",counts)
    # Now supply four opaque buttons to the procedure, with
    # a sign flip and three adjacent swaps behind them. Stop at the
    # first decisive pair, with no orientation-specific feedback.
    buttons = [E.index(g) for g in [(-1,2,3,4),(1,2,4,3),(2,1,3,4),(1,3,2,4)]]
    for mask in product((0,1),repeat=3):
        alphabets = [rng.sample(range(384),384) for _ in mask]
        for k,(a,b) in enumerate(combinations(buttons,2),1):
            result = [diagnose(probe,lab(a,b,i,l)) for i,l in zip(mask,alphabets,strict=True)]
            if all(len(v)==1 for v in result):
                break
            assert result==[(0,1)]*3
        assert k==2 and tuple(v[0] for v in result)==mask
    print("8 masks with four buttons, two pairs each, six settings per contact")
    # Negative controls. A noninjective alphabet hides every difference.
    assert diagnose(probe,lab(buttons[0],buttons[2],0,[0]*384))==(0,1)
    # Without a shared section different laws can have identical partitions.
    f,g = [0,1,2],[1,2,0]
    assert f!=g and all((f[i]==f[j])==(g[i]==g[j]) for i,j in product(range(3),repeat=2))


def verify():
    here = Path(__file__).resolve().parent
    sys.path.insert(0,str(here.parents[4]))
    from FORMALGEN.formalgen.lean_certifier import (
        certify_lean_source,extract_locked_skeleton,verify_repair_preserves_lock)
    code = (here/"Reset.lean").read_text()
    outline,key = extract_locked_skeleton(code)
    assert key=="eaa323d29bdbbbe17b30810ee6f6b08e54e5d81d6ec8e261f11a611dcd33a93b" and outline.count("<PROOF_SLOT:")==3
    for a,b in [("\u2194 G x = F x","\u2194 G x \u2260 F x"),("\u2194 \u2200 x, F x = G x","\u2194 \u2200 x, F x \u2260 G x"),
                ("\u2194 m a b = m b a","\u2194 m a b \u2260 m b a")]:
        changed = code.replace(a,b,1)
        assert code!=changed and not verify_repair_preserves_lock(outline,changed)[0]
    result = certify_lean_source(code,original_locked_source=outline)
    print(result.status,result.certificate_sha256,result.compiler_output[:900])
    assert (result.passed and result.status=="lean_kernel_verified" and
            result.compiler_output.count("does not depend on any axioms")==3 and
            "sorry" not in result.compiler_output)


if __name__=="__main__":
    verify()
    check()
