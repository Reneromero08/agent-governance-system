"""Additional regression checks for causal claims and the direct baseline.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py --scratch "$AGS_LAB_SCRATCH"
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: Q31 and Q34, causal B5 versus inline direct evaluation under a 61568-byte static data cap
BRANCH_STATUS: OPEN
OFF_MOONSHOT: freestanding recursive QEMU TreeEval at 17 dirty bits
"""


def bit_reference(a,b,family):
    # Write the transition as Boolean coordinates. No integer rotation or
    # table code from either evaluator is used here.
    left=[(a>>i)&1 for i in range(17)]
    right=[(b>>i)&1 for i in range(17)]
    z=[left[i]^right[i-11] for i in range(17)]
    mask=0
    output=0
    for i in range(17):
        if family==0:
            covered=any((left[i],right[i],left[i-5],right[i-9]))
        else:
            covered=any((z[i],z[i-1],z[i-2],z[i-3]))
        mask+=int(covered)<<i
        j=(i-3)%17
        l=left[j]^(left[j-5] if j>=5 else 0)
        output+=(l^right[i-7])<<i
    if mask.bit_count()==17:
        output^=0x12d6b
    return mask,output


def check_tree(c,rows,family):
    for prev,row in zip(rows,rows[1:]):
        for i,v in enumerate(row):
            a,b=prev[2*i:2*i+2]
            c.require(bit_reference(a,b,family)==(c.argument(a,b,family),v),
                      "Boolean reference disagrees")


def check_contrasts(c,answers):
    root,muted,*pairs=answers
    c.require(root!=muted,"tree survives complete suppression")
    c.require(all(a!=b for a,b in zip(pairs[::2],pairs[1::2],strict=True)),
              "both clamps give the same answer")


def negative_controls(c,stats,answers):
    def reject(fn,message):
        try:
            fn()
        except ValueError as exc:
            c.require(str(exc)==message,"unexpected rejection")
        else:
            raise ValueError("failed to reject "+message)

    # The retired fixture had 22 unchanged trees out of 24. Even granting
    # perfect per-level performance, its complete suppression must fail.
    bad=[dict(row) for row in stats]
    bad[0]["mute"]=2
    reject(lambda:c.gate(bad,6,24),"all-zero substitution survives")
    for field,message in [
            ("zero","level clamp invisible"),
            ("visible","gate flips disappear"),
            ("downstream","no nonlinear propagation"),
            ("distinct","effects collapse to level parity")]:
        # Preserve all other scores. A side channel into the root without
        # altering an ancestor gate must fail even with 100% visible flips.
        bad=[dict(row) for row in stats]
        bad[1][field]=0
        reject(lambda:c.gate(bad,6,32),message)
    bad=answers[:]
    bad[2]=bad[3]
    reject(lambda:check_contrasts(c,bad),"both clamps give the same answer")
