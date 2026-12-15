"""Independent sparse scalar teacher adapted from OpenCode Go Flash for verification.

FRAME: bridge
CONSTRUCTION INPUTS: paid receipts, earlier clocks and interventions on synthetic completions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run52.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn new readings from earlier failures and buy only consequential signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""


def reference(seq,high):
    if type(high) is not int or not 1<=high<=639 or not isinstance(seq,(list,tuple)):
        raise ValueError("bad teacher bound")
    visible,blanks,last = [],[],-1
    for row in seq:
        if not isinstance(row,(list,tuple)) or len(row)!=5 or any(type(v) is not int for v in row):
            raise ValueError("bad event")
        t,a,s,f,x = row
        if not (0<=t<=4094 and last<t and a in (16,17) and 0<=s<=4 and 0<=f<1024 and x in (-1,0,1)):
            raise ValueError("bad values")
        last = t
        (blanks if x==0 else visible).append((t,x))
    proposals = []
    for d in range(1,high+1):
        for p in (1,-1):
            c = {}
            for t,x in visible:
                r,z = t%d,x*p**(t//d%2)
                if c.setdefault(r,z)!=z:
                    break
            else:
                proposals.append((d,p,c))
    score = max((len(visible)-len(c) for d,p,c in proposals),default=0)
    if not proposals or not blanks:
        return {},0
    out = {}
    for t,_ in blanks:
        values = {c.get(t%d,0)*p**(t//d%2) for d,p,c in proposals}
        if len(values)==1 and 0 not in values:
            out[t] = values.pop()
    return out,score
