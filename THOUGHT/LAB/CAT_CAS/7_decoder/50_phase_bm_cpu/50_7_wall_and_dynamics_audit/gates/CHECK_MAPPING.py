"""Retrospective application of the six checks to the 27-claim table.

The assignment check-claim is a JUDGEMENT, but it is an explicit one: every row names
the check and why. A reader can audit any row. The counts are computed from the table
so they cannot drift from it.

C1  count the rank deficiency; extra variables may be inert
C2  perturb the initial condition; if the result flips, it is a parameter
C3  compute rank and consistency before calling a timeout a failure
C4  report T = steps*h and match T, never step counts
C5  enumerate the generator's parameters; assert exactly one varies per cell
C6  for every claimed signal, build a null matched on all nuisance parameters
"""

CLAIMS = [
 (1,  "the multiplier is the hard family",            "C4", "compared two flows at different step sizes"),
 (2,  "parity exponent n^2.11",                       "C4", "incomparable h; non-nested runs"),
 (3,  "N=35 solved in 9,023 steps",                   None, "selection: sole success in 100 draws"),
 (4,  "sealed 0/60 refutes the 1% rate",              None, "power: P(0/60|0.01)=0.547"),
 (5,  "no foliation transfers",                       None, "power: 0.27 expected co-solves"),
 (6,  "size is not the ordering variable",            None, "reading: all three have 152 vars"),
 (7,  "gap = 1 is a finding",                         None, "identity; ground state degenerate"),
 (8,  "selection is an answer cache",                 None, "label: inside the quotient"),
 (9,  "oddness under conjugation -> orientation",     None, "algebra fails at the input layer"),
 (10, "the state is polynomially representable",      None, "N versus log N"),
 (11, "the SoS route is publishable",                 None, "1D cycle has a degree-2 refutation"),
 (12, "the wall dissolved",                           None, "conflation of two walls"),
 (13, "2-core monotonicity",                          "C5", "unmodelled coupling; L sweep mixture"),
 (14, "clause count fixed in the core sweep",         "C5", "edge count varied: c=0 had n-1"),
 (15, "any short cycle anchors",                      "C5", "L=2 is a doubled edge, different class"),
 (16, "L=2 falsifies the anchor hypothesis",          None, "power: p=0.14 then 0.40"),
 (17, "the peak is at L=32",                          "C5", "coarse sampling plus unmodelled coupling"),
 (18, "10/10 across L in [3,64]",                     None, "reading: certain cells are [16,48]"),
 (19, "the threshold moves with h",                   None, "conflation of collapse and onset"),
 (20, "collapse at a fixed fraction L/n",             "C5", "unmodelled coupling; also h"),
 (21, "collapse at an absolute length",               "C5", "unmodelled coupling; also h"),
 (22, "tree shape (leaves) controls difficulty",      "C5", "unmodelled attachment parameter"),
 (23, "L is the controlling variable",                "C5", "coupling count was free"),
 (24, "the freeze is the clamp",                      None, "required an ablation, not a check"),
 (25, "the obstruction is the energy function",       None, "required a matched control, not a check"),
 (26, "Kuramoto lock on the hardware cores",          "C6", "r_real = r_shuffled to 4 decimals"),
 (27, "hysteresis in the Kuramoto sweep",             "C2", "changed the sweep initial condition"),
]

def main():
    from collections import Counter
    assert len(CLAIMS) == 27, len(CLAIMS)
    counts = Counter(c for _, _, c, _ in CLAIMS)
    print(f"{'#':>3} {'check':>5}  claim")
    for i, name, chk, why in CLAIMS:
        print(f"{i:>3} {str(chk or '-'):>5}  {name:45s} [{why}]")
    print()
    print("per-check counts")
    for c in ("C1", "C2", "C3", "C4", "C5", "C6"):
        print(f"  {c}  {counts.get(c,0)}")
    caught = sum(v for k, v in counts.items() if k)
    print(f"  none  {counts.get(None,0)}")
    print()
    print(f"caught by at least one of the six checks: {caught} of {len(CLAIMS)}")
    print(f"not caught by any check:                  {counts.get(None,0)} of {len(CLAIMS)}")
    print()
    print("checks that caught nothing:", [c for c in ("C1","C2","C3","C4","C5","C6")
                                            if counts.get(c,0)==0])

if __name__ == "__main__":
    main()
