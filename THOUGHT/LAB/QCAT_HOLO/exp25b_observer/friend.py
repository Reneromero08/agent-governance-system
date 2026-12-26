"""Exact signed-basis Wigner control. No floating-point tolerance or neural claims."""
from fractions import Fraction
from itertools import product


def column(q,c,left,right,mode="ideal"):
    # QCH q=2, U|lr> = (-1)^(l*r)|lr>. Friend memory and leak port start clean.
    # C = X_R^c U X_R^c U, C^-1 reverses the four gates.
    m = q
    leak = m if mode=="record" else 0
    sign = 1
    l,r = left,right
    for gate in ("U","R","U","R","L","R","U","R","U","L"):
        if gate=="U":
            sign *= 1-2*l*r
        elif gate=="R":
            r ^= c
        else:
            l ^= m
    if mode=="sign":
        sign *= 1-2*l
    if mode=="coupled":
        sign *= 1-2*l*m
    m ^= q
    return (m,l,r,leak),sign


def exact():
    # Apply to |+>_Q times a maximally entangled LR / external reference pair.
    # Each of the eight amplitudes has magnitude 1/sqrt(8). Orthogonal leak
    # states contribute zero to the interference term. The target includes
    # a blank leak port. The reference label remains unchanged.
    rows = {}
    for mode,c in product(("ideal","record","sign","coupled"),range(2)):
        overlap = basis = clean = 0
        x_values = []
        for l,r in product(range(2),repeat=2):
            a,b = [column(q,c,l,r,mode) for q in (0,1)]
            for q,(state,sign) in enumerate((a,b)):
                basis += state[:3]==(0,l,r)
                clean += state[-1]==0
                if state==(0,l,r,0):
                    overlap += sign*(1-2*q*c)
            x_values.append(a[1]*b[1] if a[0]==b[0] else 0)
        expected = 1-2*c
        fidelity = Fraction(overlap,8)**2
        correct = (1+expected*Fraction(sum(x_values),4))/2
        control = {"ideal":(1,1), "record":(Fraction(1,4),Fraction(1,2)),
                   "sign":(0,1),"coupled":(Fraction(1,4),Fraction(1,2))}
        # The conditional sign flips half the columns of the q=1 sector,
        # hence four of the eight signed overlaps survive.
        if basis!=8 or (fidelity,correct)!=control[mode]:
            raise ValueError((mode,c,basis,fidelity,correct))
        rows[mode+"-"+str(c)] = dict(basis_returns=basis,blank_port_columns=clean,
                                     joint_fidelity=str(fidelity),correct_X=str(correct),
                                     X_by_loan=x_values)
    return dict(columns=64,observer_qubits=1,friend_clean=1,loan_qubits=2,
                audit_reference_qubits=2,leak_port_qubits=1,inner_outer_slots=10,
                copy_and_uncopy=2,rows=rows)


if __name__=="__main__":
    import json
    print(json.dumps(exact(),indent=2))
