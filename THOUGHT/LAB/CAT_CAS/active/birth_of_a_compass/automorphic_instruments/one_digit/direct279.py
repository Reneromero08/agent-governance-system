"""Expose the first ambiguous challenge of direct Weir inside the 24 boxes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh direct279.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the forced reachable space and test an unknown reflection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional interval moment analysis and exact software controls
"""
from collections import Counter
from verify279 import (Q, S, WORDS, ORIG, check, expect, naive, pin,
                       polynomial, raw, read, save, weir)


def audit():
    rows,extra,_ = read()
    result = []
    for i,r in enumerate(rows):
        data = raw(r)
        coeff = r["coeff"]+extra[i]["coeff"]
        boxes = {w:(Q(a,S),Q(b,S)) for w,(a,b) in zip(ORIG+WORDS,coeff,strict=True)}
        mu = {k:sum(data[str(j)])/2 for j,k in enumerate("abc")}
        v = sum(data["00"])/2-mu["a"]**2
        beta = {k:(sum(data["0"+str(j)])/2-mu["a"]*mu[k])/v for j,k in enumerate("abc")}
        def shift(z):
            return dict(mu,b=mu["b"]+delta*z)
        # Use independent, symmetric Z with variance one. Adjusting the
        # conditional mean of B suffices in ordinary unbarred echoes.
        # In coefficient products conjugation negates Z, handled below.
        for step in range(2,513):
            delta = Q(1,2**step)
            if not (2*delta+abs(mu["b"])>=2 or
               (2-abs(mu["b"])-2*delta)**2<=beta["b"]**2*v or
               not all(lo<x<hi for w,(lo,hi) in boxes.items()
                       for x in [expect(polynomial(w,mu,beta),v,[(1,1)])
                                 +delta**2*({"bb":1,"bB":-1}.get(w,0))])):
                break
        else:
            raise ValueError("no verified interior perturbation")
        check(all(w.lower().count("b")<=2 for w in boxes),"B degree")
        # Variance-one laws supported on two and three points.
        laws = [[(Q(1),0)],[(Q(1,2),-1),(Q(1,2),1)],
                [(Q(1,8),-2),(Q(3,4),0),(Q(1,8),2)]]
        previous = None
        records = []
        for law in laws:
            def oracle(w):
                letters = "".join("abc"[int(d)] for d in w if d!="3")
                return sum(p*expect(polynomial(letters,shift(z),beta,False),v,[(1,1)]) for p,z in law)
            def product(w,z):
                # b and B shift in opposite directions. When both appear
                # their product is mu_b^2 - (beta_b Y + delta Z)^2.
                if w=="bB":
                    return mu["b"]**2-beta["b"]**2*v-delta**2*z**2
                return expect(polynomial(w,shift(-z if "B" in w else z),beta),v,[(1,1)])
            box_values = {w:sum(p*product(w,z) for p,z in law) for w in boxes}
            check(all(lo<box_values[w]<hi for w,(lo,hi) in boxes.items()),"support")
            if previous is not None:
                check(previous==box_values,"same 24 echoes")
            if len(law)>1:
                previous = box_values
            test = weir.learn([],oracle,"direct")
            diff = Q(test["trace"][1][1])
            check(test["status"]=="closed" and test["trace"][1][0]=="1","challenge")
            check(diff==(delta**2 if len(law)>1 else 0),"B residual")
            check(len(test["words"])==2*len(law),"reachable")
            records.append(dict(basis=test["words"],B=str(diff)))
        result.append(dict(id=i,delta=str(delta),cases=records))
    return dict(rows=result,initial_midpoint=dict(Counter(naive(raw(r))[0] for r in rows)),
                inputs={f:pin(f) for f in ("direct279.py","verify279.py","score279.json")})


if __name__=="__main__":
    d = audit()
    save("adversary279.json",d)
    print(len(d["rows"]),d["initial_midpoint"],d["rows"][0])
