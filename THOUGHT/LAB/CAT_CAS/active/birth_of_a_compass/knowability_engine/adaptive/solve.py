"""Expose only the agreed columns, then test a basis in both arithmetic models.
FRAME: bridge
CARRIER: software_orbit
REPRO: bash replay.sh
CONSTRUCTION INPUTS: the declared columns of each fixed panel.
VERIFICATION INPUTS: no reserved measurements, no adaptive answers.
"""
from acquire import ROOT, R, C, HALF, SCALE, Q, rotate, check, receipt, json
from flint import arb_mat
from hull import fit as propose_exclusion, propose, np
from verify import inverse

GRIDS = {"small": (0,1), "mixed": (0,1,3,4,5,6), "extended": (*range(8),9)}


def load():
    src = json.loads((ROOT/"values.json").read_text())
    check(src["scale"] == SCALE, "units")
    return src["panels"]


def mask(panel, name):
    return [(field["d"], k, {j:row[j] for j in GRIDS[name]})
            for field in panel for k,row in enumerate(field["values"],1)]


def problem(masked, name):
    t = masked[0][0]
    cols, gains = [], []
    for d, k, raw in masked:
        check(set(raw) == set(GRIDS[name]), "mask")
        v = {j:R(x,1)/SCALE for j,x in raw.items()}
        x = R(d)/t
        a = R(1) if d == t else -HALF
        eq = []
        for i,j in enumerate((3,6)):
            change = v[i]-1
            if name == "extended":
                change = (change-v[9]*R(2)**(-HALF-j))*2**j
            eq += [change*2**j, v[i]*(x**j-1)*t/(24*j)]
        if name != "small":
            z = C(v[3],v[4])
            h = z*(C(x)**C(R(1)/4,2)-1)*t/24
            eq += [v[5],z.real,z.imag,h.real,h.imag]
            for i in ([6,7] if name == "extended" else [6]):
                u = rotate(d,Q((i-5)*5,4))*v[i]
                eq += [u.real,u.imag]
        if name == "extended":
            eq += [v[2],v[9]]
        cols.append([R(1),R(int(d==t)),R(int(d<t))]+[a*y for y in eq])
        gains.append(v[0] if d == t else R(0))
    return cols,[3,1,1]+[0]*len(eq),gains


def recover(cols, rhs, ids):
    n = len(rhs)
    check(len(ids) == n and len(set(ids)) == n, "square basis")
    mat = [[cols[i][j] for i in ids] for j in range(n)]
    A = arb_mat(mat)
    # Precondition the interval system using its floating midpoint
    # to prevent width inflation on closely spaced scales.
    B = arb_mat(np.linalg.inv(np.asarray(mat,dtype=float)).tolist())
    check(0 not in B.det() and 0 not in (B*A).det(), "invertibility")
    w = (B*A).solve(B*arb_mat([[x] for x in rhs]))
    check(min(w[i,0] for i in range(n)) > 0, "positive")
    return [w[i,0] for i in range(n)],mat


def rational(mat,rhs,weights):
    n = len(rhs)
    unit = 2**80
    def integer(x):
        v = int((x.mid()*unit+HALF).floor().unique_fmpz())
        check(abs(x*unit-v) < 2, "round")
        return v
    inv = inverse([list(map(integer,row)) for row in mat])
    eta = 2*n*max(sum(map(abs,row)) for row in inv)
    check(eta < 1, "inverse norm")
    w = [unit*sum(x*y for x,y in zip(row,rhs)) for row in inv]
    error = eta*max(map(abs,w))/(1-eta)
    check(min(w) > error, "rational enclosure")
    # Independent enclosures need only intersect. Elimination can inflate
    # an interval more than the rational perturbation argument does.
    radius = R(error.numerator)/error.denominator
    ratios = []
    for x,y in zip(weights,w):
        center = R(y.numerator)/y.denominator
        check(x.overlaps(center+R(0,radius.upper())), "interval disagreement")
        ratios.append(float(abs(x-center).upper()/radius))
    return dict(minimum=float(min(w)), max_error=float(error), eta=float(eta), max_ratio=max(ratios))


def fit(cols,rhs,rewards):
    lp = propose(-np.asarray(rewards,dtype=float), A_eq=np.asarray(cols,dtype=float).T,
                 b_eq=np.asarray(rhs,dtype=float))
    if not lp.success:
        return propose_exclusion(cols,rhs,rewards)
    ids = np.flatnonzero(lp.x > 1.e-11).tolist()
    if len(ids) != len(rhs):
        return None, dict(verdict="degenerate proposal",basis=ids)
    w,A = recover(cols,rhs,ids)
    residual = [sum(u*v for u,v in zip(w,row))-y for row,y in zip(A,rhs)]
    width = max(abs(v).upper() for v in residual)
    print("residual radius",float(width),flush=True)
    check(all(0 in v for v in residual) and width < R("1e-17"), "consistency")
    return w, dict(verdict="certified",basis=ids,amplitudes=list(map(float,w)),
                   width=max(float(v.rad()) for v in w),residual=float(width))


def run():
    out = []
    for panel in load():
        t = panel[0]["d"]
        for name in GRIDS:
            masked = mask(panel,name)
            cols,rhs,rewards = problem(masked,name)
            weights,case = fit(cols,rhs,rewards)
            if weights is not None:
                ids = case["basis"]
                w,A = recover(cols,rhs,ids)
                case.update(rational=rational(A,rhs,w), labels=[masked[i][:2] for i in ids])
            case.update(t=t,name=name,rows=len(rhs),columns=len(cols))
            print(t,name,len(rhs),case["verdict"],case.get("rational"),flush=True)
            out.append(case)
    return out


if __name__ == "__main__":
    receipt("cases.json",run())
