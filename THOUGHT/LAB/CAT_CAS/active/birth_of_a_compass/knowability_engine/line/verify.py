"""Check the successful basis by rational inversion without the search or Arb solver.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as Q
from math import log
import json
import sys
from design import HERE, BANK, HEIGHTS, R, check, receipt
from spatial import PI, C, HALF, real
sys.path.insert(0, str(HERE.parent/"epstein"))
from panel import catos, derivative


def inverse(a):
    n = len(a)
    rows = [list(map(Q, row))+[Q(i == j) for j in range(n)] for i, row in enumerate(a)]
    for j in range(n):
        i = next(k for k in range(j,n) if rows[k][j])
        rows[i], rows[j] = rows[j], rows[i]
        rows[j] = [v/rows[j][j] for v in rows[j]]
        for i in range(n):
            if i != j:
                rows[i] = [v-rows[i][j]*b for v, b in zip(rows[i], rows[j])]
    return [row[n:] for row in rows]


def audit():
    src = json.loads((HERE/"columns.json").read_text())
    basis = json.loads((HERE/"cases.json").read_text())["joint"]["basis"]
    # Rounding to 80-bit rational entries with a certified 2-ulp enclosure.
    unit = 2**80
    def integer(x):
        y = R(x)*unit
        v = int((y.mid()+HALF).floor().unique_fmpz())
        check(abs(y-v) < 2, "rounding")
        return v
    columns = []
    index = []
    for i, field in enumerate(src["fields"]):
        d = BANK[i]
        check(field["d"] == d, "order")
        phases = []
        for t in HEIGHTS:
            g = C(HALF, real(t)).gamma()*C(R(d).sqrt()/(2*PI))**C(0,real(t))
            phases.append(abs(g)/g)
        for k, row in enumerate(field["encoded"], 1):
            a = R(1) if i == 0 else -HALF
            v = [R(x,1)/src["unit"] for x in row]
            col = [int(i == j) for j in range(3)]+[a*v[0], a*v[5]]
            for j, ph in enumerate(phases, 1):
                col += [a*v[j]*ph.real, a*v[j]*ph.imag]
            index.append([d,k])
            columns.append(list(map(integer,col)))
    n = len(basis)
    check(n == 11, "basis size")
    matrix = [list(r) for r in zip(*(columns[j] for j in basis))]
    inv = inverse(matrix)
    # The scaled matrix perturbation has infinity norm at most 2n.
    eta = 2*n*max(sum(map(abs,r)) for r in inv)
    check(eta < 1, "unstable")
    x = [unit*sum(r[:3]) for r in inv]
    error = eta*max(map(abs,x))/(1-eta)
    check(min(x) > error, "positive cone")
    # Independent CatOS rectangular read at the prime. These fields are
    # split at two, so their odd principal shells agree with this source.
    p = json.loads((HERE/"forecast.json").read_text())["prime"]
    oracle = catos(p)
    values = [derivative(oracle,d)[p]/log(p) for d in BANK]
    check(all(abs(x-y)<1.e-10 for x,y in zip(values,[1,0,0])), "CatOS")
    return dict(scaled_inverse_bound=str(eta), amplitude_error_upper=str(error),
                min_amplitude=float(min(x)), max_error=float(error),
                labels=[index[j] for j in basis], catos=values)


if __name__ == "__main__":
    data = audit()
    print(data["labels"], data["min_amplitude"], data["max_error"], data["catos"])
    receipt("rational.json", data)
