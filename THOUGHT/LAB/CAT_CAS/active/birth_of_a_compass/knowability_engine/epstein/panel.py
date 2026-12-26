"""Two-phase diagnostic of the information in odd shell coefficients.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
BIRTH = HERE.parents[1]
sys.path.insert(0, str(BIRTH / "neon_compass_aids/catos/v4/python"))
from arithmetic_lfunc_v42 import RealArithmeticLFuncOracle

PAIRS = [((0,1),(0,4)), ((1,1),(0,3))] + [
    ((1,c),(0,4*c-1)) for c in (2,4,6,8)]
TARGETS = [f for pair in PAIRS for f in pair]
TOP = 256


def check(condition, detail):
    if not condition:
        raise ValueError(detail)


def raw(a, b, c, n):
    # Solve for x via (2ax+by)^2 + (4ac-b^2)y^2 = 4an.
    disc = 4*a*c - b*b
    bound = math.isqrt((4*a*n)//disc)
    count = 0
    for y in range(-bound, bound+1):
        d = 4*a*n - disc*y*y
        root = math.isqrt(d)
        if root*root == d:
            count += sum((z-b*y) % (2*a) == 0 for z in {root, -root})
    return count


def actual(form, n):
    b, c = form
    a, rem = divmod(raw(1,b,c,n), raw(1,b,c,1))
    check(rem == 0, form)
    return a


def catos(top):
    # Use the real builder for both catalog and outside-catalog forms.
    oracle = RealArithmeticLFuncOracle(cutoff_log=math.log(top + 0.5))
    check(oracle.size == top+1, oracle.size)
    return oracle


def derivative(oracle, c):
    key = f"Z_{c}"
    if key in oracle.catalog:
        return oracle.catalog[key]["lam"]
    return oracle._build_epstein(c)[0]


def invert(lam, indices):
    # Only divisors of n can contribute. Odd inputs never read an even term.
    out = {1: 1}
    for n in indices:
        if n == 1:
            continue
        v = math.fsum(lam[d]*out[n//d] for d in range(2, n+1) if n%d == 0)
        v /= math.log(n)
        check(abs(v-round(v)) < 1e-8, (n, v))
        out[n] = round(v)
    return list(out.values())


def propose():
    oracle = catos(63)
    indices = range(1,64,2)
    packets = []
    for b,c in TARGETS:
        if b == 0:
            lam = derivative(oracle,c)
            odds = invert({n:lam[n] for n in indices if n > 1}, indices)
        else:
            odds = [actual((b,c),n) for n in indices]
        packets.append(odds)
    # Reverse all requests to catch order or label dependence.
    def submit(data):
        run = subprocess.run([sys.executable, "-I", "-B", str(HERE/"construct.py")],
            input=json.dumps(data), capture_output=True, text=True, timeout=120)
        check(run.returncode == 0, run.stderr)
        return run.stdout.splitlines()
    lines = submit(packets)
    check(len(lines) == len(packets) and lines == submit(packets[::-1])[::-1], "relabel")
    for i in range(0,len(lines),2):
        check(packets[i] == packets[i+1] and lines[i] == lines[i+1], ("source swap",i))
    return dict(inputs=packets[::2], predictions=[json.loads(x) for x in lines[::2]])


def inspect(sealed):
    oracle = catos(TOP)
    rows = []
    for ((b,c),(z,k)), forecast in zip(PAIRS,sealed["predictions"],strict=True):
        family = forecast["family"]
        check(sorted((r[0],r[1]) for r in family) == sorted([(b,c),(z,k)]), (c,k,len(family)))
        check(forecast["state"] == "unresolved", (b,c))
        first = next(n for n in range(2,65,2) if family[0][2][n] != family[1][2][n])
        ask = forecast["ask"]
        check(first == ask == (2 if b==0 else 4 if c==1 else c), (ask,first))
        truth = []
        for f in [(b,c),(z,k)]:
            # One physical answer per hidden source, never supplied to scorer.
            observed = actual(f,ask)
            compatible = [r for r in family if r[2][ask] == observed]
            check(len(compatible)==1 and tuple(compatible[0][:2])==f, (k,observed))
            # Only now open the independent validation panel.
            a = [0]+[actual(f,n) for n in range(1,TOP+1)]
            check(a == compatible[0][2], ("all echoes",f))
            if f[0] == 0:
                lam = derivative(oracle,f[1])
                check(invert(lam,range(1,TOP+1)) == a[1:], ("CatOS",f))
            truth.append(a)
        d,g = truth
        check(d[1::2] == g[1::2], "held odd")
        # A conjectured single polynomial fitting the first two terms.
        t = d[2] - g[2]
        residual = [n for n in range(1,TOP+1)
            if g[n] != d[n] - (t*d[n//2] if n%2==0 else 0)
                           + (2*d[n//4] if n%4==0 else 0)]
        if b == 1 and c%2 == 0:
            for n in range(1,TOP+1):
                rhs = d[n] + (2*d[n//4] if n%4==0 else 0)
                if n%2==0:
                    rhs -= raw(2,1,c//2,n//2)
                check(g[n] == rhs, ("companion",c,n))
        rows.append(dict(base=[b,c],rectangle=k,choice=ask,first_disagreement=first,
                  replies=[d[ask],g[ask]],fixed_two_splits=d[2]!=g[2],
                  score_q16=forecast["scores_q16"][ask//2-1],
                  scalar_t=t,scalar_first_miss=next(iter(residual),None),
                  even_checks_per_source=127,odd_holdouts_per_source=96))
    negative = next(n for n in range(1,64,2) if actual((1,3),n) != actual((0,11),n))
    return dict(rows=rows,odd_counterexample_c3=negative,
                omitted_rival_false_singletons=len(PAIRS),opened_sources=len(TARGETS),
                diagonal_catOS_checks=sum(b==0 for b,_ in TARGETS),
                forecast_sha256=sha256((HERE/"forecast.json").read_bytes()).hexdigest())


def encode(data):
    return json.dumps(data, separators=(",",":"), sort_keys=True)+"\n"


if __name__ == "__main__":
    path = HERE/"forecast.json"
    mode, = sys.argv[1:]
    if mode == "--predict":
        with path.open("x") as fp:
            fp.write(encode(propose()))
        print("sealed",sha256(path.read_bytes()).hexdigest())
    elif mode in ("--reveal","--check"):
        if mode == "--check":
            check(encode(propose()) == path.read_text(), "forecast drift")
        answers = inspect(json.loads(path.read_text()))
        report = HERE/"panel.json"
        if mode == "--check":
            check(json.loads(report.read_text()) == answers, "result drift")
        else:
            with report.open("x") as fp:
                fp.write(json.dumps(answers,indent=2)+"\n")
        print(encode(answers))
    else:
        raise SystemExit("use --predict, --reveal or --check")
