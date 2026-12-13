"""Resolve three reference discrepancies by recomputing the spectrum in PARI/GP.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B resolve67.py --gp "$PARI_GP" --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as Q
from functools import partial
import json
import subprocess

from band206 import check, finish, options, pins, require

# bits, terms, samples, y and projected y (thousandths), secant exponent, projection samples.
RULES = ((160, 50, 72, 730, 489, 11, 96), (192, 54, 80, 758, 496, 13, 108))
SRC = ("resolve67.py", "catalogue.json", "extension.json", "extended_score.json",
       "score73.py", "grid73.py", "predict73.py", "PREDICT73.md")


def program(form, rule):
    bits, n, m, y, z, steps, count = rule
    r = Q(str(form["second_r"]))
    seed = ",".join(str(Q(str(a))) for a in form["second"])
    # Starting guesses for r and modes 1..47 come from the independent catalogue.
    # No Hecke identities, observer predictions or earlier 67 estimates in the solve.
    return f"""
default(realbitprecision,{bits}); default(nbthreads,1);
N={n}; M={m}; y={y}/1000; z={z}/1000; h=10.^(-{steps}); L={count};
r0=({r})*1.; seed=concat([{seed}],vector(N-47))~;
K(v,r)=sqrt(v)*exp(Pi*r/2)*real(besselk(I*r,2*Pi*v));
xx(j,m)=(2*j-1)/(4*m);
invx(x,t)=-x/(t*t+x*x);
invy(x,t)=t/(t*t+x*x);
phi(j,m,k)=sin(2*Pi*k*xx(j,m));
red(j,m,t,k,r)=sin(2*Pi*k*invx(xx(j,m),t))*K(k*invy(xx(j,m),t),r)/sqrt(k);
S=matrix(N,M,i,j,phi(j,M,i)*2/M);
eqn(r)=matdiagonal(vector(N,i,K(i*y,r)/sqrt(i)))-S*matrix(M,N,j,k,red(j,M,y,k,r));
A=eqn(r0); D=(eqn(r0+h)-A)/h; dr=0; a=seed;
for(k=1,4,F=A+dr*D; step=matsolve(concat(D*a,F[,2..N]),-F*a); dr+=step[1]; a+=concat([0],Vec(step)[2..N])~);
rr=r0+dr; residue=vecmax(apply(abs,(A+dr*D)*a));
proj=sum(j=1,L,phi(j,L,67)*sum(k=1,N,a[k]*red(j,L,z,k,rr)))*2/L*sqrt(67)/K(67*z,rr);
print(vector(3,j,Str([rr,proj,residue][j])));
print(vector(N,j,Str(a[j])));
"""


def compute(gp, job):
    form, which = job
    result = subprocess.run([gp, "-fq", "-s", "64000000"], text=True, check=True,
                            input=program(form, RULES[which]), capture_output=True, timeout=240)
    require(not result.stderr.strip(), result.stderr[:800])
    summary, coeffs = [json.loads(v) for v in result.stdout.strip().splitlines()]
    r, v, residual = [Q(t.replace(" ", "")) for t in summary]
    a = [Q(0)]+[Q(t.replace(" ", "")) for t in coeffs]
    require(a[1] == 1 and len(a) == RULES[which][1]+1, "Mode normalization")
    hecke = max(abs(a[2]*a[k]-a[2*k]-(a[k//2] if k%2 == 0 else 0)) for k in range(1, len(a)//2+1))
    return dict(index=form["index"], rule=which, r=str(r), weight=str(v), hecke=float(hecke),
                through47=float(max(abs(x-Q(y)) for x, y in zip(a[1:48], form["second"], strict=True))),
                change_r=float(abs(r-Q(str(form["second_r"])))), residual=float(residual), modes=coeffs)


def run(args):
    src = pins(*SRC)
    version = subprocess.run([args.gp, "--version"], capture_output=True, text=True, check=True)
    line = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in line, "GP version")
    grades = check("extended_score.json")
    records = check("extension.json")["rows"]
    keys = ("6-11", "6-12")
    ids = sorted(set().union(*(grades["summary"][k]["67"]["checks"]["primary"]["outside"] for k in keys)))
    forms = {t["index"]: t for t in check("catalogue.json")["forms"]}
    jobs = [(forms[i], j) for i in ids for j in range(len(RULES))]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        table = {(v["index"], v["rule"]): v for v in
                 pool.map(partial(compute, args.gp), jobs if args.write else jobs[::-1])}
    results = []
    for i in ids:
        packet, = [j for j, t in enumerate(grades["rows"]) if t["index"] == i]
        fits = records[packet]
        refs = [table[i, j] for j in range(len(RULES))]
        vals = [Q(t["weight"]) for t in refs]
        gap = abs(vals[0]-vals[1])
        shift = abs(Q(refs[0]["r"])-Q(refs[1]["r"]))
        ok = (gap <= Q("1e-13") and shift <= Q("1e-15") and
              all(t["residual"] < 1e-25 and t["through47"] <= 1e-5 and t["change_r"] <= 1e-8 and
                  t["hecke"] <= 1e-11 for t in refs))
        tests = {}
        for k in keys:
            errors = [Q(fits[k]["values"]["67"])-v for v in vals]
            rad = Q(fits[k]["errors"]["67"]["radius"]["primary"])
            tests[k] = dict(errors=list(map(float, errors)), radius=float(rad),
                            inside=max(map(abs, errors)) <= rad, spread_too_large=gap > 2*rad)
        print(i, "valid", ok, "gap", float(gap), "shift", float(shift), "Hecke",
              [v["hecke"] for v in refs], tests, flush=True)
        results.append(dict(index=i, packet=packet, references=refs, gap=float(gap),
                            shift=float(shift), valid=ok, tests=tests))
    finish("precision.json", src, args.write, version=line, rules=RULES, rows=results,
           scope="Retrospective check of three discrepant states. No replacement of the "
           "registered result. Agreement of two finite numerical projections is not a proof.")


if __name__ == "__main__":
    run(options(__doc__))
