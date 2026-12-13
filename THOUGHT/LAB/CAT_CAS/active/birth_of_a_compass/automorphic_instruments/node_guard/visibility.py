"""Exploratory intervention on a single Bessel column of the continuous integral.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B visibility.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal as D, localcontext
from fractions import Fraction as Q
from functools import partial
import json
from math import factorial
import subprocess

from guardbase import check, finish, options, pins, require
from mellin_reference import gp_program
from reference import real_literal

RULES = ((208, 120, 42, 352, 192), (240, 144, 42, 384, 192))


def envelope():
    # r <= 188, theta = pi/4. Use lower bounds for pi, sqrt(2), sqrt(47),
    # cos(theta), sqrt(cos(theta)) and a positive exponential series.
    pi, root2, root47, c, rootc = map(Q, ("3.14", "1.414", "6.85", ".70", ".83"))
    require(root2**2 < 2 and root47**2 < 47 and 2*c*c < 1 and rootc*rootc < c, "Radicals")
    x = pi*47*(root2-1)
    exp_lower = sum(x**j/factorial(j) for j in range(161))
    upper = 1/(exp_lower*pi*root47*c*rootc)
    require(upper < Q(3, 10**28), "Envelope")
    # pi < 22/7. For x = 94*pi*y > 352 the integrated tail has at least
    # another 39 nats of decay. Check the rounded tail bound separately.
    require(c*(352-94*Q(22, 7)) > 39, "Cutoff")
    require(upper/sum(Q(39**j, factorial(j)) for j in range(121)) < Q(4, 10**45), "Tail")
    return dict(max_weight_change=4, amplitude_bound="3e-28", tail_bound="4e-45",
                partial_sum_terms=161,
                arithmetic_upper=float(upper))


def program(form, label, rule):
    # Coprime Hecke relation at 46. No other index in this 47-term model
    # depends on 47. Separate column, applying the same enlarged x cutoff as the base.
    a = list(map(str, form["second"]))
    require(len(a) == 45 and form["second_r"] < 188 and form["index"] == label["index"],
            "Second grid")
    a.append(str(D(a[1])*D(a[22])))
    source = gp_program(dict(r=str(form["second_r"]), coefficients=a+["0"]*210), *rule)
    head, _, _ = source.partition("Z(t)=")
    require("u=apply(log,y);" in head and "min(#a," in head, "GP interface")
    head = head.replace("min(#a,", "min(46,")
    return head+"observed="+real_literal(str(label["second"]["value"]))+";\n"+r"""
single(y)=if(94*Pi*y<=cut,47*exp(Pi*r/2)*sqrt(y)*real(besselk(I*r,94*Pi*y)),0);
col=vector(nn,i,my(j=(i-1)\#x+1,k=(i-1)%#x+1); (e[j+1]-e[j])*w[k]*single(y[i])/2);
z(t,q)=sum(i=1,nn,(b[i]+q*col[i])*sin(t*u[i]));
dz(t,q)=sum(i=1,nn,(b[i]+q*col[i])*u[i]*cos(t*u[i]));
bound=sum(i=1,nn,abs(col[i]));
p=1/1000; vp=z(p,0); margin=abs(vp); roots=List(); weights=[-2,observed,2];
for(k=1,12*mesh,t=k/mesh; vt=z(t,0); margin=min(margin,abs(vt)); if(vp*vt<0,listput(roots,vector(3,h,solve(s=p,t,z(s,weights[h]))))); if(#roots==4,break); p=t; vp=vt);
slopes=vector(#roots,h,abs(dz(roots[h][2],observed)));
print([Vec(roots),bound,margin,slopes]);
"""


def evaluate(gp, job):
    form, label, ref = job
    require(form["index"] == ref["index"] and abs(label["second"]["value"]) <= 2, "Alignment")
    baseline = list(map(D, ref["searches"][1]["zeros"]))
    runs = []
    with localcontext() as ctx:
        ctx.prec = 90
        for rule in RULES:
            p = subprocess.run([gp, "-fq", "-s", "64000000"], input=program(form, label, rule),
                               text=True, capture_output=True, timeout=240)
            require(p.returncode == 0 and not p.stderr.strip(), p.stderr.strip())
            roots, bound, margin, slopes = json.loads(p.stdout.replace(" E", "E"),
                                                      parse_float=D, parse_int=D)
            require(len(roots) == len(slopes) == 4 and margin > 2*bound > 0, "Mesh or count")
            require(all(0 < a < b <= 12 for q in zip(*roots, strict=True)
                        for a, b in zip(q, q[1:])), "Root order")
            gaps = [right-left for left, _, right in roots]
            referr = max(abs(x[1]-y) for x, y in zip(roots, baseline, strict=True))
            runs.append(dict(rule=rule, triples=[list(map(str, r)) for r in roots],
                             shifts=list(map(str, gaps)), min_mesh=str(margin), l1=str(bound),
                             min_slope=str(min(slopes)), reference_error=str(referr)))
        diff = max(abs(D(x)-D(y)) for x, y in zip(*(r["shifts"] for r in runs), strict=True))
        return dict(index=form["index"], runs=runs, discrepancy=str(diff))


def run(args):
    src = pins("visibility.py", "../five_prime_validation/mellin_reference.py",
               "../five_prime_validation/reference.py", "t186_candidates.json", "t186_labels.json",
               "t186_references.json", "t186_results.json")
    version = subprocess.run([args.gp, "--version"], check=True, capture_output=True, text=True)
    require("Version 2.17.3" in version.stdout+version.stderr, "GP version")
    forms, labs, refs = [check("t186_"+tag+".json")["forms"]
                         for tag in ("candidates", "labels", "references")]
    jobs = list(zip(forms, labs, refs, strict=True))
    require(len(jobs) == check("t186_results.json")["n"], "Panel")
    rows = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for row in pool.map(partial(evaluate, args.gp), jobs if args.write else jobs[::-1]):
            rows.append(row)
            if len(rows) % 5 == 0:
                print("Checked", len(rows), flush=True)
    if not args.write:
        rows.reverse()
    allruns = [v for row in rows for v in row["runs"]]
    report = dict(largest_shift=max(abs(D(s)) for r in allruns for s in r["shifts"]),
                  smallest_slope=min(D(r["min_slope"]) for r in allruns),
                  largest_reference_change=max(D(r["reference_error"]) for r in allruns),
                  max_difference_in_shift=max(D(v["discrepancy"]) for v in rows),
                  rounded_changes=sum(len({round(D(z), 9) for z in r}) != 1
                                      for v in allruns for r in v["triples"]))
    summary = {k: float(v) if isinstance(v, D) else v for k, v in report.items()}
    print(summary, envelope())
    finish("visibility.json", src, args.write, summary=summary, bound=envelope(), rows=rows)


if __name__ == "__main__":
    run(options(__doc__))
