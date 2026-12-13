"""Read Mellin ratios from the direct integration nodes after the unmodified zero calculation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B gas_reference196.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
from functools import partial
import json
import subprocess

from band196 import check, finish, options, pins, require
from compare190 import RULES, LINKS
from mellin_reference import gp_program

SITES = [[3.5,0.],[4.5,0.]]+[[2.5,float(k)] for k in (1,5,20,50,100)]

# b contains Gaussian quadrature weights times exp(pi r/2) R(y).
# All common multipliers cancel. The same points serve all ratios.
EXTRA = """
moment(s)=sum(j=1,nn,b[j]*2*sinh((s-1/2)*u[j]));
normal(s)=Pi^(s+1)/(gamma((s+1+I*r)/2)*gamma((s+1-I*r)/2));
basevalue=moment(5/2)*normal(5/2);
quotient(s)=moment(s)*normal(s)/basevalue;
sites=[7/2,9/2,5/2+I,5/2+5*I,5/2+20*I,5/2+50*I,5/2+100*I];
values=vector(#sites,j,quotient(sites[j]));
print("ratios=",vector(#sites,j,[Str(real(values[j])),Str(imag(values[j]))]));
"""


def integrate(gp,form):
    row = dict(index=form["index"],r=str(form["second_r"]),
               coefficients=[str(v) for v in form["second"]]+["0"]*209)
    results,ratios = [],[]
    for rule in RULES:
        proc = subprocess.run([gp,"-fq","-s","64000000"],input=gp_program(row,*rule)+EXTRA,
                              text=True,capture_output=True,timeout=180,check=True)
        require(not proc.stderr.strip(),proc.stderr[:800])
        first,second = proc.stdout.strip().splitlines()
        require(first.startswith("zeros=") and second.startswith("ratios="),"GP format")
        zeros = json.loads(first[6:],parse_int=Decimal,parse_float=Decimal)
        results.append(dict(rule=rule,zeros=list(map(str,zeros))))
        values = json.loads(second[7:])
        require(len(values)==len(SITES) and all(len(x)==2 for x in values),"Missing moment")
        ratios.append([[str(Decimal(q.replace(" ",""))) for q in x] for x in values])
    return dict(index=form["index"],searches=results,ratios=ratios)


def run(args):
    src = pins("gas_reference196.py","GAS196.md",*LINKS,"catalogue.json")
    version = subprocess.run([args.gp,"--version"],text=True,capture_output=True,check=True)
    line = (version.stdout+version.stderr).strip().splitlines()[0].strip()
    require("Version 2.17.3" in line,"Version changed")
    jobs = check("catalogue.json")["forms"]
    out = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(partial(integrate,args.gp),jobs if args.write else jobs[::-1]):
            out.append(result)
            if len(out)%4==0:
                print("Integrated",len(out),flush=True)
    finish("gas_direct.json",src,args.write,version=line,points=SITES,
           forms=out if args.write else out[::-1])


if __name__ == "__main__":
    run(options(__doc__))
