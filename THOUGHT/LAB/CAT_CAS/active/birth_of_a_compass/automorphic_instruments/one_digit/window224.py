"""Replay the original direct integrations before extending only the upper Mellin limit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh window224.py --gp "$PARI_GP" --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""

from copy import copy
from decimal import Decimal
from functools import partial
import json
import subprocess
from threading import Lock
from unittest.mock import patch

import band224
from band224 import prior, options, require, scope
from digitbase import HERE
import gas_reference196 as gas

# The first two output lines are from the unchanged quadrature. Only
# afterwards replace [16,cap] with [16,h] at the same Gaussian order.
# Keep bits, radial cutoff, original coefficients and all input sites.
EXTRA = r"""
extendlimit(h)={
  my(i,k,newy);
  for(k=1,#x,
    i=nn-#x+k;
    newy=(16+h+(h-16)*x[k])/2;
    u[i]=log(newy);
    b[i]=(h-16)*w[k]*radial(newy)/2
  );
  basevalue=moment(5/2)*normal(5/2);
  values=vector(#sites,j,quotient(sites[j]));
  print("extended=",vector(#sites,j,[Str(real(values[j])),Str(imag(values[j]))]))
};
"""
RULES = ((208,120,42,352,192),(224,136,46,384,256))
CAPS = ((46,50),(50,54))
SRC = ("window224.py","band224.py","direct208.py","gas_reference196.py","mesh198.py",
       "catalogue.json","direct.json","results.json","t224_integrals.jsonl")


def ratios(s):
    data = json.loads(s)
    require(len(data)==7 and all(len(x)==2 for x in data),"Site count")
    return [[str(Decimal(t.replace(" ",""))) for t in x] for x in data]


def one(gp,form,store,lock):
    require(tuple(map(tuple,gas.RULES))==RULES,"Mesh changed")
    item = dict(index=form["index"],r=str(form["second_r"]),
                coefficients=[str(x) for x in form["second"]]+["0"]*209)
    both,old,fresh = [],[],[]
    for rule,heights in zip(gas.RULES,CAPS,strict=True):
        standard = gas.gp_program(item,*rule)+gas.EXTRA
        code = standard+EXTRA+"".join(f"extendlimit({h});\n" for h in heights)
        proc = subprocess.run([gp,"-fq","-s","64000000"],input=code,text=True,
                              capture_output=True,timeout=240,check=True)
        require(not proc.stderr.strip(),proc.stderr[:800])
        first,second,*rest = proc.stdout.strip().splitlines()
        require(first.startswith("zeros=") and second.startswith("ratios=")
                and len(rest)==len(heights) and all(x.startswith("extended=") for x in rest),"GP output")
        zeros = json.loads(first[6:],parse_int=Decimal,parse_float=Decimal)
        both.append(dict(rule=rule,zeros=list(map(str,zeros))))
        old.append(ratios(second[7:]))
        fresh.append([ratios(x[9:]) for x in rest])
    with lock:
        require(form["index"] not in store,"Duplicate measurement")
        store[form["index"]] = fresh
    # direct208.logged checks every byte of this result against its
    # journal. The enclosing band driver verifies the full direct record.
    return dict(index=form["index"],searches=both,ratios=old)


def run(args):
    from mesh198 import discrepancy
    with scope():
        prior.committed("direct","results","catalogue")
        src = prior.pins(*SRC)
        direct = prior.check("direct.json")["forms"]
        health = prior.check("results.json")["health"]
        require(not args.write or not (HERE/"t224_window_test.json").exists(),"Existing result")
    # The primary path always runs in fresh reverse check mode, even
    # when saving the new diagnostic for the first time.
    calls = {}
    replay = copy(args)
    replay.check,replay.write,replay.stage = True,False,"direct"
    with patch.object(gas,"integrate",partial(one,store=calls,lock=Lock())):
        band224.run(replay)
    require(set(calls)=={f["index"] for f in direct},"Missing measurements")
    def ppm(a,b):
        return 1e6*discrepancy({"searches":[dict(zeros=["0"])]*2,"ratios":[a,b]})[1]
    rows = []
    for f in direct:
        i = f["index"]
        u,v = f["ratios"]
        (a,b),(c,d) = calls[i]
        gaps = dict(original=ppm(u,v),move42=ppm(u,a),aligned46=ppm(a,v),
                    aligned50=ppm(b,c),move46=ppm(v,c),move50=ppm(c,d))
        rows.append(dict(index=i,extra=calls[i],gaps=gaps))
    summary = {k:dict(max_ppm=max(r["gaps"][k] for r in rows),
                      over=[r["index"] for r in rows if r["gaps"][k]>.1]) for k in rows[0]["gaps"]}
    require(sorted(summary["original"]["over"])==sorted(i for i,v in health["faults"] if v=="gas mesh"),
            "Quality flag drift")
    print({k:(v["max_ppm"],len(v["over"])) for k,v in summary.items()})
    with scope():
        prior.finish("window_test.json",src,args.write,rows=rows,summary=summary,original=RULES,caps=CAPS,
                     scope="Post-disclosure sensitivity to the final integration panel. All original "
                           "direct results replayed first within the same GP processes, in reverse "
                           "job order. No replacement of original references or registered scores.")


if __name__=="__main__":
    run(options(__doc__))
