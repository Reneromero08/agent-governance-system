"""Compare low lattice sites with two direct folded Mellin integrals in PARI/GP.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh mellin227.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from decimal import Decimal as D
import json
import os
import subprocess

from peel227 import HERE, PACKETS, SCALE, digest, encoded, mode, need, save

SITES = (0,1,17,73,132,211,264)
MESH = ((128,32,120),(160,48,150))


def integral(gp,form,rule):
    bits,m,cut = rule
    a = ",".join(str(x) for x in form["wave"])
    code = f"""default(realbitprecision,{bits}); default(nbthreads,1);
r={form["wave_parameter"]}; a=[{a}]; tab=intnumgaussinit({m});
x=concat(-Vecrev(tab[1]),tab[1]); w=concat(Vecrev(tab[2]),tab[2]);
e=[1,2,4,8,16,26]; nn=(#e-1)*#x;
rad(y)=sum(n=1,min(#a,floor({cut}/(2*Pi*y))),n*a[n]*real(besselk(I*r,2*Pi*n*y)));
y=vector(nn,i,my(j=(i-1)\\#x+1,k=(i-1)%#x+1); (e[j]+e[j+1]+(e[j+1]-e[j])*x[k])/2);
b=vector(nn,i,my(j=(i-1)\\#x+1,k=(i-1)%#x+1); (e[j+1]-e[j])*w[k]*rad(y[i])/2);
G(s)=Pi^(-s)*gamma((1+s+I*r)/2)*gamma((1+s-I*r)/2);
mag(s)=abs(sum(i=1,nn,b[i]*(y[i]^s-y[i]^(1-s)))/G(s));
den=mag(5/2);
v={list(SITES)};
for(i=1,#v,print(log(mag(7/5+I*2*Pi*v[i]/132)/den)));
"""
    r = subprocess.run([gp,"-q","-f"],input=code,text=True,capture_output=True,check=True,timeout=60)
    need(not r.stderr.strip(),r.stderr[:300])
    vals = list(map(D,r.stdout.splitlines()))
    need(len(vals)==len(SITES),"GP row")
    return vals


def run(write):
    gp = os.environ.get("PARI_GP","gp")
    v = subprocess.run([gp,"--version"],text=True,capture_output=True,check=True)
    need("Version 2.17.3" in v.stdout+v.stderr,"GP 2.17.3 required")
    files = ("mellin227.py","../inputs.json","references227.json",*PACKETS)
    src = {k:digest((HERE/k).read_bytes()) for k in files}
    ref = json.loads((HERE/files[2]).read_bytes())["rows"]
    archive = json.loads((HERE/files[1]).read_bytes(),parse_float=D)["forms"]
    rows = {}
    for name in PACKETS:
        form, = (f for f in archive if f["index"]==ref[name]["index"])
        ys = (HERE/name).read_text().splitlines()
        first,second = [integral(gp,form,m) for m in MESH]
        delta = max(abs(a-b) for a,b in zip(first,second,strict=True))
        diff = max(abs(D(ys[j])/SCALE-b) for j,b in zip(SITES,second,strict=True))
        print(name, float(delta),float(diff),flush=True)
        need(delta<D("1e-15") and diff<D("1e-11"),"Mellin disagreement")
        rows[name] = dict(mesh_difference=str(delta),reading_difference=str(diff),
                          values=[format(x,".22f") for x in second])
    save("mellin227.json",encoded(dict(inputs=src,sites=SITES,mesh=MESH,rows=rows)),write)


if __name__=="__main__":
    run(mode())
