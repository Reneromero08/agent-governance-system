"""Refine coarse spectral seeds and recover a new set of five blind odd wave grids.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh wave228.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
import argparse
from hashlib import sha256
import time
from unittest.mock import patch

from flint import acb, arb
import flint

from collocate228 import enclose, seeds, need, HERE
import reflect227 as rf
import wave227 as wave


def wider(sigma,T):
    # In the Gaussian majorant X=T+20+x becomes T+24+x.
    return original_bound(sigma,T+4)


original_bound = wave.bounded
original_radial = rf.radial


def radial(n,y,ir):
    # |dK_{ir}(z)/dr| <= integral t exp(-z cosh t) dt <= exp(-z)/z.
    r = ir.imag
    z = 2*arb.pi()*n*y
    k = original_radial(n,y,acb(0,r.mid()))
    return k+arb(0,y.sqrt()*(-z).exp()*r.rad()/z)


def parameter(text):
    r = arb(text)+arb(0,"1e-65")
    need(20<r and r<24,"New spectral envelope")
    return r


def produce(seed):
    t,r,_ = enclose(seed)
    # Include the rounding of the parameter center.
    text = t.str(72,radius=False)
    need(abs(t-arb(text))+r<arb("1e-65"),"Unresolved spectral seed")
    with (patch.object(rf,"parameter",parameter),patch.object(wave,"parameter",parameter),
          patch.object(rf,"radial",radial),patch.object(wave,"bounded",wider)):
        data,err = wave.measure(text)
    return (text+"\n").encode("ascii"),data,err


def run():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--write",action="store_true")
    group.add_argument("--check",action="store_true")
    p.add_argument("--packet",type=int,choices=range(5))
    args = p.parse_args()
    need(flint.__version__=="0.9.0","Use python-flint 0.9.0")
    for j,s in enumerate(seeds()):
        if args.packet is not None and args.packet!=j:
            continue
        start = time.monotonic()
        center,data,err = produce(s)
        for name,value in (("center228_",center),("wave228_",data)):
            file = HERE/(name+str(j)+".txt")
            if args.write:
                with file.open("xb") as f:
                    f.write(value)
            need(file.read_bytes()==value,"Changed output "+name)
        print(j,sha256(data).hexdigest(),err.str(5),round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    run()
