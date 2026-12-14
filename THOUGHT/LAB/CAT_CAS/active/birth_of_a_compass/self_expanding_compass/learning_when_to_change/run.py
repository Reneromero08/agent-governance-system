"""Rebuild training, score all strategies, then restart into live service.

FRAME: calibration
CONSTRUCTION INPUTS: frozen protocol, practice material and sealed parent
VERIFICATION INPUTS: byte replay of eight packets, second-process continuations and Lean
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which changes to a verified observation repay their cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite balanced rows, composition queries and local computational prices
"""
from pathlib import Path
import sys
import subprocess
from time import perf_counter

HOME = Path(__file__).resolve().parent
PINS = dict(reader39="0687ec0576bda2bddec3489ac2a2d48a66e28e3badef82426b328933ba32c254",
            fit39="3354f270322d83fbba776a35f05afec3d0cd2e0209ad709963f3119c835a5ee7",
            sessions39="4bc65745b3f4e1be4485416ca8d5d90d921bbbcf691275e911f2d77d9cc07510",
            resume39="ec920c9066ebc327bb5e7b5242f8c973fcdbb87dca0a472af3405b3f13895b0d",
            scale39="276d7891a2873aaf310a2ac3f797885301a843010bc5906d9147631ac22c52f7",
            proof39="824dc3cd2c436e3c70ef6f3f669bfacb270f8f100d1d4df2a066e94c8039a187",
            panels39="8aa3ddcd3fd11d564964a903d7a15476c01ecf2f91b7e2420a8fb25629a30a14",
            order39="4c2fca09d32659c9c71887ac5517393f7647d97b0d1e6f75660f8fb050a3fb60")


def check():
    start = perf_counter()
    for script in ("discover39.py","grade39.py"):
        before = perf_counter()
        subprocess.run([sys.executable,"-B","-u",script,"check"],cwd=HOME,check=True)
        print(script,"seconds",round(perf_counter()-before,3),flush=True)
    from grade39 import cold
    from reader39 import load
    from resume39 import resume
    from proof39 import certify
    from panels39 import panels
    from scale39 import scale
    from order39 import order
    data = cold()
    for test in (resume,certify,panels,scale,order):
        test("check",data)
    for name,pin in PINS.items():
        load(name+".holo",pin)
    print("Reader 39 replay OK",len(PINS),"packets in",round(perf_counter()-start,3),"seconds",flush=True)


if __name__=="__main__":
    if sys.argv[1:]!=["check"] or sys.flags.optimize:
        raise SystemExit("Use python -B run.py check")
    check()
