"""Hold out direct mixed even projections until after the forecast.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh probe279.py 0 --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover the forced reachable space and test an unknown reflection
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional interval moment analysis and exact software controls
"""
import sys
from math import prod
import measure278 as ref
from infer279 import WORDS, pin, check, packed
from pathlib import Path

SEAL = "d95f2b550f5cb945cd603b22f27f873986b8d3a19cf76cf15396b8f980f467b0"


def target(word):
    primes = dict(a=2+1j,b=3+2j,c=4+1j)
    z = prod(primes[k] if k.islower() else primes[k.lower()].conjugate() for k in word)
    return tuple(sorted((abs(int(z.real)),abs(int(z.imag))),reverse=True))


def run(shard):
    check(pin("forecast279.json")==SEAL,"forecast changed")
    files = {f:pin(f) for f in (*ref.FILES,"probe279.py","infer279.py")}
    seq = ref.seeds()
    saved = ref.TARGETS
    targets = [target(w) for w in WORDS]
    check(len(set(targets))==len(WORDS) and all(a*a+b*b<=625 for a,b in targets)
          and set(targets).isdisjoint(saved),"products")
    rows = []
    try:
        # Swap only the output columns of the frozen Study 278 inversion.
        ref.TARGETS = targets
        for i in range(shard,76,3):
            obs = ref.solve(i,seq[i])
            rows.append(obs)
            print(i,obs["equations"],flush=True)
    finally:
        ref.TARGETS = saved
    check(pin("forecast279.json")==SEAL,"forecast changed during grading")
    return dict(seal=SEAL,inputs=files,targets=targets,words=WORDS,scale=ref.SCALE,rows=rows)


if __name__=="__main__":
    shard = int(sys.argv[1])
    check(shard in range(3) and sys.argv[2] in ["--write","--check"],"args")
    p = Path(f"products279_{shard}.json")
    data = packed(run(shard))
    if sys.argv[2]=="--write":
        with p.open("xb") as f:
            f.write(data)
    check(p.read_bytes()==data,"projection replay")
