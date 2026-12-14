"""Convert the earlier archive to unordered anonymous cells and binary comparisons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh mask_atoms242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import subprocess
import sys

BASE = Path(__file__).resolve().parent
WORKER = "blind_atoms242.py"
MODEL = "atom_model242.json"
SOURCE = "screen241.json"
P = tuple(permutations(range(3)))
KEY = "study-241-anonymous"


def names(key):
    # No file order, list tag, position in a triple or rank ID is preserved.
    order = sorted(range(9),key=lambda i:sha256(f"{key}/{i}".encode()).digest())
    return tuple(order)


def anonymize(link,code):
    p,u = link
    return tuple(sorted(tuple(sorted((code[i],code[3+j],code[6+P[u][j]])))
                        for i,j in enumerate(P[p])))


def extract(key=KEY):
    data = json.loads((BASE/SOURCE).read_bytes())["results"]["mixed"]["details"]
    code = names(key)
    def hide(link):
        return anonymize(link,code)
    records,observations = set(),set()
    example = None
    for rank in sorted(data,key=int):
        entry = data[rank]
        support = {(p,u) for p,words in entry["report"]["links"] for (u,) in words}
        ties = set()
        for (_,u),ps in entry["ties"]:
            for i,j in combinations(ps,2):
                pair = tuple(sorted(((i,u),(j,u))))
                if example is None:
                    example = tuple(sorted(map(hide,pair)))
                ties.add(pair)
        records.update(map(hide,support))
        for a,b in combinations(sorted(support),2):
            # Ties were logged only between distinct x-to-y links.
            if a[0]!=b[0]:
                w,z = sorted((hide(a),hide(b)))
                observations.add((w,z,(a,b) in ties))
    bags = sorted(records)
    return dict(bags=bags,collision=example,
                comparisons=sorted((bags.index(w),bags.index(z),bit) for w,z,bit in observations))


def call_worker(packet):
    return json.loads(subprocess.check_output([sys.executable,"-I","-B",str(BASE/WORKER)],
                      input=json.dumps(packet).encode("ascii")))


def receipt():
    packet = extract()
    result = call_worker(packet)
    inputs = {p:sha256((BASE/p).read_bytes()).hexdigest()
              for p in (WORKER,"mask_atoms242.py",SOURCE)}
    return dict(inputs=inputs,packet=packet,inference=result)


if __name__=="__main__":
    import argparse
    cli = argparse.ArgumentParser()
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--write",action="store_true")
    mode.add_argument("--check",action="store_true")
    args = cli.parse_args()
    data = receipt()
    raw = (json.dumps(data,sort_keys=True,separators=(",",":"))+"\n").encode("ascii")
    if args.write:
        with (BASE/MODEL).open("xb") as out:
            out.write(raw)
    if (BASE/MODEL).read_bytes()!=raw:
        raise ValueError("Changed rule receipt")
    print(sha256(raw).hexdigest())
    print({k:v for k,v in data["inference"].items() if isinstance(v,(bool,int))})
