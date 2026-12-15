"""Use a cold filter to construct the measurement menu for an isolated compiler.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B pair45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate a measurement rule by simulating opposing answers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from random import Random
import json
import subprocess
import sys

from link45 import HERE, require, seal, pin, transform
from trial45 import vote
from question45 import recover
from auditor45 import check, reach
from synthesize45 import act


def support(edits):
    images = {}
    for a in (16,17):
        values = set()
        for s in range(5):
            for f in range(1024):
                z = transform((vote(a,s),(a,1024+s,2048+f)),edits)
                if z:
                    values.add(z)
        images[a] = sorted(values)
    return images


def generate(images):
    child = subprocess.run([sys.executable,"-I","-B",str(HERE/"synthesize45.py")],
                           input=json.dumps(images),check=True,capture_output=True,text=True)
    return json.loads(child.stdout)


def train(mode):
    check()
    base,_,ref = recover()
    images = support(base[1][0][1:])
    require(sorted(images.values())==[[-1],[1]],"require two distinct singleton images")
    fitted = generate(images)
    swapped = generate({16:images[17],17:images[16]})
    rng = Random(4531637)
    failures = [0,0]
    for p in (-1,1):
        for _ in range(1024):
            turns = sorted(rng.sample(range(2000),2*rng.randint(1,40)))
            calls = [(q,act(fitted["terms"],p,q,i)) for i,q in enumerate(turns)]
            require(all(act(swapped["terms"],p,q,i)==33-a for i,(q,a) in enumerate(calls)),
                    "invariant to changing sensor semantics")
            for j,vs in enumerate(([(q,16+i%2) for i,q in enumerate(turns)],calls)):
                failures[j] += int(min(reach(vs,p))!=len(vs)//2)
    require(failures[1]==0,"failed coverage on held back calendars")
    obj = dict(reader=ref,images=[[a,v] for a,v in images.items()],fit=fitted,swap=swapped,
               failures=failures,menu_probes=10240,
               files={f:pin(HERE/f) for f in ("synthesize45.py","auditor45.py","learn_action45.py")})
    print(images, fitted["terms"],swapped["terms"],failures,fitted["work"])
    seal("actions45",obj,mode)


if __name__=="__main__":
    train(sys.argv[1])
