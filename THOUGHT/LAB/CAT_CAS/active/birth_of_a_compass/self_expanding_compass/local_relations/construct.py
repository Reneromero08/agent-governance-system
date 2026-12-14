"""Recover the prior arithmetic, inspect anonymous responses only and seal all predicted linear distinctions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a hidden distinction between specified alternatives from the geometry of anonymous interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: classical simulation of detector responses in finite binary codes with an explicit locality assumption
"""
import json
import subprocess
import sys
import zlib

from span import HERE,check,infer
from families import unpack
from learn_period import decode,digest,extension,open_record,package,recover
from inherit import pack

KIND = "compass.anonymous_characters.v1"
PARENT = "c0c4c13938aeb0593efcf596cad3b41a5ab4664eb9bd97711929fbde71c16818"
FILES = ("PROTOCOL.md","construct.py","fixtures.py","span.py")


def save(name,raw,mode):
    check(mode in ("record","check"),"Bad mode")
    path = HERE/name
    if mode=="record" and not path.exists():
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Replay changed "+name)
    print(name,digest(raw),flush=True)


def seal(body):
    return package(KIND,body,"preserve_linear_characters_until_unique")


def main(mode):
    weights = recover(PARENT)
    observation,period = decode(weights)
    view = extension(observation)
    cmd = ["python3","-B",str(HERE/"fixtures.py")]
    banks = json.loads(subprocess.check_output(cmd))
    rows = []
    for i,(width,raw) in enumerate(banks):
        cols = unpack(raw,width)
        result = infer(cols,period)
        result["cert"] = zlib.compress(pack(result["cert"]),9).hex()
        print(i,width,len(cols),result["shape"],result["order"],flush=True)
        rows.append(dict(width=width,columns=raw,observations=len(cols),**result))
    data = dict(parent=PARENT,view=view,period=period,rows=rows,
                sources={f:digest((HERE/f).read_bytes()) for f in FILES})
    raw = seal(data)
    check(open_record(raw,digest(raw),KIND)==data,"Failed to restore packet")
    save("predictions.holo",raw,mode)


if __name__=="__main__":
    main(*sys.argv[1:])
