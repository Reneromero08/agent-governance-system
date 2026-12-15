"""Check the midpoint certificate with only the transmitted bytes and the public model.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh read262.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

import sys
from pathlib import Path


def standalone():
    # A dependency check for this process, not a general sandbox.
    forbidden = []
    lane = Path(__file__).resolve().parent
    def audit(event,args):
        if event=="open" and isinstance(args[0],(str,bytes)):
            target = Path(args[0] if isinstance(args[0],str) else args[0].decode())
            if (target.suffix in (".i8",".f8",".npy",".npz") or
                (target.absolute().is_relative_to(lane) and target.suffix not in (".py",".pyc"))):
                forbidden.append(target.name)
                raise ValueError("Unexpected input "+target.name)
        if event=="subprocess.Popen":
            forbidden.append("subprocess")
            raise ValueError("Subprocess")
    sys.addaudithook(audit)
    from wire262 import receive,decode
    from peel227 import encoded,need
    payload = sys.stdin.buffer.read()
    price,_ = receive(payload)
    _,axes,readings = decode(payload)
    need(not forbidden,"Unexpected dependencies "+str(forbidden))
    sys.stdout.buffer.write(encoded(dict(center=["3/4","10"],sites=len(readings),
        axes=list(axes),bytes=len(payload),diameter=price["upper"],unit=10**12,
        radius_denominator=2*10**12,forbidden=forbidden)))


def run():
    import json
    import subprocess
    from peel227 import encoded,save,mode,lock,digest,need
    write = mode()
    inputs = {f:digest(lock(f)) for f in
              ("read262.py","wire262.json","wire262.py","cut262.py","fan262.py","sites262.py")}
    t = json.loads(lock("wire262.json"))
    payload = bytes.fromhex(t["wire_hex"])
    need(t["bill"]["sha256"]==digest(payload),"Bytes")
    r = subprocess.run([sys.executable,"-B",__file__,"--message"],input=payload,
                       stdout=subprocess.PIPE,check=True)
    q = json.loads(r.stdout)
    need(q["diameter"]==t["certificate"]["upper"] and not q["forbidden"] and
         q["sites"]==t["bill"]["count"] and q["bytes"]*8==t["bill"]["stored"],"Reader")
    print("Message only",q,flush=True)
    save("read262.json",encoded(dict(inputs=inputs,answer=q,sha256=digest(payload))),write)


if __name__=="__main__":
    if sys.argv[1:]==["--message"]:
        standalone()
    else:
        run()
