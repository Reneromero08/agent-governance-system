"""Restrict the proof to pinned spectral centers and no wave data.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify301.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 can any admissible infinite odd expansion reverse the retained arithmetic pairing?
BRANCH_STATUS: OPEN
OFF_MOONSHOT: frozen Study 300 locations and all 48 relative reversals
OFF-FRAME: conditional analytic exclusion for bounded automorphic waves
"""
import sys,json,hashlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
LAB=HERE.parents[4]
if Path.cwd()!=HERE or LAB.name!="LAB" or sys.argv[1:] not in (["--check"],["--write"]):
    raise ValueError("cwd or mode")
allowed={HERE/x for x in ("guard301.py","proof301.py","centers301.json","PLAN301.md")}
blocked=set()
seen=set()
def guard(event,args):
    if event in ("subprocess.Popen","os.system","socket.connect"):
        raise PermissionError(event)
    if event!="open" or not isinstance(args[0],(str,bytes)):
        return
    p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
    if p.is_relative_to(LAB):
        if p not in allowed:
            blocked.add(p)
            raise PermissionError(str(p))
        seen.add(p)
sys.addaudithook(guard)
traps=[HERE.parent/"picard_global300"/(name+"300.json") for name in
       ("audit","even","pred","forecast","score","triangle","packet")]
traps.extend([HERE/"proof301.json",HERE/"verdict301.json"])
for p in traps:
    try:
        p.read_bytes()
    except PermissionError:
        if blocked!={p}:
            raise
        blocked.clear()
    else:
        raise ValueError("guard failed")
from proof301 import produce

def sha(data):
    return hashlib.sha256(data).hexdigest()
inputs={p.name:sha(p.read_bytes()) for p in sorted(allowed)}
if inputs["centers301.json"]!="45e17186b56554600e08dbc54e856039c222cb23c4e0f90fba8e4c6da773ee03":
    raise ValueError("centers")
record=produce(json.loads(Path("centers301.json").read_bytes()))
if blocked or seen!=allowed:
    raise ValueError("unexpected inputs")
record.update(denied=[p.name for p in traps],inputs=inputs)
data=(json.dumps(record,allow_nan=False,sort_keys=True,indent=1)+"\n").encode("ascii")
print("sealed",sha(data),flush=True)
out=HERE/"proof301.json"
allowed.add(out)
if sys.argv[1]=="--write":
    with out.open("xb") as f:
        f.write(data)
elif out.read_bytes()!=data:
    raise ValueError("replay")
