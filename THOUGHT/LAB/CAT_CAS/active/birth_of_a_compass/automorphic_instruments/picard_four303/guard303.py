"""Limit the spatial measurement to pinned centers, code and protocol.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify303.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discriminate shared branch laws using a fourth arithmetic moment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: held-out 32045 shell at the 18 Study 302 locations
OFF-FRAME: conditional comparison of two specified numerical moment models
"""
import sys,json,hashlib
from pathlib import Path
here=Path(__file__).resolve().parent
lab=here.parents[4]
if sys.argv[1:] not in (["--write"],["--check"]) or Path.cwd()!=here or lab.name!="LAB":
    raise ValueError("phase")
allowed={here/f for f in ("guard303.py","measure303.py","PLAN303.md","centers303.json")}
legacy=here.parent/"one_digit"
sys.path.insert(1,str(legacy))
allowed.update(legacy/f for f in ("measure290.py","design282.py"))
seen=set()
blocked=set()
def gate(event,args):
    if event in ("subprocess.Popen","os.system","socket.connect"):
        raise PermissionError(event)
    if event!="open" or not isinstance(args[0],(str,bytes)):
        return
    p=Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
    if p.is_relative_to(lab):
        if p not in allowed:
            blocked.add(p)
            raise PermissionError(str(p))
        seen.add(p)
sys.addaudithook(gate)
previous=here.parent/"picard_gas302"
traps=[previous/(x+"302.json") for x in ("pred","four","audit","truth","score","packet")]
traps.extend([here/f for f in ("shell303.json","score303.json","fixed303.json","result303.json")])
for p in traps:
    try:
        p.read_bytes()
    except PermissionError:
        if blocked!={p}:
            raise
        blocked.clear()
    else:
        raise ValueError("leak")
from measure303 import run
inputs={str(p.relative_to(here.parent)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(allowed)}
if inputs[here.name+"/centers303.json"]!="3f4899b01ae64949568c3cd20342b96df4cb1204e8897d0f7f3f9fb2edce7f00":
    raise ValueError("locations")
obj=run()
if blocked or allowed!=seen:
    raise ValueError("access")
obj.update(inputs=inputs,denied=sorted(p.name for p in traps))
raw=(json.dumps(obj,sort_keys=True,allow_nan=False,indent=1)+"\n").encode("ascii")
print("sealed",hashlib.sha256(raw).hexdigest())
out=here/"fixed303.json"
allowed.add(out)
if sys.argv[1]=="--write":
    with out.open("xb") as f:
        f.write(raw)
elif out.read_bytes()!=raw:
    raise ValueError("byte replay")
