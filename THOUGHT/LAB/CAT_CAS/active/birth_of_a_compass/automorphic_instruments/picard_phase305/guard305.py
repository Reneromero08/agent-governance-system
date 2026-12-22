"""Study 305. Separate acquisition, forecast and scoring.

FRAME: calibration
CARRIER: software_orbit
REPRO: python -B verify305.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer observable constraints from moments on phase orbits and Picard waves
BRANCH_STATUS: OPEN
OFF_MOONSHOT: analytic calibration and held-out shells at the 18 Study 303 locations
OFF-FRAME: resolves candidate relations under a supplied observable grammar
"""
import sys
import json
import hashlib
from pathlib import Path
from types import ModuleType

root = Path(__file__).resolve().parent
lab = root.parents[4]
stage, mode = sys.argv[1:]
centers = root.parent/"picard_four303"/"centers303.json"
source = dict(low="acquire305",high="acquire305",forecast="forecast305",phase="phase305")
if root != Path.cwd() or lab.name != "LAB" or mode not in ("--write","--check"):
    raise ValueError("phase")
allowed = {root/"guard305.py", root/(source[stage]+".py")}
if stage in ("low","high"):
    allowed.add(centers)
elif stage == "forecast":
    allowed.add(root/"low305.json")
seen = set()
blocked = set()


def audit(event,args):
    if event in ("subprocess.Popen","os.system","socket.connect"):
        raise PermissionError(event)
    if event != "open" or not isinstance(args[0], (str,bytes)):
        return
    p = Path(args[0].decode() if isinstance(args[0],bytes) else args[0]).resolve()
    if p.is_relative_to(lab):
        if p not in allowed:
            blocked.add(p)
            raise PermissionError(str(p))
        seen.add(p)


sys.addaudithook(audit)
traps = ({root/(s+"305.json") for s in [*source,"score"]} |
         {root.parent/"picard_split304"/"measure304.json",
          root.parent/"picard_gas302"/"pred302.json", centers})-allowed
for p in traps:
    try:
        p.read_bytes()
    except PermissionError:
        if blocked != {p}:
            raise
        blocked.clear()
    else:
        raise ValueError("guard failed")
inputs = {str(p.relative_to(root.parent)):hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(allowed)}
if centers in allowed and inputs["picard_four303/centers303.json"] != "3f4899b01ae64949568c3cd20342b96df4cb1204e8897d0f7f3f9fb2edce7f00":
    raise ValueError("changed centers")
mod = ModuleType(source[stage])
src = root/(source[stage]+".py")
exec(compile(src.read_bytes(),str(src),"exec"),mod.__dict__)
report = mod.run(stage == "high") if centers in allowed else mod.run()
if blocked or allowed != seen:
    raise ValueError(("access violation",blocked,allowed-seen))
report.update(inputs=inputs,denied=sorted(p.name for p in traps))
out = root/(stage+"305.json")
allowed.add(out)
raw = (json.dumps(report,indent=1,sort_keys=True,allow_nan=False)+"\n").encode()
print(out.name,hashlib.sha256(raw).hexdigest())
if mode == "--write":
    with out.open("xb") as f:
        f.write(raw)
elif out.read_bytes() != raw:
    raise ValueError("replay")
