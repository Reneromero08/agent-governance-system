"""Separate model design, public requests and spatial measurement.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify304.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover measurements that break square-free branch ambiguity
BRANCH_STATUS: OPEN
OFF_MOONSHOT: new repeated-prime shells on the 18 Study 302 locations
OFF-FRAME: finite Hecke mixture identifiability and numerical Picard transfer
"""
from pathlib import Path
import sys,json,hashlib,importlib

here=Path(__file__).resolve().parent
lab=here.parents[4]
stage,mode=sys.argv[1:]
if stage not in ("design","measure") or mode not in ("--write","--check") or Path.cwd()!=here or lab.name!="LAB":
    raise ValueError("phase")
old=here.parent/"picard_gas302"
prev=here.parent/"picard_four303"
allowed={here/"guard304.py",here/(stage+"304.py")}
pins={old/"pred302.json":"d7a7343209e5583fd5209b80d9466138bcf741e9481b0619d4b4495d861eeba2",
      prev/"centers303.json":"3f4899b01ae64949568c3cd20342b96df4cb1204e8897d0f7f3f9fb2edce7f00"}
if stage=="design":
    allowed.add(old/"pred302.json")
else:
    allowed.update([prev/"centers303.json",here/"request304.json"])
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
traps=({old/(x+"302.json") for x in ("audit","truth","pred","packet","score","four")}|
       {prev/(x+"303.json") for x in ("fixed","result","centers")}|
       {here/(x+"304.json") for x in ("design","request","measure","score")}|
       {here/("design304.py" if stage=="measure" else "measure304.py")})-allowed
for p in traps:
    try:
        p.read_bytes()
    except PermissionError:
        if blocked!={p}:
            raise
        blocked.clear()
    else:
        raise ValueError("leak")
inputs={}
for p in sorted(allowed):
    digest=hashlib.sha256(p.read_bytes()).hexdigest()
    inputs[str(p.relative_to(here.parent))]=digest
    if p in pins and pins[p]!=digest:
        raise ValueError("input drift")
obj=importlib.import_module(stage+"304").run()
if blocked or allowed!=seen:
    raise ValueError("unexpected access")
obj.update(inputs=inputs,denied=sorted(p.name for p in traps))
def save(name,record):
    raw=(json.dumps(record,sort_keys=True,allow_nan=False,indent=1)+"\n").encode("ascii")
    print(name,hashlib.sha256(raw).hexdigest(),flush=True)
    out=here/name
    allowed.add(out)
    if mode=="--write":
        with out.open("xb") as f:
            f.write(raw)
    elif raw!=out.read_bytes():
        raise ValueError("replay")
if stage=="design":
    save("request304.json",obj["request"])
save(stage+"304.json",obj)
