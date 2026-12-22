"""One process per stage. Record and limit access to Lab inputs.

FRAME: calibration
CARRIER: software_orbit
REPRO: bash ../compass_cpu.sh -O -W error verify300.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 carry a hidden relation across independent coordinate frames
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fresh Picard candidates on 64.30 <= r < 65.80
OFF-FRAME: numerical diagnostic of automorphic compatibility
"""
import sys,json,hashlib,importlib
from pathlib import Path
here=Path(__file__).resolve().parent
lab=here.parents[4]
names={"observe":["packet300.json","audit300.json"],"learn":["pred300.json"],"reference":["even300.json"]}
stage,mode=sys.argv[1:]
if stage not in names or mode not in ("--write","--check") or Path.cwd()!=here or lab.name!="LAB":
    raise ValueError("phase")
paths={here/f for items in names.values() for f in items}
allowed={here/f for f in ["guard300.py",stage+"300.py"]}
if stage=="learn":
    allowed.add(here/"packet300.json")
else:
    allowed.update((here/"scan300.py",here/"PLAN300.md"))
    allowed.add(here.parent/"picard_reach298"/"grade298.py")
    allowed.update(here.parent/"one_digit"/(x+".py") for x in
                   ("design282","measure290","levels240","scan239","picard230"))
    sys.path.insert(1,str(here.parent/"picard_reach298"))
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
traps=(paths|{here.parent/"picard_budget299"/"waves299.json"})-allowed
for p in traps:
    try:
        p.read_bytes()
    except PermissionError:
        if blocked!={p}:
            raise
        blocked.clear()
    else:
        raise ValueError("leak")
obj=importlib.import_module(stage+"300").run()
if blocked:
    raise ValueError(blocked)
def encode(x):
    return (json.dumps(x,sort_keys=True,allow_nan=False,indent=1)+"\n").encode("ascii")
def digest(raw):
    return hashlib.sha256(raw).hexdigest()
outputs={}
if stage=="observe":
    outputs["packet300.json"]=encode(obj.pop("packet"))
    obj["packet_digest"]=digest(outputs["packet300.json"])
obj["inputs"]={str(p.relative_to(here.parent)):digest(p.read_bytes()) for p in sorted(seen|{here/"guard300.py"})}
obj["denied"]=sorted(p.name for p in traps)
outputs[names[stage][-1]]=encode(obj)
for name,raw in outputs.items():
    print("sealed",name,digest(raw),sorted(obj["inputs"]),flush=True)
    allowed.add(here/name)
    if mode=="--write":
        with Path(name).open("xb") as f:
            f.write(raw)
    elif Path(name).read_bytes()!=raw:
        raise ValueError("byte replay")
