"""Discriminating follow-up cases outside the 70 published DS entries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B challenge_ds.py
MOONSHOT_BRANCH: c_wall_3_global_gluing_i6
CORE_TARGET: verify the uncommon z=1 branch independently of the determinant
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite homogeneous D5 coefficient system
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
ds=runpy.run_path(str(HERE/"check_ds.py"))
DS=ds["DS"]
I7=DS.parent/"i7_dimension_strike"
PINS={DS/"freeze_heldout_manifest.py":"592a389e035260dab28cd80657edd6628faaad31e0507c238907f03ed86f9002",
      DS/"m5_plane_law_probe.py":"0eb65bb79f92c87f1ec9b3f30eab14719f4b878723150f3535bfd38233af8e96",
      I7/"i7_dimension_probe.py":"8bfeb2871e9e5792113a22185e98afcd16363bba4defaaf26c3f8422ddd1a39b",
      I7/"i7_d5_solver.c":"3703c28fade62179888e92ca89f699e0cef2c02a64c3f684ee3c5447d7769347"}
for source,digest in PINS.items():
    if hashlib.sha256(source.read_bytes()).hexdigest()!=digest:
        raise ValueError("source changed")


def draw():
    f=runpy.run_path(str(DS/"freeze_heldout_manifest.py"))
    seen={row["gl5_s6_canonical_key_hex"] for name in ["heldout","validation"]
          for row in json.loads((DS/(name+"_manifest.json")).read_text())["entries"]}
    slots=ds["slots"]
    needed={4:8,3:4}
    entries=[]
    for i in range(500000):
        raw=hashlib.sha256(f"KBQA-z1-20261216-{i}".encode()).digest()
        u,v=[int.from_bytes(raw[j:j+3],"little")&0xfffff for j in (0,3)]
        if not f["admissible_plane"](u,v):
            continue
        if sum(a==b==0 for a,b in zip(slots(u),slots(v)))!=1:
            continue
        r=ds["rank"](u,v)
        if not needed.get(r):
            continue
        key=hex(f["canonical_orbit_key"](u,v))
        if key in seen:
            continue
        seen.add(key)
        entries.append(dict(id=f"z1-{i}",u=u,v=v,gl5_s6_canonical_key_hex=key,rank=r))
        needed[r]-=1
        if not any(needed.values()):
            return entries
    raise ValueError("insufficient classes")


def solve(entries,work):
    probe=runpy.run_path(str(DS/"m5_plane_law_probe.py"))
    ip=probe["load_module"]("ds_i7",I7/"i7_dimension_probe.py")
    ip.SCRATCH=work
    ip.C_BIN=work/"solver"
    ip.compile_solver()
    rows=[]
    for e in entries:
        record=probe["solve_and_verify_entries"](ip,[e])[0]
        digest=record.get("proof_digest",record.get("witness_sha256"))
        rows.append(dict(**e,status=record["status"],certificate=digest))
    return rows


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--scratch",type=Path)
    args=parser.parse_args()
    entries=draw()
    locked=json.dumps(entries,sort_keys=True).encode()
    print("input digest",hashlib.sha256(locked).hexdigest(),flush=True)
    if args.scratch:
        fs=subprocess.check_output(["findmnt","-n","-o","FSTYPE","-T",args.scratch],text=True).strip()
        if fs not in ("ext4","xfs","btrfs"):
            raise ValueError("managed disk scratch required")
        work=Path(tempfile.mkdtemp(dir=args.scratch,prefix="rank-"))
        os.environ.update(TMPDIR=str(work),TEMP=str(work),TMP=str(work))
        rows=solve(entries,work)
        out=work/"challenge.json"
        out.write_text(json.dumps(rows,indent=2,sort_keys=True)+"\n")
        print(out,[(r["rank"],r["status"]) for r in rows])
        saved=HERE/"challenge.json"
        if saved.exists() and out.read_bytes()!=saved.read_bytes():
            raise ValueError("challenge differs")
