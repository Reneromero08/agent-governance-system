"""Read-only check of the private source package and per-item decisions.
FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B check_phase_history.py
"""
import hashlib
import io
import json
from pathlib import Path
import re
import sys
from zipfile import ZipFile

HERE = Path(__file__).resolve().parent
RECEIPT = HERE.parents[2]/'_archive/2026-12-20_Gemini_Riemann_phase.sha256'
ROOT = Path('/run/media/reneshizzle/Seagate/Reneshizzle SG/CCC/01_AGS_ARCHIVE')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, label):
    if not ok:
        raise ValueError(label)


def members(data):
    with ZipFile(io.BytesIO(data)) as z:
        require(len(z.namelist()) == len(set(z.namelist())), 'duplicate name')
        return {n:z.read(n) for n in z.namelist()}


def check(path=None):
    pin, relative = RECEIPT.read_text().strip().split('  ')
    data = (Path(path) if path else ROOT/relative).read_bytes()
    require(digest(data)==pin, 'package digest')
    bundle = members(data)
    pins = json.loads((HERE/'phase_replay.json').read_text())
    sources = {k.split('/',1)[1]:v for k,v in bundle.items() if k.startswith('Gemini_Riemann_phase/')}
    require({k:digest(v) for k,v in sources.items()}==pins['source_sha256'], 'three originals')
    text = next(v for k,v in sources.items() if k.startswith('Gemini_')).decode().splitlines()
    prompts, replies = [[i for i,l in enumerate(text,1) if l==tag]
                        for tag in ('# you asked','# gemini response')]
    turns = [[i,p,r] for i,(p,r) in enumerate(zip(prompts,replies),1)]
    require(len(prompts)==len(replies)==62 and turns==pins['turn_prompt_answer_lines_1_based'], 'turns')
    outer = members(next(v for k,v in sources.items() if k.endswith('.zip')))
    files = {Path(k).name:v for k,v in outer.items()}
    require(len(outer)==len(files)==35, 'session inventory')
    manifest = dict(re.findall(r'`([^`]+)` \| [0-9,]+ \| `([a-f0-9]{64})`', files['MANIFEST.md'].decode()))
    require({n:digest(v) for n,v in files.items() if n!='MANIFEST.md'}==manifest,'manifest')
    require(files['FINAL_SESSION_REPORT_2026.md']==sources['final_session_report_2026.md'], 'report')
    inner = members(files['riemann-torus-conformal-bundle.zip'])
    require({n:digest(v) for n,v in inner.items()}==pins['inner_version_sha256'],'nested versions')
    for name, record in pins['source_replay'].items():
        require(digest(files[name])==record['sha256'],name)
    ledger = (HERE/'PHASE_HISTORY.md').read_text()
    entries = re.findall(r'^\| `([^`]+)` \| [^|]+ \| [^|]+ \|$',ledger,re.M)
    expected = list(sources)+list(files)+['inner/'+Path(n).name for n in inner]
    require(sorted(entries)==sorted(expected),'missing or repeated history decision')
    print('Verified 3 originals, 62 exchanges, 35 session files, 7 nested files, 45 decisions')


if __name__=='__main__':
    check(*sys.argv[1:])
