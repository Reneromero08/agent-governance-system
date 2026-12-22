"""Read archived signals from Git without a second checkout.

FRAME: readout
OFF-FRAME: destructive comparison of archived signals with no reset during a decision
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_alloy.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learning to preserve distinctions during construction of a new probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with simulated consuming reads
"""
from io import BytesIO
from random import Random
import subprocess
from PIL import Image
from audit_vantage import ROOT, digest

LAB = ROOT.parents[3]
REV = '46d880470ef581c46982e5baa6ead2687694df4a'
FAMILIES = (
    ('FORMULA','.py'),
    ('_refactor/handoffs','.md'),
    ('CAT_CAS/active/birth_of_a_compass','.png'))


def git(*args):
    return subprocess.check_output(['git',*args],cwd=LAB)


def data(family,seen):
    base,ext = FAMILIES[family]
    paths = git('ls-tree','-r','-z','--name-only',REV,'--',base).decode().split(chr(0))
    manifest,panels = [],[]
    for pin,path in sorted((digest(('alloy/'+p).encode()),p) for p in paths if p.endswith(ext)):
        raw = git('show',REV+':./'+path)
        if len(raw)<512 or digest(raw) in seen:
            continue
        seen.add(digest(raw))
        if family==2:
            with Image.open(BytesIO(raw)) as im:
                rgba = im.convert('RGBA')
                white = Image.new('RGBA',im.size,'white')
                blended = Image.alpha_composite(white,rgba).convert('L')
                source = blended.resize((64,64),Image.Resampling.BILINEAR).tobytes()
            starts = [i for i in range(len(source)) if i%64<=56]
        else:
            source = raw
            starts = list(range(len(raw)-7))
        Random(bytes.fromhex(pin)).shuffle(starts)
        picked = {}
        for i in starts:
            picked.setdefault(source[i:i+8],i)
            if len(picked)==24:
                break
        offsets = (list(picked.values())*24)[:24]
        panel = tuple(tuple(source[i:i+8]) for i in offsets)
        manifest.append(dict(path=path,sha=digest(raw),offsets=offsets,unique=len(picked),
                             panel=digest(b''.join(map(bytes,panel)))))
        panels.append(panel)
        if len(panels)==24:
            break
    assert len(panels)==24
    return manifest,panels
