"""Frozen timing and trace builds using the pinned headless Lab launcher.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B silence.py --verify
"""
import json
import os
from pathlib import Path
import re
import runpy
import sys
from time import monotonic
from surprise_guest import HERE,LAB,BOOT,LAUNCH,GATE,command,sha,FLAGS
from silence_cases import cases,header

SEEDS=range(30701,30707)
RAW=HERE/'silence_boots.json'
PLAN=GATE/'028.plan.json'
RESULT=GATE/'028.result.json'
OPTS=FLAGS+['-Os','-mregparm=3']
FILES=[PLAN,LAUNCH,BOOT/'guest.ld',BOOT/'entry.S']+[HERE/k for k in (
    'silence.c','silence_guest.c','silence_run.py','silence_cases.py','SILENCE_PLAN.md',
    'serial.h','surprise_guest.py','source_silence.py')]


def sources():
    return {str(p.relative_to(LAB)):sha(p) for p in FILES}


def build(work,seed,track):
    obj=[]
    stack={}
    for file in ('silence','silence_guest'):
        o=work/f'{file}{track}.o'
        command(*OPTS,'-I',work,'-DSEED='+str(seed),'-DTRACK='+str(track),
                '-fstack-usage','-c',HERE/(file+'.c'),'-o',o)
        obj.append(o)
        for line in o.with_suffix('.su').read_text().splitlines():
            k,size,kind=line.split('\t')
            assert kind=='static'
            stack[k.split(':')[-1]]=int(size)
    ports={'terminal','early','latched','hold','same','release_ref'}
    assert {r.split()[-1] for r in command('nm','-u',obj[0]).splitlines()}==ports
    assert not re.search(r'\b(?:xmm|ymm|mm)[0-9]',command('objdump','-d',obj[0]))
    elf=work/f'guest{track}.elf'
    command(*OPTS,'-nostdlib','-no-pie','-Wl,--gc-sections,--build-id=none','-T',BOOT/'guest.ld',
            '-Dguest=silence_guest',BOOT/'entry.S',*obj,'-o',elf)
    loads=[r.split() for r in command('readelf','-lW',elf).splitlines() if r.strip().startswith('LOAD')]
    assert [r[6:-1] for r in loads]==[['R','E'],['RW']]
    assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
    ro=(int(loads[0][5],16)+4095)//4096*4096
    assert ro<=61568
    symbols={p[-1]:(int(p[0],16),int(p[1],16)) for p in
             (line.split() for line in command('nm','-S',elf).splitlines()) if len(p)==4}
    assert [symbols[x][1] for x in ('paths','order','reference','devices')]==[64,16,4,9800]
    region=[symbols[x] for x in ('paths','order')]
    assert max(x+y for x,y in region)-min(x for x,y in region)==80
    for section in command('objdump','-d',elf).split('\n\n'):
        if any('<'+k+'>:' in section for k in ports|{'indexed'}):
            assert not re.search(r'\bcall\b',section)
    # Charge all solver arrays, 8 GPRs, reference, instrument mode and
    # device selector, even on the sweep that does not need the queue.
    peak=80+32+12+max(stack['indexed'],stack['solve']+stack['sweep']+max(stack[x] for x in ports))
    assert peak<=256
    return dict(elf=sha(elf),solver=sha(obj[0]),loads=loads,ro=ro,clean=peak,stack=stack)


def measure():
    assert Path.cwd().resolve()==LAB and not RAW.exists() and not RESULT.exists()
    command(sys.executable,'-B','-m','_tools.research_gate','--before','observer-minimum/028')
    assert sha(LAUNCH)=='d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631'
    boot=runpy.run_path(str(LAUNCH))['boot']
    root=Path(os.environ['AGS_LAB_SCRATCH']).resolve()
    assert root==Path(os.environ['TMPDIR']).resolve() and command('findmnt','-no','FSTYPE','-T',root)=='ext4'
    data=dict(sources=sources(),gcc=command('gcc','--version').splitlines()[0],
              qemu=command('qemu-system-x86_64','--version').splitlines()[0],batches=[])
    for seed in SEEDS:
        work=root/str(seed)
        work.mkdir()
        start=monotonic()
        fixtures=work/'devices.inc'
        fixtures.write_text(header(list(cases(seed))))
        ready=monotonic()
        builds=[build(work,seed,j) for j in range(2)]
        assert builds[0]['solver']==builds[1]['solver']
        data['batches'].append(dict(seed=seed,inputs=sha(fixtures),builds=builds,
                                    fixture_seconds=ready-start,build_seconds=monotonic()-ready))
    for item in data['batches']:
        work=root/str(item['seed'])
        for j,b in enumerate(item['builds']):
            elf=work/f'guest{j}.elf'
            assert sources()==data['sources'] and sha(elf)==b['elf']
            b['serial'],b['seconds']=boot(work,elf)
            RAW.write_text(json.dumps(data,indent=2)+'\n')
            print(item['seed'],j,b['seconds'],flush=True)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:]!=['--measure']:
        raise SystemExit('Use python3 -B silence.py --verify')
    measure()
