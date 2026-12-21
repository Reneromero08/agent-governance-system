"""One frozen batch, using the same pinned serial-only launcher as 025.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B discover.py --verify
"""
import json
import os
from pathlib import Path
import re
import runpy
import sys
from time import monotonic
from surprise_guest import LAB,HERE,GATE,BOOT,LAUNCH,FLAGS,sha,command
from discover_cases import COMPASS,cases,header

SEEDS=range(28111,28117)
RAW=HERE/'discover_boots.json'
PLAN=GATE/'026.plan.json'
RESULT=GATE/'026.result.json'
SOURCES=[HERE/name for name in ['discover_run.py','discover_cases.py','discover.c',
        'discover_guest.c','serial.h','DISCOVER_PLAN.md','surprise_guest.py']]
SOURCES+=[COMPASS/name for name in ['echo.py','echo_plant.py']]
SOURCES+=[LAUNCH,BOOT/'entry.S',BOOT/'guest.ld',PLAN]
OPTS=FLAGS+['-Os','-mregparm=3']


def sources():
    return {str(p.relative_to(LAB)):sha(p) for p in SOURCES}


def build(work,seed):
    start=monotonic()
    devices=list(cases(seed))
    data=work/'devices.inc'
    data.write_text(header(devices))
    preparation=monotonic()-start
    stack={}
    objects=[]
    for name in ('discover','discover_guest'):
        obj=work/(name+'.o')
        command(*OPTS,'-I',work,'-fstack-usage','-DSEED='+str(seed),'-c',HERE/(name+'.c'),'-o',obj)
        objects.append(obj)
        for line in obj.with_suffix('.su').read_text().splitlines():
            k,size,kind=line.split('\t')
            assert kind=='static',line
            stack[k.split(':')[-1]]=int(size)
    solver=objects[0]
    assert {line.split()[-1] for line in command('nm','-u',solver).splitlines()}=={'probe','command_at','publish'}
    symbols=command('nm','-S',solver).splitlines()
    sizes={r.split()[-1]:int(r.split()[1],16) for r in symbols if len(r.split())==4}
    assert not re.search(r'\b(?:xmm|ymm|mm)[0-9]',command('objdump','-d',solver))
    assert {r.split()[-1] for r in symbols if len(r.split())==4 and r.split()[2] not in 'Tt'}=={'parent','label','test'}
    state=sum(sizes[k] for k in ('parent','label','test'))
    assert state==119
    peak=state+32+max(stack['learn']+max(stack['collision'],stack['probe']+stack.get('start',0)),
                      stack['compile_model'],stack['predict']+max(stack['command_at'],stack['publish']))
    assert peak<=256,(stack,peak)
    elf=work/'learn.elf'
    command(*OPTS,'-nostdlib','-no-pie','-Wl,--gc-sections,--build-id=none','-T',BOOT/'guest.ld',
            '-Dguest=discover_guest',BOOT/'entry.S',*objects,'-o',elf)
    loads=[r.split() for r in command('readelf','-lW',elf).splitlines() if r.strip().startswith('LOAD')]
    assert [r[6:-1] for r in loads]==[['R','E'],['RW']]
    assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
    ro=(int(loads[0][5],16)+4095)//4096*4096
    assert ro<=61568
    return dict(seed=seed,elf=sha(elf),fixtures=sha(data),stack=stack,clean=peak,ro=ro,
                sizes=sizes,loads=loads,supply_seconds=preparation,build_seconds=monotonic()-start-preparation)


def measure():
    assert Path.cwd().resolve()==LAB and not RAW.exists() and not RESULT.exists()
    command(sys.executable,'-B','-m','_tools.research_gate','--before','observer-minimum/026')
    assert sha(LAUNCH)=='d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631'
    boot=runpy.run_path(str(LAUNCH))['boot']
    root=Path(os.environ['AGS_LAB_SCRATCH']).resolve()
    assert root==Path(os.environ['TMPDIR']).resolve() and command('findmnt','-no','FSTYPE','-T',root)=='ext4'
    data=dict(sources=sources(),gcc=command('gcc','--version').splitlines()[0],
              qemu=command('qemu-system-x86_64','--version').splitlines()[0],boots=[])
    for seed in SEEDS:
        work=root/str(seed)
        work.mkdir()
        data['boots'].append(build(work,seed))
    for b in data['boots']:
        work=root/str(b['seed'])
        elf=work/'learn.elf'
        assert sha(elf)==b['elf'] and sources()==data['sources']
        b['serial'],b['seconds']=boot(work,elf)
        RAW.write_text(json.dumps(data,indent=2)+'\n')
        print(b['seed'],b['seconds'],flush=True)


if __name__=='__main__':
    if not __debug__ or sys.argv[1:]!=['--measure']:
        raise SystemExit('Use python3 -B discover.py --verify')
    measure()
