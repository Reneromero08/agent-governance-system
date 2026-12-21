"""One frozen batch, using the same pinned serial-only launcher as 025.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B source.py --verify
"""
import json
import os
from pathlib import Path
import re
import runpy
import sys
from time import monotonic
from surprise_guest import LAB,HERE,GATE,BOOT,LAUNCH,FLAGS,sha,command
from source_cases import cases,header
from discover_cases import COMPASS

SEEDS=range(29321,29327)
RAW=HERE/'source_boots.json'
PLAN=GATE/'027.plan.json'
RESULT=GATE/'027.result.json'
SOURCES=[HERE/name for name in ['source_run.py','source_cases.py','source.c',
        'source_guest.c','serial.h','discover_cases.py','SOURCE_PLAN.md','surprise_guest.py']]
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
    for name in ('source','source_guest'):
        obj=work/(name+'.o')
        command(*OPTS,'-I',work,'-fstack-usage','-DSEED='+str(seed),'-c',HERE/(name+'.c'),'-o',obj)
        objects.append(obj)
        for line in obj.with_suffix('.su').read_text().splitlines():
            k,size,kind=line.split('\t')
            assert kind=='static',line
            stack[k.split(':')[-1]]=int(size)
    solver=objects[0]
    assert {line.split()[-1] for line in command('nm','-u',solver).splitlines()}=={'sense','log_stage','command_at','publish'}
    symbols=command('nm','-S',solver).splitlines()
    sizes={r.split()[-1]:int(r.split()[1],16) for r in symbols if len(r.split())==4}
    assert not re.search(r'\b(?:xmm|ymm|mm)[0-9]',command('objdump','-d',solver))
    storage={'access_word','question','branch','edge'}
    assert {r.split()[-1] for r in symbols if len(r.split())==4 and r.split()[2] not in 'Tt'}==storage
    state=sum(sizes[k] for k in storage)
    assert state==91
    nested=max(stack[k] for k in ('first','challenge','update'))+max(stack['ordered'],stack['sense'])
    peak=state+1+32+max(stack['train']+max(nested,stack['log_stage']),
                      stack['predict']+max(stack['command_at'],stack['publish']))
    assert peak<=256,(stack,peak)
    elf=work/'learn.elf'
    command(*OPTS,'-nostdlib','-no-pie','-Wl,--gc-sections,--build-id=none','-T',BOOT/'guest.ld',
            '-Dguest=source_guest',BOOT/'entry.S',*objects,'-o',elf)
    region=[(int(v[0],16),int(v[1],16)) for v in
            (line.split() for line in command('nm','-S',elf).splitlines()) if v[-1] in storage]
    assert len(region)==4 and max(p+s for p,s in region)-min(p for p,_ in region)<=state+1
    loads=[r.split() for r in command('readelf','-lW',elf).splitlines() if r.strip().startswith('LOAD')]
    assert [r[6:-1] for r in loads]==[['R','E'],['RW']]
    assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
    ro=(int(loads[0][5],16)+4095)//4096*4096
    assert ro<=61568
    return dict(seed=seed,elf=sha(elf),fixtures=sha(data),stack=stack,clean=peak,ro=ro,
                sizes=sizes,loads=loads,supply_seconds=preparation,build_seconds=monotonic()-start-preparation)


def measure():
    assert Path.cwd().resolve()==LAB and not RAW.exists() and not RESULT.exists()
    command(sys.executable,'-B','-m','_tools.research_gate','--before','observer-minimum/027')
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
        raise SystemExit('Use python3 -B source.py --verify')
    measure()
