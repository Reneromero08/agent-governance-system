"""Build the looped and compiled pair schedules with complementary order.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B flags.py --verify
"""
import json
import os
import re
import runpy
import sys
import time
from pathlib import Path
from joint_guest import (GATE,LAB,BOOT,HERE,LAUNCH,FLAGS,sha,command,blocks,SERVICE,
                         SOURCES as PREVIOUS,header)
from joint_bound import capture
from flags_lanes import GENERATORS,verify_flags

PLAN=GATE/'025.plan.json'
RESULT=GATE/'025.result.json'
RAW=HERE/'flags_boots.json'
PAIRS=HERE/'flags_pairs.json'
SEEDS=range(26981,26987)
SOURCES=(*PREVIOUS,'joint_bound.py','tight_lanes.py','flags_guest.py','flags_lanes.py','FLAGS_PLAN.md')
FAMILIES=tuple(GENERATORS)


def build(work,seed,family,reverse):
    # Keep the solver and all inputs byte-for-byte identical. Change
    # only the first tested arm of each pair in the harness.
    harness=(HERE/'joint.c').read_text()
    mode='int mode=(job+SEED+(SEED%2?1:2-1)*i+ctrl)%2;'
    assert harness.count(mode)==1
    # Equal-length immediates keep the following code at the same addresses.
    harness=harness.replace(mode,mode+' __asm__ volatile("xorl $'+str(reverse)+',%0":"+r"(mode)::"cc");')
    (work/'harness.c').write_text(harness)
    variant=GENERATORS[family]
    asm=work/'kernel.s'
    (work/'locations.inc').write_text(header())
    command(*FLAGS,'-I',str(work),'-I',str(HERE),'-DSEED='+str(seed),'-fstack-usage','-S',work/'harness.c','-o',asm)
    source=asm.read_text()+'\n'+(HERE/'equal_stack.S').read_text()+variant()
    stack={}
    for line in asm.with_suffix('.su').read_text().splitlines():
        fn,n,kind=line.split('\t')
        assert kind in ('static','dynamic,bounded')
        stack[fn.split(':')[-1]]=int(n)
    paths=dict(setup=16+max(24+stack['prepare']+stack['advance'],48+stack['prepare']+stack['make_field'],
                            136+stack['rotated'],136+stack['convert23']),
               read=16+136+stack['read23'],vector=136+64+16+4,
               inverse=16+max(136+stack['collapse'],24+stack['undo']+stack['restore']+stack['advance']))
    assert max(paths.values())<=224 and sum(stack.values())<16384
    result=dict(seed=seed,stack=stack,paths=paths)
    for measured,key in enumerate(('ordinary',) if reverse else ('ordinary','counted')):
        text,ledger=blocks(source,measured)
        if measured:
            assert ledger==result['ledger']
        result['ledger']=ledger
        file=work/(key+'.s')
        file.write_text(text)
        obj,elf=file.with_suffix('.o'),file.with_suffix('.elf')
        command(*FLAGS,'-c',file,'-o',obj)
        command(*FLAGS,'-nostdlib','-no-pie','-Wl,--gc-sections,--build-id=none','-T',BOOT/'guest.ld',
                '-Dguest=joint_guest',BOOT/'entry.S',obj,'-o',elf)
        loads=[r.split() for r in command('readelf','-lW',elf).splitlines() if r.strip().startswith('LOAD')]
        assert [r[6:-1] for r in loads]==[['R','E'],['RW']]
        assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
        ro=((int(loads[0][5],16)+4095)//4096)*4096
        assert int(loads[1][2],16)>=int(loads[0][2],16)+ro and ro<=61568,ro
        sized={r.split()[-1]:int(r.split()[1],16) for r in command('nm','-S',elf).splitlines() if len(r.split())==4}
        assert not {'guest','guest_017','deadline_guest','dual_guest','stats'}&set(sized)
        assert [sized[k] for k in ('query','answer','src','kernel_stack','locations','meter','bill22')]==[24,8,8,352,768,4,11*(64+6*16)]
        disasm=command('objdump','-d','--no-show-raw-insn',elf).split('\n\n')
        if not measured:
            blocks_obj=command('objdump','-dr',obj).split('\n\n')
            refs={}
            for name in ('start23','convert23','advance23','reply23','read23','finish23','undo23',
                         'move23','prepare','advance','make_field','make_flat','make_keys','make_tiles',
                         'rotated','collapse','undo','restore'):
                block,=[r for r in blocks_obj if '<'+name+'>:' in r]
                used=sorted(set(re.findall(r'R_386_(?:PC)?32\s+([.\w]+)',block)))
                allowed={'kernel_stack','invoke','move23','.rodata.locations','.rodata.lanes',
                         '.rodata.stripes','.rodata.counts','.rodata.all8','.rodata.all4',
                         '.rodata.weighted','.rodata.top4','.rodata.top8','.rodata.cst2'}
                if name=='prepare':
                    allowed.add('src')
                if name=='read23':
                    allowed.update(('query','answer'))
                assert all(k in allowed or k.startswith('.text.') for k in used),(name,used)
                refs[name]=used
            result['machine']=refs
        vec,=[r for r in disasm if '<move23>:' in r]
        assert set(re.findall(r'%xmm(\d+)',vec))==set('0123')
        assert not re.search(r'\b(push|pop|call|enter)\w*\b',vec)
        assert all('%xmm' not in r for r in disasm if '<move23>:' not in r)
        for name,sizes in ledger.items():
            part,=[r for r in disasm if '<'+name+'>:' in r]
            targets=set(re.findall(r'(?:call|jmp)\s+\w+ <(\w+)>',part))
            assert targets<=set(SERVICE),(name,targets)
            assert len(re.findall(r'\s(?:call|jmp)\s+\*',part))==int(name=='invoke')
            # Exclude any trailing alignment between linked functions.
            addr=int(part.split()[0],16)
            ins=[r.strip().split()[1] for r in part.splitlines()[1:] if int(r.split(':')[0],16)<addr+sized[name]]
            assert len(ins)==sum(sizes)+5*measured*len(sizes),(name,len(ins),sum(sizes),measured)
            if measured:
                i=0
                for count in sizes:
                    assert ins[i:i+5]==['mov','mov','lea','mov','mov']
                    i+=5+count
        result[key]=dict(elf=sha(elf),assembly=sha(file),loads=loads,ro=ro,code=sized['move23'])
    return result


def run():
    assert Path.cwd().resolve()==LAB and not RAW.exists() and not RESULT.exists()
    command(sys.executable,'-B','-m','_tools.research_gate','--before','observer-minimum/025')
    assert sha(LAUNCH)=='d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631'
    verify_flags()
    launcher=runpy.run_path(str(LAUNCH))
    root=Path(os.environ['AGS_LAB_SCRATCH']).resolve()
    assert root==Path(os.environ['TMPDIR']).resolve() and command('findmnt','-no','FSTYPE','-T',root)=='ext4'
    data=dict(sources={f:sha(HERE/f) for f in SOURCES},gcc=command('gcc','--version').splitlines()[0],
              qemu=command('qemu-system-x86_64','--version').splitlines()[0],boots=[])

    data['functions']={}
    started=time.monotonic()
    for seed in SEEDS:
        item=dict(seed=seed)
        for family in FAMILIES:
            pair=item[family]=[]
            for reverse in (0,1):
                work=root/f'{seed}-{family}-{reverse}'
                work.mkdir(exist_ok=True)
                b=build(work,seed,family,reverse)
                # The ordinary solver must be the same in both orders.
                paths=capture(work/'ordinary.elf')
                assert data['functions'].setdefault(family,paths)==paths
                pair.append(b)
        data['boots'].append(item)
    data['build_and_checks_seconds']=time.monotonic()-started
    for item in data['boots']:
        seed=item['seed']
        for family in (FAMILIES if seed%2 else FAMILIES[::-1]):
            for reverse,key in ((seed%2,'ordinary'),(1-seed%2,'ordinary'),(0,'counted')):
                work=root/f'{seed}-{family}-{reverse}'
                b=item[family][reverse][key]
                elf=work/(key+'.elf')
                assert sha(elf)==b['elf']
                serial,seconds=launcher['boot'](work,elf)
                b.update(serial=serial,seconds=seconds)
                RAW.write_text(json.dumps(data,indent=2)+'\n')
                print(seed,family,reverse,key,seconds,flush=True)
                assert serial.splitlines()[-1]=='PASS'


if __name__=='__main__':
    if not __debug__ or sys.argv[1:]!=['--measure']:
        raise SystemExit('Use python3 -B flags.py --verify')
    run()
