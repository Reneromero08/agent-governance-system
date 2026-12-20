"""Paired ordinary and guest instruction-count builds for two hard deadlines.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B dual.py --verify
"""
import os
import sys
import re
import runpy
import json
from pathlib import Path
from surprise_guest import (GATE,LAB,BOOT,HERE,LAUNCH,FLAGS,sha,bounds,command,check_instructions)

PLAN=GATE/'022.plan.json'
RESULT=GATE/'022.result.json'
RAW=HERE/'dual_boots.json'
PAIRS=HERE/'dual_pairs.json'
SEEDS=range(23311,23317)
SERVICE=('reply21 respond catch_up save_pack make_field rotated word_step read_words '
         'rewind_pack boundary make_tiles read_tiles read_live invoke advance22 advance21 tick update22 roll advance collapse origins live_step finish finish_tiles').split()
SOURCES=('dual.c dual_guest.py deadline.c deadline_guest.py surprise_guest.py surprise.c evolve.c late.c serial.h '
         'equal_stack.S defer_data.inc DUAL_PLAN.md ../observer_qemu/entry.S '
         '../observer_qemu/guest.ld ../../c_wall_2_multitape/catalytic_2026/geometry_causal/run.py').split()


def blocks(source,measured):
    # Count each straight-line segment once on entry. All calls return
    # normally. The meter saves EAX without changing flags or stack.
    ledger={}
    for name in SERVICE:
        start=source.index('\n'+name+':\n')+1
        end=source.index('.size',start)
        body=source[start:end].splitlines()
        rows=[]
        pending=[]
        sizes=[]
        def emit():
            if pending:
                size=len(pending)
                sizes.append(size)
                if measured:
                    rows.extend(['\tmovl %eax,spill','\tmovl meter,%eax',
                                 f'\tleal {size}(%eax),%eax','\tmovl %eax,meter','\tmovl spill,%eax'])
                rows.extend(pending)
                pending.clear()
        for line in body:
            s=line.strip()
            if not s or s.startswith('.p2align'):
                continue
            if s.endswith(':'):
                emit()
                rows.append(line)
                continue
            assert s[0].isalpha() and ';' not in s and not s.startswith(('loop','int','iret')),s
            assert not s.startswith('rep') or s.startswith('rep bsfl')
            if s.startswith(('call','jmp')) and not s.split()[1].startswith('.L'):
                assert s.split()[1] in SERVICE or (name=='invoke' and '*4(%eax)' in s),s
            pending.append(line)
            if s.startswith(('j','ret')):
                emit()
        emit()
        ledger[name]=sizes
        source=source[:start]+'\n'.join(rows)+'\n\t'+source[end:]
    return source,ledger


def build(work,seed):
    asm=work/'kernel.s'
    command(*FLAGS,'-DSEED='+str(seed),'-fstack-usage','-S',HERE/'dual.c','-o',asm)
    source=asm.read_text()+'\n'+(HERE/'equal_stack.S').read_text()
    stack={}
    for line in asm.with_suffix('.su').read_text().splitlines():
        fn,n,kind=line.split('\t')
        assert kind in ('static','dynamic,bounded')
        stack[fn.split(':')[-1]]=int(n)
    paths=bounds(stack)
    paths['bytes']=16+max(144+stack['expand'],153+max(stack[k] for k in ('initialize','live_step','read_live','origins','recover')))
    paths['update22']=16+153+stack['update22']
    assert max(paths.values())<=224 and sum(stack.values())<16384
    result=dict(seed=seed,stack=stack,paths=paths)
    for measured,key in enumerate(('ordinary','counted')):
        text,ledger=blocks(source,measured)
        if measured:
            assert ledger==result['ledger']
        result['ledger']=ledger
        file=work/(key+'.s')
        file.write_text(text)
        obj,elf=file.with_suffix('.o'),file.with_suffix('.elf')
        command(*FLAGS,'-c',file,'-o',obj)
        command(*FLAGS,'-nostdlib','-no-pie','-Wl,--gc-sections,--build-id=none','-T',BOOT/'guest.ld',
                '-Dguest=dual_guest',BOOT/'entry.S',obj,'-o',elf)
        loads=[r.split() for r in command('readelf','-lW',elf).splitlines() if r.strip().startswith('LOAD')]
        assert [r[6:-1] for r in loads]==[['R','E'],['RW']]
        assert all(int(r[2],16)+int(r[5],16)<=0x200000 for r in loads)
        ro=((int(loads[0][5],16)+4095)//4096)*4096
        assert int(loads[1][2],16)>=int(loads[0][2],16)+ro and ro<=61568,ro
        sized={r.split()[-1]:int(r.split()[1],16) for r in command('nm','-S',elf).splitlines() if len(r.split())==4}
        assert not {'guest','guest_017','stats'}&set(sized)
        assert [sized[k] for k in ('query','answer','src','kernel_stack','gate','meter','bill22')]==[24,8,8,352,32,4,11*(64+6*16)]
        disasm=command('objdump','-d','--no-show-raw-insn',elf).split('\n\n')
        if not measured:
            result['machine']=check_instructions(obj,elf)
            for name in ('advance22','update22','start21','advance21','reply21','undo21','initialize','expand','live_step','origins','read_live','recover'):
                block,=[r for r in command('objdump','-dr',obj).split('\n\n') if '<'+name+'>:' in r]
                refs=set(re.findall(r'R_386_32\s+([.\w]+)',block))
                assert all(k in {'kernel_stack','query','answer','.rodata.cst2','.rodata.gate'} or k.startswith('.text.') for k in refs),(name,refs)
                assert not (refs&{'query','answer'}) or name=='read_live'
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
        result[key]=dict(elf=sha(elf),assembly=sha(file),loads=loads,ro=ro)
    return result


def run():
    assert Path.cwd().resolve()==LAB and not RAW.exists() and not RESULT.exists()
    command(sys.executable,'-B','-m','_tools.research_gate','--before','observer-minimum/022')
    assert sha(LAUNCH)=='d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631'
    launcher=runpy.run_path(str(LAUNCH))
    root=Path(os.environ['AGS_LAB_SCRATCH']).resolve()
    assert root==Path(os.environ['TMPDIR']).resolve() and command('findmnt','-no','FSTYPE','-T',root)=='ext4'
    data=dict(sources={f:sha(HERE/f) for f in SOURCES},gcc=command('gcc','--version').splitlines()[0],
              qemu=command('qemu-system-x86_64','--version').splitlines()[0],boots=[])
    for seed in SEEDS:
        work=root/str(seed)
        work.mkdir(exist_ok=True)
        b=build(work,seed)
        data['boots'].append(b)
    for b in data['boots']:
        work=root/str(b['seed'])
        for key in ('ordinary','counted'):
            elf=work/(key+'.elf')
            assert sha(elf)==b[key]['elf']
            serial,seconds=launcher['boot'](work,elf)
            b[key].update(serial=serial,seconds=seconds)
            RAW.write_text(json.dumps(data,indent=2)+'\n')
            print(b['seed'],key,seconds,flush=True)
            assert serial.splitlines()[-1]=='PASS'


if __name__=='__main__':
    if not __debug__ or sys.argv[1:]!=['--measure']:
        raise SystemExit('Use python3 -B dual.py --verify')
    run()
