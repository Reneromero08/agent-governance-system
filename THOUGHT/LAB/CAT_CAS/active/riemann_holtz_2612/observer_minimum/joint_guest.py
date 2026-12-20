"""Paired ordinary and guest instruction-count builds for two hard deadlines.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B joint.py --verify
"""
import os
import sys
import re
import runpy
import json
from pathlib import Path
from surprise_guest import (GATE,LAB,BOOT,HERE,LAUNCH,FLAGS,sha,command)

PLAN=GATE/'023.plan.json'
RESULT=GATE/'023.result.json'
RAW=HERE/'joint_boots.json'
PAIRS=HERE/'joint_pairs.json'
SEEDS=range(24541,24547)
import dual_guest as scalar
from joint_lanes import assembly,header
SERVICE='move23 advance23 invoke read23 reply23 finish23'.split()
SOURCES=(*scalar.SOURCES,'joint.c','joint_guest.py','joint_lanes.py','JOINT_PLAN.md')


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
    (work/'locations.inc').write_text(header())
    command(*FLAGS,'-I',str(work),'-DSEED='+str(seed),'-fstack-usage','-S',HERE/'joint.c','-o',asm)
    source=asm.read_text()+'\n'+(HERE/'equal_stack.S').read_text()+assembly()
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
        result[key]=dict(elf=sha(elf),assembly=sha(file),loads=loads,ro=ro)
    return result


def run():
    assert Path.cwd().resolve()==LAB and not RAW.exists() and not RESULT.exists()
    command(sys.executable,'-B','-m','_tools.research_gate','--before','observer-minimum/023')
    assert sha(LAUNCH)=='d27faabbd88166b685d98f3fe3a692546528dbe9a2f8567c9750490ad09fe631'
    launcher=runpy.run_path(str(LAUNCH))
    root=Path(os.environ['AGS_LAB_SCRATCH']).resolve()
    assert root==Path(os.environ['TMPDIR']).resolve() and command('findmnt','-no','FSTYPE','-T',root)=='ext4'
    data=dict(sources={f:sha(HERE/f) for f in SOURCES},gcc=command('gcc','--version').splitlines()[0],
              qemu=command('qemu-system-x86_64','--version').splitlines()[0],boots=[])
    for seed in SEEDS:
        item=dict(seed=seed)
        for variant,build_fn in [('vector',build),('scalar',scalar.build)]:
            work=root/(str(seed)+variant)
            work.mkdir(exist_ok=True)
            item[variant]=build_fn(work,seed)
        data['boots'].append(item)
    for item in data['boots']:
        for variant in (('vector','scalar') if item['seed']%2 else ('scalar','vector')):
            b=item[variant]
            work=root/(str(item['seed'])+variant)
            for key in ('ordinary','counted'):
                elf=work/(key+'.elf')
                assert sha(elf)==b[key]['elf']
                serial,seconds=launcher['boot'](work,elf)
                b[key].update(serial=serial,seconds=seconds)
                RAW.write_text(json.dumps(data,indent=2)+'\n')
                print(b['seed'],variant,key,seconds,flush=True)
                assert serial.splitlines()[-1]=='PASS'


if __name__=='__main__':
    if not __debug__ or sys.argv[1:]!=['--measure']:
        raise SystemExit('Use python3 -B joint.py --verify')
    run()
