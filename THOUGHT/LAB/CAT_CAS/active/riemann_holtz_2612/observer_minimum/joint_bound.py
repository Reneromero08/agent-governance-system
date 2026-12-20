"""Check guest work bounds independently of the injected segment counter.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B joint_bound.py
"""
import json
import sys
import os
from pathlib import Path
from joint_guest import HERE,RAW,sha,SERVICE,command
from deadline import requests

PATHS=HERE/'joint_paths.json'


def capture(elf):
    sizes={r.split()[-1]:int(r.split()[1],16) for r in command('nm','-S',elf).splitlines() if len(r.split())==4}
    parts=command('objdump','-d','--no-show-raw-insn',elf).split('\n\n')
    funcs={}
    for k in SERVICE:
        p,=[r for r in parts if '<'+k+'>:' in r]
        start=int(p.split()[0],16)
        funcs[k]=[r.strip() for r in p.splitlines()[1:] if int(r.split(':')[0],16)<start+sizes[k]]
    return funcs


def save():
    binaries=[]
    for b in json.loads(RAW.read_text())['boots']:
        elf=Path(os.environ['TMPDIR'])/(str(b['seed'])+'vector')/'ordinary.elf'
        assert sha(elf)==b['vector']['ordinary']['elf']
        binaries.append(sha(elf))
        paths=capture(elf)
        if len(binaries)==1:
            first=paths
        assert paths==first
    with PATHS.open('x') as out:
        out.write(json.dumps(dict(elf=binaries,functions=paths),indent=2)+'\n')


def walker(lines):
    index={int(row.split(':')[0],16):i for i,row in enumerate(lines)}
    events={}
    for i,row in enumerate(lines):
        op,*args=row.split()[1:]
        if op.startswith('j'):
            events[i]=(op,index[int(args[0],16)])
        if op=='ret':
            events[i]=(op,None)
    def execute(choices):
        # Calls are counted here, their target bodies separately.
        choices=iter(choices)
        pc=steps=0
        while steps<20000:
            steps+=1
            if pc in events:
                op,to=events[pc]
                if op=='ret':
                    assert not list(choices)
                    return steps
                if op=='jmp' or next(choices):
                    pc=to
                    continue
            pc+=1
        raise AssertionError('unexpected path')
    return execute


def loop(length):
    return [True]*(length-1)+[False]


def limits(fns,rotate):
    invoke=fns['invoke']([])
    advance=fns['advance23']([True])+invoke
    def movement(layer,rebase):
        branch=[layer!=0]
        if layer==0:
            branch.append(not rebase)
            if rebase:
                branch+=loop(8)
        branch.append(rotate)
        if not rotate:
            for special in (3,4,5):
                branch.append(special==layer)
                if layer==special:
                    break
        return advance+fns['move23'](branch+loop(4))
    steps=[movement(i,True) for i in range(6)]
    no_shift=movement(0,False)
    assert steps[0]>=no_shift
    start=fns['advance23']([False])
    end=fns['finish23']([])
    upper=start+7*sum(steps)+end

    def service(kind,pop):
        branch=[not rotate,kind==0]
        if kind:
            branch.append(kind==1)
            for i,k in enumerate(pop):
                branch.append(k==0)
                if k:
                    branch+=loop(k)
                branch.append(i<7)
        return fns['reply23']([])+invoke+fns['read23'](branch)

    maxima=[service(k,[16]*8) for k in range(3)]
    # Across the eight columns the only conditional edges for a mask
    # are skip-empty and repeat-after-clearing-one-set-bit. Verify the
    # additive path length for every possible population of each column.
    lookup={}
    for kind in (1,2):
        base=service(kind,[0]*8)
        extra=[]
        for count in range(17):
            variations=[service(kind,[0]*i+[count]+[0]*(7-i))-base for i in range(8)]
            assert len(set(variations))==1
            extra.append(variations[0])
        assert extra==sorted(extra) and base+8*extra[16]==maxima[kind]
        lookup[kind]=(base,extra)
    def reply(kind,masks):
        if kind==0:
            return maxima[0]
        base,extra=lookup[kind]
        return base+sum(extra[m.bit_count()] for m in masks)
    print('rotate' if rotate else 'fixed','start',start,'layers',steps,'unshifted',no_shift,
          'finish',end,'interval upper',upper,'reply maxima',maxima)
    assert upper<=10000 and max(maxima)<=5000
    return upper,max(steps),reply


def audit():
    raw=json.loads(RAW.read_text())
    saved=json.loads(PATHS.read_text())
    assert saved['elf']==[b['vector']['ordinary']['elf'] for b in raw['boots']]
    funcs={k:walker(saved['functions'][k]) for k in SERVICE}
    bounds=[limits(funcs,i) for i in (False,True)]
    for b in raw['boots']:
        measured=b['vector']['counted']['serial'].splitlines()
        predicted={}
        for job in range(112):
            for law,ctrl,t,kind,point,masks in requests(b['seed'],64,job):
                for i,(_,_,reply) in enumerate(bounds):
                    key=(law,ctrl,i)
                    predicted[key]=max(predicted.get(key,0),reply(kind,masks))
        for (law,ctrl,i),value in predicted.items():
            row=list(map(int,measured[2+law*3+i].split()))
            step,span,reply=[(row[x-1]<<32)+row[x] for x in range(18+12*ctrl,27+12*ctrl,4)]
            assert reply==value and span<=bounds[i][0] and step<=bounds[i][1]
        assert len(predicted)==20
    print('All vector reply peaks match independent ordinary-code paths')


if __name__=='__main__':
    if not __debug__ or sys.argv[1:] not in ([],['--capture']):
        raise SystemExit('Use python3 -B joint_bound.py')
    if sys.argv[1:]:
        save()
    audit()
