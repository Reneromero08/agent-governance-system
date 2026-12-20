"""Replay guest output signatures by reverse subtraction and verify paired costs.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B reverse_audit.py
"""
from pathlib import Path
import hashlib
import json
from statistics import median
import sys

HERE=Path(__file__).resolve().parent
GATE=HERE.parents[3]/'_research/gates/observer-minimum'
raw=HERE/'reverse_boots.json'
costs=json.loads((HERE/'reverse_costs.json').read_bytes())
receipt=json.loads((GATE/'011.result.json').read_bytes())
pairs=HERE/'reverse_pairs.json'
assert hashlib.sha256(pairs.read_bytes()).hexdigest()==receipt['sha256']
assert receipt['limits'].endswith(hashlib.sha256(raw.read_bytes()).hexdigest())
assert json.loads(pairs.read_bytes())['plan_sha256']==hashlib.sha256((GATE/'011.plan.json').read_bytes()).hexdigest()


def generator(x):
    while True:
        x^=(8192*x)%2**32
        x^=x//131072
        x^=(32*x)%2**32
        yield x


def playback(seed,n,local):
    stream=generator(seed+n*17+local*89)
    trace=2166136261
    last=moved=0
    for job in range(64):
        steps=[next(stream)%7-3 if local else next(stream)&255 for _ in range(n)]
        d=next(stream)&255
        z=(sum(steps)+d)&255
        moved+=z!=d
        y=(z-d)&255
        for v in steps[::-1]:
            x=(z-d)&255
            y=(3*y+x+2)>>2
            trace=((trace^(y<<8|x))*16777619)%2**32
            z=(z-v)&255
        assert z==d
        last+=steps[0]!=0
    return [trace,0,0,64,last,moved]


def main():
    # For each displacement, decode and rollback commute on every possible byte.
    for d in range(256):
        for z in range(256):
            x=(z-d)%256
            for step in range(256):
                assert (((z-step)&255)-d)&255 == (x-step)&255
    jobs=samples=badlast=moved=0
    names=['scalar','eight','packed','fast','checkpoints','each','blocks']
    output=['# Reverse playback timing ledger','','FRAME: calibration',
            'CARRIER: catalytic_tape','REPRO: python3 -B reverse_audit.py',
            'Research-Gate: diagnostic timing ledger for trial 011','',
            'Medians over six boots in guest ticks per job. Audited time is the',
            'median of paired sums. The other two columns have separate medians.',
            'Every row uses 64 jobs per boot. See [interpretation](REVERSE.md).','']
    observations={key:[] for key in costs}
    boots=json.loads(raw.read_bytes())['boots']
    assert len(boots)==6
    for seed,boot in enumerate(boots,11231):
        assert seed==boot['seed']
        head,*rows,tail=boot['serial'].splitlines()
        assert (head,tail,len(rows))==('OK','PASS',4)
        for row in rows:
            n,local,count,*nums=map(int,row.split())
            assert count==64 and len(nums)==34
            assert nums[-6:]==playback(seed,n,local)
            jobs+=count
            samples+=n*count
            badlast+=nums[-2]
            moved+=nums[-1]
            key=f"11231-11236-{n}-"+['uniform','local'][local]
            observations[key].append([nums[i]*2**32+nums[i+1] for i in range(0,28,2)])
    for key,rows in observations.items():
        assert len(rows)==6
        def summarize(t):
            return min(t[5:])/min(t[:5]),min(t[5:])/t[4]
        times=[r[::2] for r in rows]
        total=[[a+b for a,b in zip(r[::2],r[1::2])] for r in rows]
        for field,series in [('ratios',times),('audited',total)]:
            assert [summarize(t)[0] for t in series]==costs[key][field]
        assert [summarize(t)[1] for t in times]==costs[key]['vs_checkpoint']
        assert all(t[5]<t[6] and min(t[:4])<t[5]<t[4] for t in times)
        print(key,'including checks, wins against checkpoint and direct',
              sum(summarize(t)[1]<1 for t in total),sum(summarize(t)[0]<1 for t in total))
        output.extend(['## '+key,'','| Method | Job | Check | Audited |','|---|---:|---:|---:|'])
        for j,name in enumerate(names):
            v=[median(r[j*2] for r in rows)/64,median(r[j*2+1] for r in rows)/64,
               median(t[j] for t in total)/64]
            assert v==[costs[key]['arms'][name][f] for f in ('ticks','audit','audited_total')]
            output.append('| '+name+' | '+' | '.join(f'{x:,.1f}' for x in v)+' |')
        output.extend(['','| Seed | Tape / direct | Tape / checkpoint | Audited tape / direct |',
                       '|---|---:|---:|---:|'])
        for seed,(t,a) in enumerate(zip(times,total),11231):
            direct,ck=summarize(t)
            output.append(f'| {seed} | {direct:.4f} | {ck:.4f} | {summarize(a)[0]:.4f} |')
        output.append('')
    print(jobs,'jobs',samples,'samples per method',badlast,'last residues',moved,'nonzero endpoints')
    table=HERE/'REVERSE_TABLES.md'
    text='\n'.join(output)
    if sys.argv[1:]==['--write']:
        with table.open('x') as stream:
            stream.write(text)
    else:
        assert not sys.argv[1:] and table.read_text()==text


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Use python3 -B reverse_audit.py')
    main()
