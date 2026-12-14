"""Rebuild the inferred transition system from the restricted weight block.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_reliability.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer the reliability of observations and change the next probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed anonymous devices and finite corruption languages, distinct probes
"""
from sys import argv
from evidence import check,take,digest,source,seal,ident,ROOT
from closure_cold import twenty_one,READER
from short_write import (torch,live,parent,read,address,decode,digits,
                         windows,instructions,reopen,lock)
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock
from error_language import step

NEW = '0589b02d866e20ea30342b0c9dbf7e97beabbb81de1f954949820052082c07e6'
FIT = 'ba16806431ea9d3d1083e08d0eb8bb6cd8034ac484f11daf5ba2e496fab55c82'
LAW = '39889799bfacf077bac144dacb5c283705b7bfa6152292f8483aaa523ad1799a'


def current():
    packet = take('reader22.holo',NEW)
    check(packet['stage']==22 and packet['origin']==READER and
          packet['state']==ident(packet['weights']),'Invalid ancestry')
    net = reopen(packet['weights'])
    return net,read(net)


def history(mode):
    net,code = current()
    before,prior = twenty_one()
    packet = take('reader22.holo',NEW)
    fit = take('discover22.holo',FIT)
    event,writer = fit['event'],fit['write']
    check(source(*event['inputs'])==event['inputs'] and ident(event)==packet['trial'] and
          event['code']==code[-1] and fit['origin']==READER and fit['pin']==NEW and
          code[:-1]==prior and ident(prior)==event['previous']==writer['earlier'] and
          lock(net)==lock(before)==writer['locked'] and writer['installed']==packet['state'],
          'Broken provenance')
    restored = reopen(before.export())
    check(ident(restored.export())==writer['ancestor']==writer['rollback'] and
          instructions(restored,21)==prior and restored.export()==before.export(),'Lost parent')
    legacy,prompts = parent.legacy()
    with torch.no_grad():
        ref = live.Aperture.reopen(legacy)
        values = torch.cat([live.access.observe(ref,q,v) for v,q in prompts])
        old = (parent.legacy_read(net,prompts)-values).abs()
        previous = windows(21)
        other = (parent.fresh_read(before,previous)-parent.fresh_read(net,previous)).abs()
    check(len(old)==1325 and len(other)==1344 and max(old.max(),other.max())<3e-12,'Old drift')
    errors = [t.max().item().hex() for t in (old,other)]
    print('retained',len(old),len(other),errors,flush=True)
    seal('retention22.holo',mode,dict(errors=errors,legacy=len(old),inherited=len(other),
             reader=NEW,programs=ident(code),rollback=writer['rollback'],lock=lock(net),
             inputs=source('reliable_cold.py','reliable_history.py')))


def check_format():
    total = 0
    for length in range(1,14):
        keep = address(22,length)
        check(keep==list(range(8+4*length))+list(range(60,64)),'Missing payload or header')
        for pos in range(length):
            for v in range(256):
                code = [(j*63+length)%256 for j in range(length)]
                code[pos] = v
                original = digits(22,code)
                values = [d if i in keep else 12.5 for i,d in enumerate(original)]
                check(decode(22,values)==code,'Lost byte')
                total += 1
    rejected = 0
    row = digits(22,[1,2,2,0])
    for idx in address(22,4):
        broken = list(row)
        broken[idx] ^= 1
        try:
            decode(22,broken)
        except ValueError:
            rejected += 1
    check(rejected==28,'Corruption accepted')
    return [total,rejected]


def main(mode):
    import closure_cold
    closure_cold.main('check')
    _,reader = current()
    check([[step(reader[22],s,b) for b in (0,1)] for s in (0,1,2)]
          ==[[0,0],[1,2],[2,0]],'Different learned law')
    path = ROOT/'Reliability.lean'
    text = path.read_text()
    skeleton,guard = extract_locked_skeleton(text)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==4 and
          verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('<= 1','<= 2'))[0],'Proof lock')
    required = ['Reliability.'+v for v in ('independent','linked','exhausted','admissible')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          record['dependencies']=={k:[] for k in required},'Proof obligations failed')
    tests = check_format()
    print(record['dependencies'],tests,flush=True)
    seal('reliability_law.holo',mode,dict(reader=ident(reader),proof=record,lock=guard,
         format=tests,inputs=source('reliable_cold.py','short_write.py')))


if __name__=='__main__':
    main(argv[1])
