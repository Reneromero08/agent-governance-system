"""Check exact reads, mutation rejection and retention outside the fitting path.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_support.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use measured dependence to revise the inherited writer and generate smaller searches
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed response banks and finite deterministic observers with certified group tests
"""
from random import Random
from sys import argv
from evidence import check,source,seal,take,ident
from region_cold import latest as previous,MODEL as PARENT
from verify_reader import read,theorem
from horizon_writer import banks,undo,response
from extend_writer import locked,projection,retained,decode,digits
from revise_writer import rows
from support_probe import intervene,indices,learn

MODEL = '913c8405baa8286f32c6f70702fd5605e3cc5739bcbd2091ae2757061c49c06f'
TRAIN = 'b9fda23315da4d06f48a1696dfaadee803ebfe016e926d18fed5718935366de5'
LAW = '630f1d1a08a2ab63f779e0a4e59cab85e830066353b89f3ecc6d25a7c6e7a9a9'


def latest():
    return read(34,MODEL,PARENT)


def trace(i,row,goal):
    touched = set()
    class Record(list):
        def __getitem__(self,index):
            touched.add(index)
            return super().__getitem__(index)
    check(decode(i,Record(row))==goal,'Incorrect decoded instruction')
    return sorted(touched)


def audit(stage,model,study,parent,loader,old):
    packet = take('reader%d.holo'%stage,model)
    discovery = take('discover%d.holo'%stage,study)
    net,reader = loader()
    before,prior = old()
    event = discovery['event']
    stamp = event['write']
    check(discovery['reader']==model and event['origin']==packet['origin']==parent
          and event['inputs']==source(*event['inputs']) and ident(event)==packet['trial']
          and reader==prior+[event['program']] and packet['state']==stamp['state']==ident(net.export()),
          'Incorrect lineage')
    check(undo(net,packet['journal']).export()==before.export() and
          ident(before.export())==stamp['old'] and ident(packet['journal'])==stamp['journal']
          and locked(net)==locked(before)==stamp['owner'] and
          retained(projection(before),net)==stamp['retained'],'Incorrect rollback or retention')
    expected = list(range(640))
    raw = rows(net,stage)
    for i in range(33,stage+1):
        active = trace(i,raw[i-23],reader[i])
        log = next(t for t in stamp['tests'] if t['stage']==i)
        check(active==log['observed'],'Incorrect inferred dependencies')
        for arm,seq in log['traces'].items():
            for subset,out in seq:
                check(bool(out)==any(subset>>t&1 for t in active),'Incorrect group response')
        if i<stage:
            expected.extend((i-23)*64+j for j in active)
    views = banks(stage-1)
    diff = (response(before,views)-response(net,views)).abs()
    idle = sorted(set(range(len(diff)))-set(expected))
    peak = float(diff[expected].max())
    check(expected==stamp['protected'] and stamp['peak']==peak.hex() and peak<3.e-12
          and idle==stamp['inactive'] and stamp['movement']==[float(q).hex() for q in diff[idle]],
          'Undisclosed change')
    # Every read digit must detect a one-unit error. Joint changes in
    # every unread position must leave the recovered program untouched.
    rejected = silent = 0
    rng = Random(353492+stage)
    for i,row in enumerate(raw,23):
        reads = trace(i,row,reader[i])
        for j in reads:
            damaged = row[:]
            damaged[j] = round(damaged[j])^1
            try:
                decode(i,damaged)
            except ValueError:
                rejected += 1
            else:
                raise ValueError('Silent corruption')
        for _ in range(8):
            y = [v if j in reads else rng.uniform(-9,9) for j,v in enumerate(row)]
            check(decode(i,y)==reader[i],'Inconsistent decoder read')
            silent += 1
    recap = dict(rollback=stamp['old'],retained=stamp['retained'],protected=[len(expected),peak.hex()],
                 rejected=rejected,silent=silent,idle=len(idle))
    return net,reader,event,recap


def main(mode):
    net,reader,event,recap = audit(34,MODEL,TRAIN,PARENT,latest,previous)
    samples = []
    for t in event['study']['tests']:
        i = t['view']
        a = trace(i,digits(i,reader[i]),reader[i])
        check(sum(1<<j for j in a)==t['support'] and
              t['log']==[[1<<j,int(j in a)] for j in range(64)],'Invalid practice')
        samples.append((64,t['support']))
    check([t['view'] for t in event['study']['tests']]==list(range(23,33)) and
          learn(samples)==(reader[34],event['study']['learning']),'Unreproducible synthesis')
    tests = []
    for length in range(1,14):
        goal = [(31*j+61*length)%256 for j in range(length)]
        row = digits(34,goal)
        a = trace(34,row,goal)
        bills = {}
        for arm in ('singleton','binary','double','learned'):
            mask,log = intervene(decode,34,row,reader[34],arm)
            check(indices(mask)==a,'Incorrect intervention result')
            bills[arm] = len(log)
        tests.append(dict(length=length,reads=a,bills=bills))
    record,lock = theorem('SupportLaw',LAW,['edits','replay','separate'],
                          ('obs a \u2260 obs b','obs a = obs b'))
    print('retention',recap,'lengths',{k:sum(t['bills'][k] for t in tests) for k in bills},
          record['status'],flush=True)
    seal('rule34.holo',mode,dict(reader=MODEL,fit=TRAIN,audit=recap,tests=tests,law=record,lock=lock,
         inputs=source('support_cold.py','support_probe.py','verify_reader.py','revise_writer.py')))


if __name__=='__main__':
    main(argv[1])
