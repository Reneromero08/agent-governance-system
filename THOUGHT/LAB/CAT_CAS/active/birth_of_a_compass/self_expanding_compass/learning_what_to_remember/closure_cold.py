"""Audit the inherited program and its inference about single-name omissions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_closure.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recognize uniqueness by studying the inherited sensor model
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed noiseless anonymous devices with one binary answer per query
"""
from sys import argv
from evidence import ROOT,check,seal,take,digest,source,ident
from sensor_cold import TWENTY,twenty
from reborn import audit,recover
from certify import proof,extract_locked_skeleton,verify_repair_preserves_lock

READER = '2b773559099c835e5ee2de6dab576224bc56dde8b37a03bc6d14bab6fa8f93dd'
FIT = '3c3d613bae9081d9eaf630da74402afaee6fd84d10cbe7f92e765d197a1ac4da'
LAW = 'a7b7eba28717d9b54866682ead6c67266a2f3a9373b1869cf1a41bf50823bd23'


def twenty_one():
    return recover(21,READER,TWENTY)


def historical(mode):
    event = take('discover21.holo',FIT)['event']
    check(source(*event['inputs'])==event['inputs'],'Changed inputs')
    history = audit(21,READER,TWENTY,'discover21.holo',FIT,twenty)
    seal('retention21.holo',mode,dict(history=history,
                                      inputs=source('closure_cold.py','closure_history.py')))


def main(mode):
    import sensor_cold
    sensor_cold.main('check')
    _,reader = twenty_one()
    check(reader[20][:2]==[4,6] and reader[21]==[0,3,0,2,0,1,3,2],
          'Different learned operations')
    path = ROOT/'EraseOne.lean'
    text = path.read_text()
    skeleton,lock = extract_locked_skeleton(text)
    check(digest(path.read_bytes())==LAW and skeleton.count('PROOF_SLOT:')==4
          and verify_repair_preserves_lock(skeleton,text)[0] and not
          verify_repair_preserves_lock(skeleton,text.replace('absent :','changed :'))[0],
          'Invalid theorem identity')
    required = ['EraseOne.'+x for x in ('maximal','alternate','unique','necessary')]
    record = proof(path,required)
    check(record['status']=='lean_kernel_verified' and record['sha256']==LAW and
          record['dependencies']=={k:[] for k in required},'Proof failed')
    print(record['dependencies'],flush=True)
    seal('closure_law.holo',mode,dict(reader=ident(reader),lock=lock,proof=record,
                                     inputs=source('closure_cold.py')))


if __name__=='__main__':
    main(argv[1])
