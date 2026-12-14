"""Audit the ninth instruction and verify the local relay law in Lean.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_relay.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, compose reversible preparations at a certified observation limit
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated relays with a supplied source coupling
"""
from sys import argv

from archive import emit,ident,load,check,digest,HERE
from cold import reader,READERS
from slots_new import instructions,reopen
from recover_menu import compare
from CAT_CAS._lib.compass_verification import proof
from FORMALGEN.formalgen import extract_locked_skeleton,verify_repair_preserves_lock

NINTH = '4ed1a6d556446bc610b6914b0f02f0db641fdec8eaa61081e67f25f993c15068'
FIT = '202a2304961533601320e7782f0f92547ee50911b62ce253064f4b72ad0d8a38'
LEAN = '7bd14e721ab920850b2020f9cb2e6a672b23e7a4f92cd5879076f32d2eda9edd'


def recover():
    packet = load('reader9.holo',NINTH)
    check(packet['stage']==9 and packet['origin']==READERS[8] and
          packet['state']==ident(packet['weights']),'Wrong starting state')
    net = reopen(packet['weights'])
    return net,instructions(net,9)


def certify(mode):
    net,program = recover()
    older = compare(net,*reader(),9)
    packet = load('calibration.holo',FIT)
    check(packet['pin']==NINTH and ident(packet['event'])==load('reader9.holo',NINTH)['trial']
          and packet['event']['program']==program[-1] and
          packet['write']['rollback']==packet['write']['ancestor']==older['ancestor'] and
          packet['write']['installed']==ident(net.export()),'Different write')
    path = HERE/'Relay.lean'
    src = path.read_text()
    skeleton,lock = extract_locked_skeleton(src)
    check(digest(path.read_bytes())==LEAN and skeleton.count('PROOF_SLOT:')==5,'Statements changed')
    check(verify_repair_preserves_lock(skeleton,src)[0] and
          not verify_repair_preserves_lock(skeleton,src.replace('(!x)','(x)'))[0],'Weak lock')
    log = proof(path,['Relay.'+s for s in ('forward','backward','reset','alias','sealedPair')])
    check(log['status']=='lean_kernel_verified' and log['sha256']==LEAN,'Lean')
    check(program[-1][3:]==[0,1,0,1] and
          program[-1][0]==sum(((j>>1)^(j&1))<<j for j in range(4)),'Different mechanism')
    print(older['preserved'],older['max_error'],log['status'],flush=True)
    emit('relay_law.holo',mode,dict(parent=READERS[8],reader=NINTH,fit=FIT,retention=older,
                                    program=ident(program),proof=log,lock=lock))


if __name__=='__main__':
    certify(argv[1])
