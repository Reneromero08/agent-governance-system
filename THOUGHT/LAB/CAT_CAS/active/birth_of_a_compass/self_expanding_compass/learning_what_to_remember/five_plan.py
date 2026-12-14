"""Construct both senders and receivers from fixed public rules before scoring.

FRAME: bridge
CONSTRUCTION INPUTS: cold reader twelve, previously frozen joint tables and D16 public law
VERIFICATION INPUTS: independent group implementations and public suite owner after sealing
CARRIER: catalytic_tape
REPRO: python -B run_five.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transfer the joint memory test to an independent two-stage evaluation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite B4 and D16 games with shared tables and one message
"""
from sys import argv
from evidence import ROOT,check,digest,ident,source,take,seal
from check_codes import BOOK,check_tables,certify
from four_choice import TWELVE,recover
from dihedral import table

DIR = ROOT.parents[1]/'neon_compass_aids'/'blind_bridge_suite_v5'
PINS = {
    'suite_v5.py':'eec721c04c37bb59e334db6376965b7da1f60db04c3d495b7f35543acc515015',
    'verify_suite_v5.py':'033ebd7c9b86df779a339dbf281a6b681dc0202d4973874463db197cfed10fa8',
    'suite_v5_baseline_results.json':'9d4213165e245183e76bd1e08440a5655908dbbfd80fb0e49af617b9900f36f6',
}
PUBLIC = '724ccf3d300e4592fa6a4df1ad08f4512af2c9a2fa9fedc74fe776460ebf1dd2'


def validate():
    for name,pin in PINS.items():
        check(digest((DIR/name).read_bytes())==pin,'Suite changed')


def build(mode):
    validate()
    plan,probes = recover()
    data = take('joint_codes.holo',BOOK)
    full = check_tables(data)
    frames = full[0]
    order = {x:k for k,x in enumerate(sorted(frames))}
    check(set(probes)==set(frames) and len(plan['ranks'])==32,'Inconsistent ranking')
    routing = dict(send=[plan['codes'][probes.index(f)] for f in sorted(frames)],
                   order=[[order[probes[i]] for i in row] for row in plan['ranks']])
    b4 = {}
    for name in ('balanced','all'):
        receipt,enc,dec = certify(data,name,full)
        # Convert finite tables to v5's lexicographic action and reply indices.
        send = sorted([order[p],order[r],m] for (p,r),m in enc.items())
        static = [[sorted(order[x] for j,x in enumerate(frames) if w>>j&1),
                   sorted(order[x] for j,x in enumerate(frames) if worlds>>j&1)]
                  for w,worlds in dec]
        b4[name] = dict(send=send,static=static,receipt=receipt)
        print(name,len(send),len(static),receipt['bits'],flush=True)
    d16 = table()
    print('D16',len(d16['send']),len(d16['lower']),len(d16['upper']),flush=True)
    seal('five_tables.holo',mode,dict(learned=TWELVE,exact=BOOK,plan=ident(plan),
        route=routing,b4=b4,d16=d16,pins=PINS,public=PUBLIC,
        sources=source('five_plan.py','dihedral.py','five_policy.py','four_choice.py',
                       'check_codes.py','FIVE_PLAN.md')))


if __name__=='__main__':
    build(argv[1])
