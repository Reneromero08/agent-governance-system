"""Verify the induced constraint and the ranker after reloading 32.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run_loan.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer redundant paid information and reuse it during search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: structured history, fixed noise limit and supplied residual coding language
"""
from itertools import combinations
from math import comb
from sys import argv
from evidence import check,source,seal
from union_cold import latest,MODEL
from verify_reader import read,theorem,audit
from paid_loan import encode,decode,refine
from fit_loan import infer

NET = '15a21fb85e2e8be09264968db0a8fce3bb3c71cc935ac168738a4031460723af'
TRAIN = '6c98df1b807d5a5f039f7bed64b36ebf47269abebaf11ab480ff9d3ad07e8480'
LAW = 'b4e2eff9b7e3fd6bc653d433c65ebdb799d493ec159fe3f1c3792db35a7dd8dd'


def current():
    return read(32,NET,MODEL)


def check_codes(code):
    ranks = joins = singles = 0
    for length in (*range(1,24),64,128,256):
        mask = (1<<length)-1
        for e in range(3):
            ids = set()
            for places in combinations(range(length),e):
                a = sum(1<<i for i in places)
                slot = encode(a,e,mask)
                check(decode(slot,e,mask)==a,'Failed direct round trip')
                ids.add(slot)
                ranks += 1
            check(ids==set(range(comb(length,e))),'Bad index range')
    for length in range(1,11):
        full = (1<<length)-1
        # XOR away the observed word. The two remaining words are the
        # error sets. This covers all triples up to common translation.
        for a in range(full+1):
            if a.bit_count()>2:
                continue
            for b in range(full+1):
                if b.bit_count()>2:
                    continue
                i,j = a.bit_count(),b.bit_count()
                got = infer(code,(a^b).bit_count(),i,j)
                check(got==(a&~b).bit_count(),'Wrong anchor intersection')
                joins += 1
                if i==1:
                    choices = refine(code,full,a^b,j)
                    possible = sum(1<<h for h in range(length)
                                   if (a^b^(1<<h)).bit_count()==j)
                    check(choices==possible and a&choices,'Lost or added an error')
            if a.bit_count()==1:
                for allowed in range(full+1):
                    if a&allowed:
                        idx = encode(a,1,allowed)
                        check(0<=idx<allowed.bit_count() and decode(idx,1,allowed)==a,
                              'Incorrect compressed code')
                        singles += 1
    return [ranks,joins,singles]


def main(mode):
    reader,event,stamp = audit(32,NET,TRAIN,MODEL,latest)
    check(reader[32]==[3,3,1,2,2] and reader[31]==[0,0,2,2,1],'Unverified program')
    counts = check_codes(reader[32])
    record,guard = theorem('PaidLoan',LAW,['conservation','recover','keep','readBack'],
                           ('2 * count joint','3 * count joint'))
    print('verified',counts,record['status'],stamp,flush=True)
    seal('rule32.holo',mode,dict(reader=NET,study=TRAIN,audit=stamp,tests=counts,
         proof=record,lock=guard,inputs=source('loan_cold.py','verify_reader.py',
         'paid_loan.py','fit_loan.py','pair_language.py')))


if __name__=='__main__':
    main(argv[1])
