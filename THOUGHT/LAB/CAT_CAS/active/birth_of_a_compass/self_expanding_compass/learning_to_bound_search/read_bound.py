"""Reopen the archive without reading the program-development records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn an executable rule for the cost of continued inquiry and use it to revise search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite deterministic reply tables and paid tests in an independent synthetic suite
"""
from journal import check,ident,load
from native_store import reopen,old_code,programs
from learn_again import FIRST

SECOND = 'a07ec365bfaf21aa4ae41e3dac156fc91a200f85ad4799881c970691b46c4d40'


def reader():
    x = load('reader2.holo',SECOND)
    check(x['stage']==2 and x['origin']==FIRST and x['state']==ident(x['weights']),'Archive')
    net = reopen(x['weights'])
    law,code = programs(net,2)
    return net,old_code(net),law,code
