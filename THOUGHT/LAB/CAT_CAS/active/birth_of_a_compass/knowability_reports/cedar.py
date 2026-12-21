"""Compile recursively discovered experiments to a reusable prediction program.

FRAME: readout
OFF-FRAME: prediction on anonymous monotone switch services
CARRIER: catalytic_tape
REPRO: python3 -B audit_cedar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, a learned experiment that generates its own successors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from cedar_induce import bits,question,experiment,fold


class Limit(Exception):
    pass


def price(n):
    return (n+1)*(n+2)+n*n


def forest(program,x,code):
    _,_,kind,pair = code['role']
    _,join = code['reuse']
    def spine(node):
        m,_,parts = node
        responses = {i:0 for i in bits(m)}
        for attached,sub in parts:
            c = spine(sub)
            for i in bits(attached):
                index = 4+2*c+responses[i]
                responses[i] = (join>>index)&1
        return fold(kind,pair,[(int(bool(x&i)),responses[i]) for i in bits(m)])
    return int(any(spine(node) for node in program))


def unshared(program,x,code):
    _,_,kind,pair = code['role']
    values = [0]
    for m,children in program['dag']:
        values.append(fold(kind,pair,[(int(bool(x&i)),values[j])
                                     for i,j in zip(bits(m),children,strict=True)]))
    return values[program['root']]


def acquire(n,read,code,sharing=True):
    memo,trace,stats = {},[],Counter()
    dag,ids = [],{}
    a,b,_,_ = code['role']
    which,join = code['reuse']
    def ask(x):
        stats['requests'] += 1
        if stats['requests']>2000000:
            raise Limit
        if x not in memo:
            if len(memo)>=price(n):
                raise Limit
            memo[x] = read(x)
        return memo[x]

    def build(base,scope,depth):
        stats['subproblems'] += 1
        if not ask(base|scope):
            return []
        assert not ask(base)
        m = scope
        for i in bits(scope):
            if ask(base|(m-i)):
                m -= i
        stats['introduced'] += m.bit_count()
        stats['depth'] = max(stats['depth'],depth)
        outside = scope-m
        available = outside
        groups,children = [],[]
        if sharing:
            trace.append([depth,base,scope,m])
        for i in bits(m):
            anchor = base|question(m,i,a,b)
            for group in groups:
                _,(w,s,_) = group
                test = anchor|experiment(which,outside,s,w)
                stats['transfer_questions'] += 1
                seen = ask(test)
                if (join>>(4*seen+2))&1:
                    group[0] |= i
                    stats['shared'] += 1
            sub = build(anchor,available,depth+1)
            if sharing:
                for child in sub:
                    assert not (child[1]&~available)
                    available ^= child[1]
                    groups.append([i,child])
            else:
                children.append(sub or 0)
        if not sharing:
            # Intern identical output only after completely relearning it.
            key = m,tuple(children)
            if key not in ids:
                dag.append(key)
                ids[key] = len(dag)
            return ids[key]
        full = [child for owners,child in groups if owners==m]
        local = [entry for entry in groups if entry[0]!=m]
        used = m+sum(node[1] for _,node in local)
        return [(m,used,local)]+full

    try:
        program = build(0,(1<<n)-1,1)
        if not sharing:
            program = dict(root=program or 0,dag=dag)
        status = 'complete'
    except Limit:
        status,program = 'limit',None
    stats['calls'] = len(memo)
    stats['hits'] = stats['requests']-len(memo)-int(status=='limit')
    return dict(program=program,trace=trace,stats=dict(stats),status=status)
