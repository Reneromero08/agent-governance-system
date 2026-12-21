"""Constructive completeness test on the sealed library. No new device calls.

FRAME: readout
OFF-FRAME: pure conditional cells with complete read traces
CARRIER: catalytic_tape
REPRO: python3 -B folio_basis.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning local observations into executable experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
import json
from random import Random
import sys
from folio import install, request
from audit_vantage import ROOT,open_record,pack,digest

PIN = 'c65532ef119175673c6c53d53ddb694d7468f036aea2964e486466732b110d7f'


def interpret(program, name, bits):
    k = name+'/'
    path = []
    while program[k] >= 0:
        p = program[k]
        path.append(p)
        k += str(bits[p])
    return path,~program[k]


def witness(f):
    if f[0] == 1 and f[15] == 0:
        for w in range(1,8):
            if f[w] == f[15-w]:
                return w,f[w]
    return None


def compile_library(program):
    names = sorted(k[:-1] for k in program if k.endswith('/'))
    candidates = {}
    for name in names:
        table = [interpret(program,name,[x>>i&1 for i in range(4)])[1]
                 for x in range(16)]
        pair = witness(table)
        if pair is not None:
            candidates[name] = pair
    base = min(candidates)
    w,nand_case = candidates[base]
    nodes = {}
    def emit(ports):
        return nodes.setdefault(tuple(ports),4+len(nodes))
    def invert(a):
        return emit([a]*4)
    def nand(a,b):
        if not nand_case:
            a,b = invert(a),invert(b)
        v = emit([a if w>>i&1 else b for i in range(4)])
        return v if nand_case else invert(v)
    one = nand(0,invert(0))
    zero = invert(one)

    def render(k,path):
        port = program[k]
        if port < 0:
            word = (~port) | (len(path)<<1)
            for i,p in enumerate(path):
                word |= p<<(4+2*i)
            return [one if word>>i&1 else zero for i in range(12)]
        lo = render(k+'0',path+[port])
        hi = render(k+'1',path+[port])
        return [a if a==b else nand(nand(invert(port),a),nand(port,b))
                for a,b in zip(lo,hi,strict=True)]
    outputs = {op:render(op+'/',[]) for op in names}
    return dict(base=base,partition=w,nand=bool(nand_case),candidates=candidates,
                primitive={k:v for k,v in program.items() if k.startswith(base+'/')},
                wiring=list(nodes),outputs=outputs)


def run(compiled, bits):
    bank = list(bits)
    for row in compiled['wiring']:
        bank.append(interpret(compiled['primitive'],compiled['base'],[bank[t] for t in row])[1])
    return {name:sum(bank[p]<<i for i,p in enumerate(ports))
            for name,ports in compiled['outputs'].items()}


def check(record=False):
    assert __debug__
    program = open_record((ROOT/'folio.holo').read_bytes(),PIN,'compass.folio.v1')
    # Construct from the learner alone. Only then open the checker inputs.
    compiled = compile_library(program)
    raw = pack(compiled)+b'\n'
    file = ROOT/'folio_basis.json'
    if record:
        with file.open('xb') as stream:
            stream.write(raw)
    assert file.read_bytes() == raw
    compiled = json.loads(raw)
    print('basis',compiled['base'],compiled['partition'],compiled['nand'],
          'eligible',len(compiled['candidates']),'nodes',len(compiled['wiring']),
          'bytes',len(raw),'digest',digest(raw))
    machines = {}
    for line in (ROOT/'folio_stream.jsonl').read_bytes().splitlines():
        machines.update(json.loads(line)['sheet']['machine'])
    assert machines.keys() == compiled['outputs'].keys()
    visited = set()
    for x in range(16):
        bits = [x>>i&1 for i in range(4)]
        values = run(compiled,bits)
        for op,t in machines.items():
            k = op+'/'
            expected = []
            while isinstance(t,list):
                visited.add(k)
                p = t[0]
                expected.append(p)
                k += str(bits[p])
                t = t[1+bits[p]]
            visited.add(k)
            assert interpret(program,op,bits) == (expected,t)
            word = values[op]
            assert word&1 == t and (word>>1)&7 == len(expected)
            assert [(word>>(4+2*i))&3 for i in range(4)] == expected+[0]*(4-len(expected))
    assert visited == set(program)
    print('verified',16*len(machines),'rows,',len(visited),'instructions')
    # If a private slot can be inspected without logging it, a cell
    # returning zero and a hidden copy agree at zero and diverge at one.
    shadow = {}
    wiring = [['hidden',[0,0,0,0]]]
    def private(x):
        return [[[],x]]
    install(shadow,1,wiring,0,private(0))
    assert request(1,wiring,shadow,'live',Random(0),dict(ops=0,nodes=0)) is None
    assert interpret(shadow,'hidden',[1]*4)[1] != private(1)[0][1]


if __name__ == '__main__':
    assert sys.argv[1:] in ([],['record'])
    check(bool(sys.argv[1:]))
