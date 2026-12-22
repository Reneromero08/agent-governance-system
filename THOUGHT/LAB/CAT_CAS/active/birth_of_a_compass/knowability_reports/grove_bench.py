"""Read immutable trees and expose a single anonymous bit channel per port.

FRAME: readout
OFF-FRAME: anonymous broadcast between nodes of two relabeled Lab trees
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_grove.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, discovering new relational measurements for cross-frame transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""

import ast
import json
from hashlib import sha256
from random import Random
import subprocess
from pathlib import Path

REV = '17e6bee71ea4ec470e268f0a114f0556688fe217'
BASE = 'CAT_CAS/active/birth_of_a_compass/'
LAB = Path(__file__).resolve().parents[4]


def git(*cmd):
    return subprocess.check_output(['git',*cmd],cwd=LAB)


def files(panel):
    suffix,low,high = ('.py',1500,5500) if panel=='syntax' else ('.json',2500,9000)
    items = []
    listing = git('ls-tree','-rlz',REV,'--',BASE).split(bytes([0]))
    for entry in filter(None,listing):
        fields,name = entry.split(bytes([9]),1)
        p = name.decode()
        mode,kind,oid,size = fields.split()
        if (p.endswith(suffix) and not p.startswith(BASE+'knowability_reports/')
            and kind==b'blob' and low<=int(size)<=high):
            items.append((sha256(b'grove51/'+name).digest(),p,oid.decode()))
    assert len(items)>=16
    for j,(_,path,oid) in enumerate(sorted(items)[:16]):
        raw = git('cat-file','blob',oid)
        yield j,dict(path=path,oid=oid,sha=sha256(raw).hexdigest()),parse(panel,raw)


def parse(panel,raw):
    top = ast.parse(raw) if panel=='syntax' else json.loads(raw)
    labels,kids = [],[]
    def visit(x):
        if panel=='syntax':
            children = list(ast.iter_child_nodes(x))
        elif isinstance(x,dict):
            children = list(x.values())
        else:
            children = x if isinstance(x,list) else []
        i = len(labels)
        labels.append((type(x).__name__,i==0,len(children)))
        kids.append([])
        for y in children:
            kids[i].append(visit(y))
        return i
    visit(top)
    return labels,kids


def order(n,panel,j,view):
    p = list(range(n))
    Random(510000+1000*int(panel=='records')+2*j+view).shuffle(p)
    return p


def ports(tree, permutation):
    labels,kids = tree
    index = {v:i for i,v in enumerate(permutation)}
    outgoing = [[index[w] for w in kids[v]] for v in permutation]
    incoming = {w:i for i,row in enumerate(outgoing) for w in row}
    def send(bits):
        return [(bits[incoming[i]] if i in incoming else 0,
                 [bits[w] for w in row]) for i,row in enumerate(outgoing)]
    return [labels[v] for v in permutation],send
