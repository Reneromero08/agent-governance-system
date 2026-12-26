"""Real CAT_CHAT observations, anonymous data adapter, and independent expert.

FRAME: readout
OFF-FRAME: symbol extraction on real static library builds
CARRIER: software_orbit
REPRO: bash linkage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned experiment between observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied graph language, real software readout and no hardware claim
"""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import re
import sys

import torch
import numpy as np

import linkage
from kinetic_bank import check, encode
HERE = Path(__file__).resolve().parent
LAB = HERE.parents[3]
sys.path.insert(0,str(LAB))
from AGENTS.cat_chat.buddy_pair import real_incidents as incidents, pair_models as channel

PIN = HERE/'LINKAGE_TEST.md'
TOOLS = ('ld.bfd','ld.lld')
SPECS = {
    95087: ('lcms2',), 96087: ('uv',),
    97087: ('png16','z'), 98087: ('brotlidec','brotlicommon'),
    99087: ('Xext','X11'), 100087: ('gobject-2.0','glib-2.0'),
}


def check_inputs():
    files = re.findall(r'^([0-9a-f]{64})  (/usr/\S+)$',PIN.read_text(),re.M)
    check(len(files)==13, 'pin count')
    for stamp,name in files:
        check(sha256(Path(name).read_bytes()).hexdigest() == stamp, 'changed '+name)


def transmit(program, seed):
    # The frames are publicly agreed, not learned correspondence.
    body,read = program
    ints = [len(body),read] + [v for op in body for v in op]
    data = np.zeros(32)
    data[:len(ints)] = ints
    a,b = channel.make_j_frame(seed), channel.make_j_frame(seed+1)
    wire = channel.cap_j_vector(torch.tensor(data @ a).reshape(1,32)).numpy()
    other = wire @ (a.T @ b)
    decoded = (other @ b.T).flatten()
    check(np.max(np.abs(decoded-np.round(decoded))) < 1e-9, 'frame residual')
    v = np.rint(decoded).astype(int).tolist()
    check(v[0] in (1,2) and v[1] in (0,1) and not any(v[2+2*v[0]:]), 'packet')
    recovered = [[v[2+i*2:4+i*2] for i in range(v[0])],v[1]]
    check(encode(recovered)==encode(program) and wire.nbytes == 256, 'channel')
    return recovered,wire.tobytes()


def nm(work, path):
    return incidents._nm_symbols_and_raw(work, path)[2]


def parse(blob):
    members = []
    for line in blob.splitlines():
        if line.endswith(b':'):
            members.append((set(),set(),set()))  # definitions, strong uses, text
            continue
        fields = line.split()
        if len(fields) < 2:
            continue
        if not members:
            members.append((set(),set(),set()))
        defs,uses,text = members[-1]
        name,kind = fields[:2]
        if kind == b'U':
            uses.add(name)
        elif kind not in (b'w',b'v',b'?'):
            defs.add(name)
            if kind == b'T':
                text.add(name)
    return members


class Scene:
    def __init__(self, work, seed, count):
        self.seed, self.work = seed,work
        self.files = [incidents.LIB/('lib'+n+'.a') for n in SPECS[seed]]
        raw = [nm(work,f) for f in self.files]
        self.raw_bytes = sum(map(len,raw))
        members = [parse(blob) for blob in raw]
        roots = {min(t) for _,_,t in members[0] if t}
        def blind(name):
            return sha256(str(seed).encode()+b'/'+name).digest()
        self.roots = sorted(roots,key=blind)[:count]
        check(len(self.roots)==count, 'root population')
        names = {s for part in members for d,u,t in part for s in d|u}
        self.ids = {name:i for i,name in enumerate(sorted(names,key=blind))}
        self.defs = set()
        self.rows,parts = [],[]
        idx = len(names)
        for members_of_part in members:
            rel = [defaultdict(set) for _ in range(4)]
            rows = []
            for d,u,_ in members_of_part:
                defs = {self.ids[n] for n in d}
                uses = {self.ids[n] for n in u}
                rows.append((defs,uses))
                self.defs.update(defs)
                for j,links in enumerate((uses,defs)):
                    rel[j][idx].update(links)
                    for symbol in links:
                        rel[j+2][symbol].add(idx)
                idx += 1
            self.rows.append(rows)
            parts.append(rel)
        self.worlds = [linkage.Relations(parts,len(self.defs))]
        if len(parts)>1:
            self.worlds.append(linkage.Relations(parts[::-1],len(self.defs)))
        self.cache = {}

    def offers(self, start, end):
        return [(i,rev) for i in range(start,end) for rev in range(len(self.worlds))]

    def input(self, offer):
        i,rev = offer
        return self.worlds[rev], self.ids[self.roots[i]]

    def oracle(self, tool, offer):
        i,rev = offer
        tag = f'{self.seed}_{tool}_{i}_{rev}'
        if tag not in self.cache:
            out = self.work/(tag+'.o')
            check(not out.exists(), 'occupied linker output')
            files = self.files[::-1] if rev else self.files
            args = [TOOLS[tool], '-r', '-u', self.roots[i].decode('ascii')]
            if tool == 1:
                args += ['--threads=1']
            incidents._call(self.work,[*args,*files,'-o',out])
            result = parse(nm(self.work,out))
            defined = {s for d,_,_ in result for s in d}
            # Any linker-created names are unpredictable, never silently removed.
            extra = sorted(defined-self.ids.keys())
            self.cache[tag] = frozenset([self.ids[s] for s in defined if s in self.ids] +
                                        [-1-i for i in range(len(extra))])
        return self.cache[tag]

    def expert(self, offer):
        i,rev = offer
        blocks = self.rows[::-1] if rev else self.rows
        def predict(groups):
            need, defined = {self.ids[self.roots[i]]},set()
            for group in groups:
                while True:
                    before = len(defined)
                    for exports,imports in group:
                        if not need.isdisjoint(exports):
                            defined.update(exports)
                            need.update(imports)
                            need.difference_update(defined)
                    if len(defined)==before:
                        break
            return frozenset(defined)
        return [predict(blocks),predict([sum(blocks,[])])]

    def record(self):
        return dict(roots=[s.decode('ascii') for s in self.roots],
                    nm_bytes=self.raw_bytes, definitions=len(self.defs),
                    symbols=len(self.ids), observations={k: sorted(v) for k,v in self.cache.items()})
