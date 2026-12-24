"""Independent algebra and receipt checks for the temporal reuse test.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B temporal_audit.py
CORE_TARGET: balanced_s5_pingpong
MOONSHOT_BRANCH: temporal_reuse
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: proof checks, all step states, no new solver
Research-Gate: diagnostic proof audit only
"""
from itertools import permutations, product
from pathlib import Path
from hashlib import sha256
import json
import sys

HERE = Path(__file__).resolve().parent
CORE = HERE.parent/'moonshot_core'
sys.path.insert(0,str(CORE))
import core_wall2_harness as h


def need(p):
    if not p:
        raise ValueError('algebra or evidence mismatch')


def rank(rows):
    rows = list(rows)
    n = 0
    while any(rows):
        top = max(rows)
        rows.remove(top)
        rows = [min(x,x^top) for x in rows]
        n += 1
    return n


def check():
    data = json.loads((HERE/'temporal_reuse.json').read_bytes())
    binding = json.loads((HERE/'temporal_replay.json').read_bytes())
    need(binding['receipt'] == sha256((HERE/'temporal_reuse.json').read_bytes()).hexdigest())
    need(binding['original_runner'] == data['sha256']['temporal_reuse.py'])
    need(binding['replay_runner'] == sha256((HERE/'temporal_reuse.py').read_bytes()).hexdigest())
    for p in (CORE/'core_wall2_harness.py',
              CORE/'candidates/cand_s5_temporal.py'):
        need(data['sha256'][p.name] == sha256(p.read_bytes()).hexdigest())
    for n in (1,2,4,8):
        N = 1 << n
        need(rank(1 << i for i in range(N)) == N)
        need(rank((1 << i) ^ ((1 << (N-1))-1) for i in range(N-1)) == N-2)
    for row in data['dot']:
        n = row['bits']
        need((row['crossings']-1)*row['d'] == n)
        if not row['fresh']:
            # GF(2) inner product, permutation of columns does not affect rank.
            need(rank(sum(((x & y).bit_count() % 2) << y for y in range(1<<n))
                      for x in range(1<<n)) == n)
    # Direct check of the local commutator in list coordinates.
    for i,j,k in permutations(range(3)):
        for z in product(range(2),repeat=3):
            for a,b in product(range(2),repeat=2):
                out = list(z)
                for _ in range(2):
                    out[i] ^= a & out[k]
                    out[k] ^= b & out[j]
                want = list(z)
                want[i] ^= a & b & z[j]
                need(out == want)
    # Reconstruct ordered pair outputs from mixed terms in tuple coordinates.
    checked = nonlinear = 0
    for step in (h.S5.step_lr,h.S5.step_rl):
        for q in range(120):
            f = {}
            for x,y in product(range(2),repeat=2):
                r,a = step(q,x)
                s,b = step(r,y)
                f[x,y] = (s,a,b)
            nonlinear += int(any(u^v^w^t for u,v,w,t in zip(*f.values())))
            for x,y,z in product(range(2),repeat=3):
                for p,u,v,t in zip(*f.values()):
                    r = p ^ ((p^u)*y) ^ ((p^v)*x)
                    r ^= (p^u^v^t)*((y & z) ^ (y & (z^x)))
                    need(r == ((p,u,v,t)[2*x+y]))
                checked += 1
    for key,extra in [('core_direct',0),('matched_clean',1),('trial',2)]:
        for rec in data[key]['records']:
            w = rec['w']
            cost = w+7 + (6*w.bit_length()+24 if extra else 0) + (46 if extra==2 else 0)
            need(cost == rec['peak_bits'])
    print('verified shear cases 192, S5 pair states',checked,
          'nonzero mixed terms',nonlinear,'of 240')


if __name__ == '__main__':
    check()
