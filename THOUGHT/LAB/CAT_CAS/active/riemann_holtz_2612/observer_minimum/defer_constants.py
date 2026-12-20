"""Endpoint helpers with no sequence or fixture data.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B defer_constants.py
"""
from pathlib import Path
import sys
from bend_constants import costs,local


def generate():
    lines=[]
    def emit(kind,name,arr):
        lines.append(f'static const {kind} {name}[{len(arr)}]={{')
        for i in range(0,len(arr),12):
            lines.append('    '+','.join(map(str,arr[i:i+12]))+',')
        lines.append('};')
    emit('byte','counts',[i.bit_count() for i in range(256)])
    emit('word','weighted',[sum(3**j for j in range(8) if i>>j&1) for i in range(256)])
    emit('byte','initial',[4*min(a,b)+1+(a-b)//2 for x in range(256) for a,b in local(x)])
    for n in (4,8):
        all_rows=[]
        winners=[]
        for key in range(3**n):
            leaves=[((0,2),(0,0),(2,0))[key//3**i%3] for i in range(n)]
            row=[costs(leaves,k) for k in range(n)]
            codes=[3*(min(a,b)//2)+1+(a-b)//2 for a,b in row]
            assert all(0<=u<=14 for u in codes)
            all_rows.append(sum(u<<(4*i) for i,u in enumerate(codes)))
            winners.append(min(16*(c//2)+2*k+b for k,p in enumerate(row) for b,c in enumerate(p)))
        emit('u32','all'+str(n),all_rows)
        emit('byte','top'+str(n),winners)
    return '\n'.join(lines)+'\n'


if __name__=='__main__':
    path=Path(__file__).with_name('defer_data.inc')
    content=generate()
    if sys.argv[1:]==['--write']:
        with path.open('x') as out:
            out.write(content)
    elif sys.argv[1:] or path.read_text()!=content:
        raise SystemExit('constant mismatch')
    print('Exact endpoint tables checked')
