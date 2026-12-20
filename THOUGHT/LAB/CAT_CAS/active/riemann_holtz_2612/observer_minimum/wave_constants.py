"""Generate universal decoder constants without input fixtures.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B wave_constants.py
"""
from pathlib import Path
import sys


def generate():
    def parity(x):
        return x.bit_count()%2
    signs=[[1-2*((i>>j)&1) for j in range(8)] for i in range(256)]
    first=[[sum(row[j]*(1-2*parity(k&j)) for j in range(8)) for k in range(8)]
           for row in signs]
    masks=[[sum(parity(k&(j+32*p))<<j for j in range(32)) for p in range(2)] for k in range(64)]
    text=[]
    for kind,name,rows in [('amp','signs',signs),('amp','first',first),('u32','masks',masks)]:
        text.append(f'static const {kind} {name}[{len(rows)}][{len(rows[0])}]={{')
        for row in rows:
            text.append('    {'+','.join(map(str,row))+'},')
        text.append('};')
    text.append('static const byte ones[256]={')
    for i in range(0,256,16):
        text.append('    '+','.join(str(j.bit_count()) for j in range(i,i+16))+',')
    return '\n'.join(text+['};',''])


if __name__=='__main__':
    path=Path(__file__).with_name('wave_data.inc')
    if sys.argv[1:]==['--write']:
        with path.open('x') as stream:
            stream.write(generate())
    elif sys.argv[1:] or path.read_text()!=generate():
        raise SystemExit('constant mismatch')
    print('Universal constants checked, 4864 bytes')
