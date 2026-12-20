"""Inverse of the eight-site phase encoding, without cost coordinates.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B return_constants.py
"""
from pathlib import Path
import sys


def sign(x):
    return (x>0)-(x<0)


def inverse(digits):
    x=digits[:]
    s=len(x)//2
    while s:
        for i in range(0,len(x),2*s):
            for j in range(i,i+s):
                a,b=x[j],x[j+s]
                x[j],x[j+s]=sign(a+b),sign(a-b)
        s//=2
    return x


def generate():
    data=[]
    for key in range(3**8):
        x=inverse([(key//3**i)%3-1 for i in range(8)])
        # Only the 256 images of binary octets are legal for this table.
        data.append(0 if 0 in x else sum((v==1)<<j for j,v in enumerate(x)))
    assert len(set(data))==256
    out=['static const byte backward[6561]={']
    for i in range(0,len(data),16):
        out.append('    '+','.join(map(str,data[i:i+16]))+',')
    return '\n'.join(out+['};',''])


if __name__=='__main__':
    path=Path(__file__).with_name('return_data.inc')
    data=generate()
    if sys.argv[1:]==['--write']:
        with path.open('x') as stream:
            stream.write(data)
    elif sys.argv[1:] or path.read_text()!=data:
        raise SystemExit('wrong inverse constants')
    print('Inverse table checked')
