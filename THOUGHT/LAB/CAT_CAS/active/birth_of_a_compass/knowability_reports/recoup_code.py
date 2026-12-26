"""Byte-exact adaptive arithmetic messages for signed repair data.

FRAME: readout
OFF-FRAME: exact loan return across a CatOS model change
CARRIER: catalytic_tape
REPRO: bash recoup.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a learned failure measurement into a portable recovery experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: supplied trace and coding interface, no hardware or space bound
"""
import struct
import numpy as np

HALF = 1 << 31
QUARTER = HALF >> 1
FULL = HALF << 1


class Encoder:
    def __init__(self):
        self.lo,self.hi = 0,FULL-1
        self.pending = 0
        self.counts = [[1]*4 for _ in range(64)]
        self.bits = bytearray()
        self.tail = bytearray()

    def emit(self,bit):
        self.bits.append(bit)
        self.bits.extend(bytes([1-bit])*self.pending)
        self.pending = 0

    def send(self,contexts,values):
        for key,v in zip(contexts.ravel().tolist(),values.ravel().tolist(),strict=True):
            if v==0:
                k = 0
            elif v==1:
                k = 1
            elif v==-1:
                k = 2
            else:
                k = 3
                self.tail.extend(struct.pack('<q',v))
            counts = self.counts[key]
            start = sum(counts[:k])
            total = sum(counts)
            width = self.hi-self.lo+1
            self.hi = self.lo+width*(start+counts[k])//total-1
            self.lo += width*start//total
            counts[k] += 2
            while True:
                if self.hi<HALF:
                    self.emit(0)
                    bias = 0
                elif self.lo>=HALF:
                    self.emit(1)
                    bias = HALF
                elif self.lo>=QUARTER and self.hi<3*QUARTER:
                    self.pending += 1
                    bias = QUARTER
                else:
                    break
                self.lo = (self.lo-bias)*2
                self.hi = (self.hi-bias)*2+1

    def finish(self):
        self.pending += 1
        self.emit(int(self.lo>=QUARTER))
        main = np.packbits(np.frombuffer(self.bits,dtype=np.uint8)).tobytes()
        return struct.pack('<II',len(main),len(self.tail))+main+self.tail


class Decoder:
    def __init__(self,record):
        n,m = struct.unpack('<II',record[:8])
        if n+m+8!=len(record) or not n or m%8:
            raise ValueError('record length')
        self.bits = iter(np.unpackbits(np.frombuffer(record[8:8+n],dtype=np.uint8)).tolist())
        self.escapes = iter(struct.iter_unpack('<q',record[8+n:]))
        self.lo,self.hi = 0,FULL-1
        self.counts = [[1]*4 for _ in range(64)]
        self.code = 0
        for _ in range(32):
            self.code = self.code*2+next(self.bits,0)

    def read(self,contexts):
        out = []
        for key in contexts.ravel().tolist():
            counts = self.counts[key]
            width = self.hi-self.lo+1
            total = sum(counts)
            index = ((self.code-self.lo+1)*total-1)//width
            start = k = 0
            while index>=start+counts[k]:
                start += counts[k]
                k += 1
            out.append((0,1,-1)[k] if k!=3 else next(self.escapes)[0])
            self.hi = self.lo+width*(start+counts[k])//total-1
            self.lo += width*start//total
            counts[k] += 2
            while True:
                if self.hi<HALF:
                    bias = 0
                elif self.lo>=HALF:
                    bias = HALF
                elif self.lo>=QUARTER and self.hi<3*QUARTER:
                    bias = QUARTER
                else:
                    break
                self.lo = (self.lo-bias)*2
                self.hi = (self.hi-bias)*2+1
                self.code = (self.code-bias)*2+next(self.bits,0)
        return np.array(out,dtype=np.int64).reshape(contexts.shape)

    def finish(self):
        if next(self.escapes,None) is not None:
            raise ValueError('unused escape')


def test():
    # Serialization only. No experiment captures, seeds or model telemetry.
    for data in ([0],[1,-1,0,0,-1],[0]*7000,
                 [-(1<<63),2,-2,(1<<63)-1,0,1,1,1,0,-1]*413):
        src = np.array(data,dtype=np.int64)
        keys = np.arange(len(src))%49
        split = len(src)//3
        writer = Encoder()
        writer.send(keys[:split],src[:split])
        writer.send(keys[split:],src[split:])
        buf = writer.finish()
        reader = Decoder(buf)
        assert np.array_equal(reader.read(keys),src)
        reader.finish()
        try:
            Decoder(buf[:-1])
        except ValueError:
            continue
        raise AssertionError('truncated message accepted')


if __name__=='__main__':
    test()
