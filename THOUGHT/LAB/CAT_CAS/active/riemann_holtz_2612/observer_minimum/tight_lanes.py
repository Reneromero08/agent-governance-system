"""Compile the six known vector pair schedules for direct and rotating order.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B tight.py --verify
"""
from joint_lanes import assembly as looped, PAIR, interleave, check


def between(s,start,end):
    assert s.count(start)==1
    return s.split(start,1)[1].split(end,1)[0]


def specialized():
    # Same arithmetic, input maps and origin adjustment as 023. Only
    # the four vector pairs in each layer acquire literal addresses.
    source=looped()
    maps=check()
    prefix=source.split('pairs23:')[0]+source[source.index('.section .text.move23'):source.index('    shll $3,%eax')]
    clear=source[source.index('\n.Lclear23:'):]
    out=[prefix,'    cmpl $0,12(%esp)','    jne .Lrot24']
    for rotating,key in enumerate(('direct','rot')):
        out.append(f'.L{key}24:')
        for r in range(5):
            out.extend([f'    cmpl ${r},%eax',f'    je .L{key}body{r}'])
        for r in (5,0,1,2,3,4):
            out.append(f'.L{key}body{r}:')
            used=[]
            if rotating or r<3:
                bit=1<<(r%3)
                for row in range(8):
                    if row&bit:
                        continue
                    used.extend((row,row+bit))
                    x,y=72+16*row,72+16*(row+bit)
                    out.extend([f'    movdqu kernel_stack+{x},%xmm0',
                                f'    movdqu kernel_stack+{y},%xmm1',PAIR])
                    if rotating:
                        out.append(interleave('wd'))
                    out.extend([f'    movdqu %xmm3,kernel_stack+{x}',
                                f'    movdqu %xmm{2 if rotating else 0},kernel_stack+{y}'])
                if rotating:
                    assert all(maps[r][i]^(bit*8)==maps[r][i^(1<<r)] for i in range(64))
            else:
                # Preserve the exact gather and inverse shuffle of the
                # original fixed layout. Remove its input pointer loop.
                stride=1<<(r-3)
                body=between(source,f'.Lgather{stride}:','    addl $32,%eax')
                assert body.count(PAIR)==1 and body.count('(%eax)')==4
                for row in (0,2,4,6):
                    used.extend((row,row+1))
                    out.append(body.replace('72(%eax)',str(72+16*row)).replace('88(%eax)',str(88+16*row)))
            assert sorted(used)==list(range(8))
            out.append('    jmp .Lclear23')
    text='\n'.join(out)+clear
    assert text.count(PAIR)==48 and 'pairs23' not in text and '.Lfloor23:' in text
    return text
