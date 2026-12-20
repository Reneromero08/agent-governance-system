"""Build the vector pair schedule and check the phase maps.

FRAME: calibration
CARRIER: software_orbit
REPRO: python3 -B joint.py --verify
"""
from itertools import product


def combine(x,y):
    q=x+y-(x&y&3)
    return q+int(q%4==3)


def unpack(w):
    return (w//4+int(w%4==2),w//4+int(w%4==1))


def check():
    for x,y in product(range(3),repeat=2):
        a,b=unpack(x)
        c,d=unpack(y)
        for flip in (0,1):
            q=combine(x,y^3 if flip and y else y)
            u,v=(a+d,b+c) if flip else (a+c,b+d)
            assert unpack(q)==(min(u,v+1),min(v,u+1))
    # At each tick the next bit to mix is a vector selector.
    sites=[(k%8)*8+int(f'{k//8:03b}'[::-1],2) for k in range(64)]
    maps=[]
    for phase in range(6):
        maps.append(sites)
        bit=8<<(phase%3)
        nxt=[None]*64
        for k,j in enumerate(sites):
            assert sites[k^(1<<phase)]==j^bit
            assert bool(j&bit)==bool(k&(1<<phase))
            nxt[k]=(j&~(bit+7))+(bit if j&4 else 0)+2*(j&3)+int(bool(j&bit))
        assert sorted(nxt)==list(range(64))
        sites=nxt
    assert sites==maps[0]
    return maps


def header():
    # A table of physical word positions indexed by mask column and bit.
    rows=[]
    for sites in check():
        rows.append([sites[8*(j//2)+i] for i in range(8) for j in range(16)])
    return 'static const byte locations[6][128]={\n'+''.join(
        '    {'+','.join(map(str,row))+'},\n' for row in rows)+'};\n'


# Add two costs and OR their preference flags. If both flags are set,
# the next cost is one half unit higher and both polarities tie.
# x0 and x1 enter as inputs. x3 and x0 leave as left and right.
PAIR="""
    movdqa %xmm0,%xmm2
    pand %xmm1,%xmm2
    pand low23,%xmm2
    movdqa %xmm0,%xmm3
    paddw %xmm1,%xmm3
    psubw %xmm2,%xmm3
    movdqa %xmm3,%xmm2
    pand low23,%xmm2
    pcmpeqw low23,%xmm2
    psubw %xmm2,%xmm3
    movdqa %xmm1,%xmm2
    pand low23,%xmm2
    pcmpeqw zero23,%xmm2
    pandn low23,%xmm2
    pxor %xmm2,%xmm1
    movdqa %xmm0,%xmm2
    pand %xmm1,%xmm2
    pand low23,%xmm2
    paddw %xmm1,%xmm0
    psubw %xmm2,%xmm0
    movdqa %xmm0,%xmm2
    pand low23,%xmm2
    pcmpeqw low23,%xmm2
    psubw %xmm2,%xmm0
"""


def interleave(width):
    return f"""
    movdqa %xmm3,%xmm2
    punpckl{width} %xmm0,%xmm3
    punpckh{width} %xmm0,%xmm2
"""


def assembly():
    check()
    rows=[]
    for bit in (1,2,4)*2:
        for i in range(8):
            if not i&bit:
                rows.extend((16*i,16*(i+bit)))
    parts=['''
.section .rodata.lanes,"a"
.balign 16
low23:
    .short 3,3,3,3,3,3,3,3
zero23:
    .zero 16
pairs23:
    .byte '''+','.join(map(str,rows))+'''
.section .text.move23,"ax"
.globl move23
.type move23,@function
move23:
    movl kernel_stack+64,%eax
    movl kernel_stack+68,%edx
    addl %eax,%eax
    adcl %edx,%edx
    cmpl $0,8(%esp)
    jne .Lbase23
    movzwl kernel_stack+72,%ecx
    andl $65532,%ecx
    subl $128,%ecx
    jbe .Lbase23
    addl %ecx,%eax
    adcl $0,%edx
    movd %ecx,%xmm0
    pshuflw $0,%xmm0,%xmm0
    pshufd $0,%xmm0,%xmm0
    xorl %ecx,%ecx
.Lfloor23:
    movdqu kernel_stack+72(%ecx),%xmm1
    psubw %xmm0,%xmm1
    movdqu %xmm1,kernel_stack+72(%ecx)
    addl $16,%ecx
    cmpl $128,%ecx
    jne .Lfloor23
.Lbase23:
    movl %eax,kernel_stack+64
    movl %edx,kernel_stack+68
    movl 8(%esp),%eax
    shll $3,%eax
    cmpl $0,12(%esp)
    jne .Lrotate23
    cmpl $24,%eax
    je .Lwithin1
    cmpl $32,%eax
    je .Lwithin2
    cmpl $40,%eax
    je .Lwithin4
''']
    for mode in ('fixed','rotate'):
        parts.append(f'''
.L{mode}23:
    movzbl pairs23(%eax),%edx
    movzbl pairs23+1(%eax),%ecx
    movdqu kernel_stack+72(%edx),%xmm0
    movdqu kernel_stack+72(%ecx),%xmm1
'''+PAIR+(interleave('wd') if mode=='rotate' else '')+f"""
    movdqu %xmm3,kernel_stack+72(%edx)
    movdqu %xmm{2 if mode=='rotate' else 0},kernel_stack+72(%ecx)
    addl $2,%eax
    testl $7,%eax
    jne .L{mode}23
    jmp .Lclear23
""")
    for step,width in [(1,'wd'),(2,'dq'),(4,'qdq')]:
        gather="""
    movdqa %xmm0,%xmm2
    movdqa %xmm1,%xmm3
    pslld $16,%xmm0
    psrld $16,%xmm0
    pslld $16,%xmm1
    psrld $16,%xmm1
    packssdw %xmm1,%xmm0
    psrld $16,%xmm2
    psrld $16,%xmm3
    packssdw %xmm3,%xmm2
    movdqa %xmm2,%xmm1
"""
        if step!=1:
            gather=("""
    pshufd $216,%xmm0,%xmm0
    pshufd $216,%xmm1,%xmm1
""" if step==2 else '')+"""
    movdqa %xmm0,%xmm2
    punpcklqdq %xmm1,%xmm0
    punpckhqdq %xmm1,%xmm2
    movdqa %xmm2,%xmm1
"""
        parts.append(f'''
.Lwithin{step}:
    xorl %eax,%eax
.Lgather{step}:
    movdqu kernel_stack+72(%eax),%xmm0
    movdqu kernel_stack+88(%eax),%xmm1
'''+gather+PAIR+interleave(width)+f'''
    movdqu %xmm3,kernel_stack+72(%eax)
    movdqu %xmm2,kernel_stack+88(%eax)
    addl $32,%eax
    cmpl $128,%eax
    jne .Lgather{step}
    jmp .Lclear23
''')
    parts.append('''
.Lclear23:
    pxor %xmm0,%xmm0
    pxor %xmm1,%xmm1
    pxor %xmm2,%xmm2
    pxor %xmm3,%xmm3
    ret
.size move23, .-move23
.section .note.GNU-stack,"",@progbits
''')
    return ''.join(parts)
