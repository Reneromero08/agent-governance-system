# FRAME: calibration
# CARRIER: catalytic_tape
# REPRO: python3 -B pair.py --verify
# Freestanding i386 only. Interrupts are off from multiboot entry.
# No calls or stack accesses inside a method. The fixed wrapper saves
# the harness continuation. No method can vary it or consult it at the cut.
.set D,0x200000
.set W,arena+64
.text
.global dispatch_pair
dispatch_pair:
    push %ebp
    push %edi
    push %esi
    push %ebx
    mov %esp,link_sp
    mov 20(%esp),%eax
    mov $W,%edi
    mov $56,%ecx
    mov %eax,%edx
    xor %eax,%eax
    rep stosl
    jmp *%edx

.macro begin name
.p2align 4
.global \name
\name:
.endm
.macro boundary name
    cmp %eax,%eax
.global cut_\name
cut_\name:
.endm

# Direct methods compare the first source member with the first
# member of side zero. The promised order makes a mismatch sufficient.
begin demand
    boundary demand
    xor %ecx,%ecx
1:  mov early(,%ecx,4),%eax
    cmp late(,%ecx,4),%eax
    jne other
    inc %ecx
    cmp $65,%ecx
    jne 1b
    jmp same

begin ends
    boundary ends
    movzbl early+256,%eax
    cmpb late+256,%al
    jne other
    mov early+252,%eax
    cmp late+252,%eax
    jne other
    xor %ecx,%ecx
1:  mov early(,%ecx,4),%eax
    cmp late(,%ecx,4),%eax
    jne other
    inc %ecx
    cmp $63,%ecx
    jne 1b
    jmp same

# One adaptive word read, even with no first-stage cache.
begin probe
    boundary probe
    xor %ecx,%ecx
1:  mov late(,%ecx,4),%eax
    cmp late+520(,%ecx,4),%eax
    jne 2f
    inc %ecx
    jmp 1b
2:  cmp early(,%ecx,4),%eax
    jne other
    jmp same

# First and last full words plus the extra bit survive the cut.
begin selective
    mov early,%eax
    mov early+252,%edx
    movzbl early+256,%ecx
    boundary selective
    cmp late,%eax
    jne other
    cmpb late+256,%cl
    jne other
    cmp late+252,%edx
    jne other
    mov $1,%ecx
1:  mov early(,%ecx,4),%eax
    cmp late(,%ecx,4),%eax
    jne other
    inc %ecx
    cmp $63,%ecx
    jne 1b
    jmp same

# 56 words of scratch and eight register words. ESP is the first
# label word only during this straight-line, stack-free guest routine.
.macro retain
    mov %esi,%ebp
    add $32,%esi
    mov $W,%edi
    mov $56,%ecx
    rep movsl
    mov 0(%ebp),%esp
    mov 4(%ebp),%eax
    mov 8(%ebp),%ebx
    mov 12(%ebp),%ecx
    mov 16(%ebp),%edx
    mov 20(%ebp),%edi
    mov 24(%ebp),%esi
    mov 28(%ebp),%ebp
.endm

.macro compare_tail offset,miss
    cmp late+\offset+4,%eax
    jne \miss
    cmp late+\offset+8,%ebx
    jne \miss
    cmp late+\offset+12,%ecx
    jne \miss
    cmp late+\offset+16,%edx
    jne \miss
    cmp late+\offset+20,%edi
    jne \miss
    cmp late+\offset+24,%esi
    jne \miss
    cmp late+\offset+28,%ebp
    jne \miss
    .set p,0
    .rept 56
        mov W+p,%esp
        cmp late+\offset+32+p,%esp
        jne \miss
        .set p,p+4
    .endr
.endm

begin cache
    mov $early,%esi
    retain
    boundary cache
    cmp late,%esp
    jne other
    compare_tail 0,other
    movzbl early+256,%eax
    cmpb late+256,%al
    jne other
same:
    movb $0,answer
    jmp finish
other:
    movb $1,answer
    jmp finish

.macro encode
    mov $early,%esi
    mov $early+260,%edi
    testb $1,D
    cmovnz %edi,%esi
    andb $254,D
    movzbl 256(%esi),%eax
    orb %al,D
    retain
.endm
begin flip
    encode
    xorb $1,D
    jmp join_cut
begin member
    encode
join_cut:
    boundary member
    # After one first-word match, the matching late word can be used
    # again. ESP is now scratch. All earlier mismatches are final.
    cmp late,%esp
    je try0
    cmp late+260,%esp
    je try1
    cmp late+520,%esp
    je try2
    jmp hit3

.macro try base,k,miss
    .if \base != \k
        mov late+260*\base,%esp
        cmp late+260*\k,%esp
        jne \miss
    .endif
    movzbl D,%esp
    xor late+260*\k+256,%esp
    test $1,%esp
    jne \miss
    compare_tail 260*\k,\miss
    jmp hit\k
.endm
try0:
    try 0,0,after00
after00:
    try 0,1,after01
after01:
    try 0,2,hit3
try1:
    try 1,1,after11
after11:
    try 1,2,hit3
try2:
    try 2,2,hit3
hit0:
    andb $254,D
    jmp same
hit1:
    orb $1,D
    jmp same
hit2:
    andb $254,D
    jmp other
hit3:
    orb $1,D
    jmp other
finish:
    mov link_sp,%esp
    pop %ebx
    pop %esi
    pop %edi
    pop %ebp
    ret
.section .note.GNU-stack,"",@progbits
