.section .multiboot,"a"
.align 4
.long 0x1BADB002
.long 0x00000000
.long -(0x1BADB002 + 0x00000000)
.section .text
.globl _start
_start: cli
    mov $stack_top, %esp
    call guest
1:  hlt
    jmp 1b
.section .bss
.align 16
stack_bottom: .skip 16384
stack_top:
.section .note.GNU-stack,"",@progbits
