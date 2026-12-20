.section .multiboot,"a"
.align 4
.long 0x1badb002,0,-0x1badb002
.section .bss
.align 16
.skip 16384
stack_top:
.text
.global _start
_start:
cli
cld
mov $stack_top,%esp
call guest
.section .note.GNU-stack,"",@progbits
