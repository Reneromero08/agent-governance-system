# C ABI: invoke(fn, port, walk count, method). Keep old SP in the alignment slot.
.text
.global invoke
.type invoke,@function
invoke:
    mov %esp,%eax
    lea kernel_stack+64+512,%esp
    push %eax
    push 16(%eax)
    push 12(%eax)
    push 8(%eax)
    call *4(%eax)
    mov 12(%esp),%esp
    ret
.size invoke, .-invoke
.section .note.GNU-stack,"",@progbits
