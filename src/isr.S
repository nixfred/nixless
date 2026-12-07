# Exception entry stubs. Each stub normalizes the stack to
#   [vector][error code][rip][cs][rflags][rsp][ss]
# (pushing a zero error code where the CPU pushes none), then jumps to the
# common path, which saves all GPRs and calls exception_dispatch(frame).
# Intel SDM Vol. 3 section 6.15 (which vectors push an error code).

.section .text

.macro isr_noerr n
.global isr_\n
isr_\n:
    pushq $0
    pushq $\n
    jmp isr_common
.endm

.macro isr_err n
.global isr_\n
isr_\n:
    pushq $\n
    jmp isr_common
.endm

isr_noerr 0
isr_noerr 1
isr_noerr 2
isr_noerr 3
isr_noerr 4
isr_noerr 5
isr_noerr 6
isr_noerr 7
isr_err   8
isr_noerr 9
isr_err   10
isr_err   11
isr_err   12
isr_err   13
isr_err   14
isr_noerr 15
isr_noerr 16
isr_err   17
isr_noerr 18
isr_noerr 19
isr_noerr 20
isr_err   21
isr_noerr 22
isr_noerr 23
isr_noerr 24
isr_noerr 25
isr_noerr 26
isr_noerr 27
isr_noerr 28
isr_noerr 29
isr_err   30
isr_noerr 31

isr_common:
    pushq %rax
    pushq %rcx
    pushq %rdx
    pushq %rbx
    pushq %rbp
    pushq %rsi
    pushq %rdi
    pushq %r8
    pushq %r9
    pushq %r10
    pushq %r11
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    movq %rsp, %rdi
    cld
    call exception_dispatch
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %r11
    popq %r10
    popq %r9
    popq %r8
    popq %rdi
    popq %rsi
    popq %rbp
    popq %rbx
    popq %rdx
    popq %rcx
    popq %rax
    addq $16, %rsp
    iretq

isr_noerr 64
isr_noerr 65
isr_noerr 66
isr_noerr 255

.section .rodata
.align 8
.global isr_irq_table
isr_irq_table:
    .quad isr_64, isr_65, isr_66, isr_255

.align 8
.global isr_table
isr_table:
.irp n,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31
    .quad isr_\n
.endr
