    .text
    .attribute 4, 16
    .attribute 5, "rv32im"
    .globl memcmp
    .p2align 2
    .type memcmp,@function
memcmp:
    beqz a2, .Lmemcmp_equal
.Lmemcmp_loop:
    lbu a3, 0(a0)
    lbu a4, 0(a1)
    bne a3, a4, .Lmemcmp_difference
    addi a0, a0, 1
    addi a1, a1, 1
    addi a2, a2, -1
    bnez a2, .Lmemcmp_loop
.Lmemcmp_equal:
    li a0, 0
    ret
.Lmemcmp_difference:
    sub a0, a3, a4
    ret
    .size memcmp, .-memcmp
