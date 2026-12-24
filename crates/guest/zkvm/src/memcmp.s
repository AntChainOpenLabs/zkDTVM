// SPDX-License-Identifier: MIT OR Apache-2.0

    .text
    .attribute 4, 16
    .globl memcmp
    .p2align 2
    .type memcmp,@function
memcmp:
    beqz a2, .Lmemcmp_equal

    // Both pointers can reach an eight-byte boundary together only if
    // their low three bits match.
    xor t0, a0, a1
    andi t0, t0, 7
    bnez t0, .Lmemcmp_bytes

.Lmemcmp_align:
    andi t0, a0, 7
    beqz t0, .Lmemcmp_aligned
    lbu t0, 0(a0)
    lbu t1, 0(a1)
    bne t0, t1, .Lmemcmp_diff
    addi a0, a0, 1
    addi a1, a1, 1
    addi a2, a2, -1
    bnez a2, .Lmemcmp_align
    j .Lmemcmp_equal

.Lmemcmp_aligned:
    li t2, 8
    bltu a2, t2, .Lmemcmp_bytes

    // Skip equal doublewords. On a mismatch, compare the same bytes in
    // address order to find the first differing unsigned byte.
.Lmemcmp_words:
    ld t0, 0(a0)
    ld t1, 0(a1)
    bne t0, t1, .Lmemcmp_bytes
    addi a0, a0, 8
    addi a1, a1, 8
    addi a2, a2, -8
    bgeu a2, t2, .Lmemcmp_words
    beqz a2, .Lmemcmp_equal

.Lmemcmp_bytes:
    lbu t0, 0(a0)
    lbu t1, 0(a1)
    bne t0, t1, .Lmemcmp_diff
    addi a0, a0, 1
    addi a1, a1, 1
    addi a2, a2, -1
    bnez a2, .Lmemcmp_bytes

.Lmemcmp_equal:
    li a0, 0
    ret

.Lmemcmp_diff:
    sub a0, t0, t1
    ret
    .size memcmp, .-memcmp
