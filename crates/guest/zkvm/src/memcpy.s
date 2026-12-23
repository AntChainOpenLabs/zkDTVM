// SPDX-License-Identifier: Apache-2.0
// RV64IM forward copy. Word and doubleword accesses are naturally aligned
// and stay within the requested ranges. memmove.s also uses this routine
// for overlapping ranges when dst <= src.

    .text
    .globl memcpy
    .p2align 2
    .type memcpy,@function
memcpy:
    // a0 = original dst (return value), a1 = src, a2 = remaining length.
    mv a3, a0
    li t0, 4
    bltu a2, t0, .Lmc_bytes

    // At most three leading bytes align src; at least four bytes remain on entry.
    andi t0, a1, 3
    beqz t0, .Lmc_src_aligned
.Lmc_align_src:
    lbu t1, 0(a1)
    sb t1, 0(a3)
    addi a1, a1, 1
    addi a3, a3, 1
    addi a2, a2, -1
    andi t0, a1, 3
    bnez t0, .Lmc_align_src

.Lmc_src_aligned:
    andi t0, a3, 3
    bnez t0, .Lmc_misaligned

    // Both pointers are word-aligned. Use ld and sd only when both are
    // also eight-byte aligned.
    or t0, a3, a1
    andi t0, t0, 7
    bnez t0, .Lmc_aligned4

    li t0, 32
    bltu a2, t0, .Lmc_double_tail
.Lmc_double32:
    ld t1, 0(a1)
    ld t2, 8(a1)
    ld t3, 16(a1)
    ld t4, 24(a1)
    sd t1, 0(a3)
    sd t2, 8(a3)
    sd t3, 16(a3)
    sd t4, 24(a3)
    addi a1, a1, 32
    addi a3, a3, 32
    addi a2, a2, -32
    bgeu a2, t0, .Lmc_double32

.Lmc_double_tail:
    // Copy whole doublewords before sharing the word and byte tails.
    li t0, 8
    bltu a2, t0, .Lmc_word_tail
.Lmc_double8:
    ld t1, 0(a1)
    sd t1, 0(a3)
    addi a1, a1, 8
    addi a3, a3, 8
    addi a2, a2, -8
    bgeu a2, t0, .Lmc_double8
    j .Lmc_word_tail

.Lmc_aligned4:
    li t0, 16
    bltu a2, t0, .Lmc_word_tail
.Lmc_word16:
    lw t1, 0(a1)
    lw t2, 4(a1)
    lw t3, 8(a1)
    lw t4, 12(a1)
    sw t1, 0(a3)
    sw t2, 4(a3)
    sw t3, 8(a3)
    sw t4, 12(a3)
    addi a1, a1, 16
    addi a3, a3, 16
    addi a2, a2, -16
    bgeu a2, t0, .Lmc_word16

.Lmc_word_tail:
    li t0, 4
    bltu a2, t0, .Lmc_bytes
.Lmc_word4:
    lw t1, 0(a1)
    sw t1, 0(a3)
    addi a1, a1, 4
    addi a3, a3, 4
    addi a2, a2, -4
    bgeu a2, t0, .Lmc_word4

.Lmc_bytes:
    beqz a2, .Lmc_done
.Lmc_byte_loop:
    lbu t1, 0(a1)
    sb t1, 0(a3)
    addi a1, a1, 1
    addi a3, a3, 1
    addi a2, a2, -1
    bnez a2, .Lmc_byte_loop
.Lmc_done:
    ret

.Lmc_misaligned:
    // Aligned source word, four byte stores to the misaligned destination.
    li t0, 4
    bltu a2, t0, .Lmc_bytes
.Lmc_mis_loop:
    lw t1, 0(a1)
    sb t1, 0(a3)
    srli t2, t1, 8
    sb t2, 1(a3)
    srli t2, t1, 16
    sb t2, 2(a3)
    srli t2, t1, 24
    sb t2, 3(a3)
    addi a1, a1, 4
    addi a3, a3, 4
    addi a2, a2, -4
    bgeu a2, t0, .Lmc_mis_loop
    j .Lmc_bytes
.Lmc_end:
    .size memcpy, .Lmc_end-memcpy
