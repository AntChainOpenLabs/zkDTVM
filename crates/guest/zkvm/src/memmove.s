// SPDX-License-Identifier: Apache-2.0
// Paired with the forward-copy implementation in memcpy.s, including dst < src
// overlap. Only overlapping ranges with dst > src require backward copying.

    .text
    .globl memmove
    .p2align 2
    .type memmove,@function
memmove:
    // Preserve a0 as the original destination and return value.
    bgeu a1, a0, memcpy
    add a4, a1, a2
    bgeu a0, a4, memcpy
    add a3, a0, a2
.Lmm_bwd:
    addi a4, a4, -1
    addi a3, a3, -1
    lbu t0, 0(a4)
    sb t0, 0(a3)
    addi a2, a2, -1
    bnez a2, .Lmm_bwd
    ret
.Lmm_end:
    .size memmove, .Lmm_end-memmove
