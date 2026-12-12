# SIMD self-tests and Q8_0 matvec kernels (PRD section 11).
# Built as its own object with AVX2 / F16C / AVX-512 / VNNI enabled (see build.zig);
# the kernel proper stays SSE-free.
.intel_syntax noprefix
.section .text

.global simd_selftest_avx2
simd_selftest_avx2:
    vpcmpeqd ymm0, ymm0, ymm0
    vpxor    ymm1, ymm1, ymm1
    vpaddd   ymm2, ymm0, ymm1
    vzeroupper
    ret

.global simd_selftest_avx512
simd_selftest_avx512:
    vpxord     zmm0, zmm0, zmm0
    vpternlogd zmm1, zmm1, zmm1, 0xFF
    kxnorw     k1, k1, k1
    vpaddd     zmm2 {k1}, zmm1, zmm0
    vzeroupper
    ret

.global simd_selftest_avx512vnni
simd_selftest_avx512vnni:
    vpxord     zmm0, zmm0, zmm0
    vpxord     zmm1, zmm1, zmm1
    vpxord     zmm2, zmm2, zmm2
    vpdpbusd   zmm2, zmm0, zmm1
    vzeroupper
    ret

# ActBlock layout (40 bytes):
#   +0:  f32 d
#   +4:  i32 bias  (= 128 * sum(q[0..32]))
#   +8:  i8  q[32]
#
# Q8_0 file block layout (34 bytes):
#   +0:  f16 d
#   +2:  i8  q[32]

# u32 q8_row_dot_avx2(const u8 *w /*rdi*/, const ActBlock *x /*rsi*/, usize nb /*rdx*/, i64 *isum /*rcx*/)
# One row of a Q8_0 dot product. Exact block-order accumulation, bit-identical to the Zig reference.
# `isum` may be null. Returns the row sum's IEEE f32 bits in eax.
.global q8_row_dot_avx2
q8_row_dot_avx2:
    vxorps     xmm0, xmm0, xmm0
    vpcmpeqw   ymm7, ymm7, ymm7
    vpsrlw     ymm7, ymm7, 15            # 16 x int16 ones
    xor        r8, r8
1:  test       rdx, rdx
    jz         9f
    vmovdqu    ymm1, [rdi + 2]           # w quants
    vmovdqu    ymm2, [rsi + 8]           # x quants
    vpsignb    ymm3, ymm1, ymm1          # |w|
    vpsignb    ymm4, ymm2, ymm1          # x with the sign of w
    vpmaddubsw ymm5, ymm3, ymm4          # pairs -> 16 x int16
    vpmaddwd   ymm5, ymm5, ymm7          # pairs -> 8 x int32
    vextracti128 xmm6, ymm5, 1
    vpaddd     xmm5, xmm5, xmm6
    vpshufd    xmm6, xmm5, 0x4E
    vpaddd     xmm5, xmm5, xmm6
    vpshufd    xmm6, xmm5, 0xB1
    vpaddd     xmm5, xmm5, xmm6
    vmovd      eax, xmm5
    movsxd     r9, eax
    add        r8, r9
    vcvtsi2ss  xmm6, xmm6, eax           # f32(isum)
    movzx      eax, word ptr [rdi]
    vmovd      xmm5, eax
    vcvtph2ps  xmm5, xmm5                # d_w
    vmulss     xmm5, xmm5, dword ptr [rsi]   # d_w * d_x
    vmulss     xmm6, xmm6, xmm5          # isum * (d_w * d_x)
    vaddss     xmm0, xmm0, xmm6
    add        rdi, 34
    add        rsi, 40
    dec        rdx
    jmp        1b
9:  test       rcx, rcx
    jz         8f
    add        [rcx], r8
8:  vmovd      eax, xmm0
    vzeroupper
    ret

# u32 q8_row_dot_avx512vnni(const u8 *w /*rdi*/, const ActBlock *x /*rsi*/, usize nb /*rdx*/, i64 *isum /*rcx*/)
# 512-bit AVX-512 VNNI Q8_0 row kernel: processes 2 blocks (64 weights) per vpdpbusd
# using the unsigned-bias identity dot(w, x) = dot(w ^ 0x80, x) - 128 * sum(x).
# Accumulates floats in exact block order so every output bit matches AVX2 and the Zig reference.
.global q8_row_dot_avx512vnni
q8_row_dot_avx512vnni:
    vxorps     xmm0, xmm0, xmm0
    mov        eax, 0x80808080
    vpbroadcastd zmm7, eax               # 64 x 0x80 for signed->unsigned flip
    xor        r8, r8
1:  cmp        rdx, 2
    jb         2f
    vmovdqu    ymm1, [rdi + 2]           # blk 0 w quants
    vinserti64x4 zmm1, zmm1, [rdi + 36], 1  # blk 1 w quants (34 + 2)
    vmovdqu    ymm2, [rsi + 8]           # blk 0 x quants
    vinserti64x4 zmm2, zmm2, [rsi + 48], 1  # blk 1 x quants (40 + 8)
    vpxord     zmm1, zmm1, zmm7          # w + 128 (unsigned)
    vpxord     zmm3, zmm3, zmm3
    vpdpbusd   zmm3, zmm1, zmm2          # 16 x i32: low 8 = blk0, high 8 = blk1
    vextracti64x4 ymm4, zmm3, 1
    # Block 0 horizontal sum -> eax
    vextracti128 xmm5, ymm3, 1
    vpaddd     xmm3, xmm3, xmm5
    vpshufd    xmm5, xmm3, 0x4E
    vpaddd     xmm3, xmm3, xmm5
    vpshufd    xmm5, xmm3, 0xB1
    vpaddd     xmm3, xmm3, xmm5
    vmovd      eax, xmm3
    sub        eax, dword ptr [rsi + 4]  # - bias0
    movsxd     r9, eax
    add        r8, r9
    vcvtsi2ss  xmm6, xmm6, eax
    movzx      eax, word ptr [rdi]
    vmovd      xmm5, eax
    vcvtph2ps  xmm5, xmm5
    vmulss     xmm5, xmm5, dword ptr [rsi]
    vmulss     xmm6, xmm6, xmm5
    vaddss     xmm0, xmm0, xmm6
    # Block 1 horizontal sum -> eax
    vextracti128 xmm5, ymm4, 1
    vpaddd     xmm4, xmm4, xmm5
    vpshufd    xmm5, xmm4, 0x4E
    vpaddd     xmm4, xmm4, xmm5
    vpshufd    xmm5, xmm4, 0xB1
    vpaddd     xmm4, xmm4, xmm5
    vmovd      eax, xmm4
    sub        eax, dword ptr [rsi + 44] # - bias1
    movsxd     r9, eax
    add        r8, r9
    vcvtsi2ss  xmm6, xmm6, eax
    movzx      eax, word ptr [rdi + 34]
    vmovd      xmm5, eax
    vcvtph2ps  xmm5, xmm5
    vmulss     xmm5, xmm5, dword ptr [rsi + 40]
    vmulss     xmm6, xmm6, xmm5
    vaddss     xmm0, xmm0, xmm6
    add        rdi, 68
    add        rsi, 80
    sub        rdx, 2
    jmp        1b
2:  test       rdx, rdx
    jz         9f
    # Odd trailing block (256-bit AVX512VL + VNNI)
    vmovdqu    ymm1, [rdi + 2]
    vmovdqu    ymm2, [rsi + 8]
    vpxord     ymm1, ymm1, ymm7
    vpxord     ymm3, ymm3, ymm3
    vpdpbusd   ymm3, ymm1, ymm2
    vextracti128 xmm5, ymm3, 1
    vpaddd     xmm3, xmm3, xmm5
    vpshufd    xmm5, xmm3, 0x4E
    vpaddd     xmm3, xmm3, xmm5
    vpshufd    xmm5, xmm3, 0xB1
    vpaddd     xmm3, xmm3, xmm5
    vmovd      eax, xmm3
    sub        eax, dword ptr [rsi + 4]
    movsxd     r9, eax
    add        r8, r9
    vcvtsi2ss  xmm6, xmm6, eax
    movzx      eax, word ptr [rdi]
    vmovd      xmm5, eax
    vcvtph2ps  xmm5, xmm5
    vmulss     xmm5, xmm5, dword ptr [rsi]
    vmulss     xmm6, xmm6, xmm5
    vaddss     xmm0, xmm0, xmm6
9:  test       rcx, rcx
    jz         8f
    add        [rcx], r8
8:  vmovd      eax, xmm0
    vzeroupper
    ret

# void q8_matvec_rows_avx2(const u8 *w /*rdi*/, const ActBlock *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 4-row register-blocked AVX2 Q8_0 matvec: loads each activation block once across 4 weight rows,
# reduces all 4 integer dot products in SIMD via vphaddd (zero GPR<->XMM stalls), and FMA-accumulates.
.global q8_matvec_rows_avx2
q8_matvec_rows_avx2:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    vpcmpeqw   ymm7, ymm7, ymm7
    vpsrlw     ymm7, ymm7, 15            # 16 x int16 ones
    mov        r10, rsi                  # save x base
    mov        r11, rdx                  # save nb
    imul       r9, r11, 34               # row_bytes = nb * 34

    cmp        rcx, 4
    jb         .Lavx2_1check
.Lavx2_4row:
    lea        rbx, [rdi + r9]           # w1
    lea        r12, [rbx + r9]           # w2
    lea        r13, [r12 + r9]           # w3
    vxorps     xmm0, xmm0, xmm0          # [r0, r1, r2, r3] f32 accumulators
    mov        rsi, r10
    mov        rdx, r11
.Lavx2_4loop:
    test       rdx, rdx
    jz         .Lavx2_4store
    prefetcht0 [rdi + 136]
    prefetcht0 [rbx + 136]
    prefetcht0 [r12 + 136]
    prefetcht0 [r13 + 136]
    vmovdqu    ymm2, [rsi + 8]           # x quants (reused across 4 rows)
    vbroadcastss xmm6, dword ptr [rsi]   # [dx, dx, dx, dx]

    vmovdqu    ymm1, [rdi + 2]
    vpsignb    ymm3, ymm1, ymm1
    vpsignb    ymm4, ymm2, ymm1
    vpmaddubsw ymm8, ymm3, ymm4
    vpmaddwd   ymm8, ymm8, ymm7

    vmovdqu    ymm1, [rbx + 2]
    vpsignb    ymm3, ymm1, ymm1
    vpsignb    ymm4, ymm2, ymm1
    vpmaddubsw ymm9, ymm3, ymm4
    vpmaddwd   ymm9, ymm9, ymm7

    vmovdqu    ymm1, [r12 + 2]
    vpsignb    ymm3, ymm1, ymm1
    vpsignb    ymm4, ymm2, ymm1
    vpmaddubsw ymm10, ymm3, ymm4
    vpmaddwd   ymm10, ymm10, ymm7

    vmovdqu    ymm1, [r13 + 2]
    vpsignb    ymm3, ymm1, ymm1
    vpsignb    ymm4, ymm2, ymm1
    vpmaddubsw ymm11, ymm3, ymm4
    vpmaddwd   ymm11, ymm11, ymm7

    # Horizontal reduce 4 x ymm -> xmm8 = [dot0, dot1, dot2, dot3]
    vphaddd    ymm8, ymm8, ymm9
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm8, ymm8, ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9
    vcvtdq2ps  xmm8, xmm8

    movzx      eax, word ptr [rdi]
    vmovd      xmm5, eax
    vpinsrw    xmm5, xmm5, word ptr [rbx], 1
    vpinsrw    xmm5, xmm5, word ptr [r12], 2
    vpinsrw    xmm5, xmm5, word ptr [r13], 3
    vcvtph2ps  xmm5, xmm5
    vmulps     xmm5, xmm5, xmm6
    vmulps     xmm8, xmm8, xmm5
    vaddps     xmm0, xmm0, xmm8

    add        rdi, 34
    add        rbx, 34
    add        r12, 34
    add        r13, 34
    add        rsi, 40
    dec        rdx
    jmp        .Lavx2_4loop
.Lavx2_4store:
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lavx2_4row

.Lavx2_1check:
    test       rcx, rcx
    jz         .Lavx2_done
0:  vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
1:  test       rdx, rdx
    jz         2f
    vmovdqu    ymm1, [rdi + 2]
    vmovdqu    ymm2, [rsi + 8]
    vpsignb    ymm3, ymm1, ymm1
    vpsignb    ymm4, ymm2, ymm1
    vpmaddubsw ymm5, ymm3, ymm4
    vpmaddwd   ymm5, ymm5, ymm7
    vextracti128 xmm6, ymm5, 1
    vpaddd     xmm5, xmm5, xmm6
    vpshufd    xmm6, xmm5, 0x4E
    vpaddd     xmm5, xmm5, xmm6
    vpshufd    xmm6, xmm5, 0xB1
    vpaddd     xmm5, xmm5, xmm6
    vmovd      eax, xmm5
    vcvtsi2ss  xmm6, xmm6, eax
    movzx      eax, word ptr [rdi]
    vmovd      xmm5, eax
    vcvtph2ps  xmm5, xmm5
    vmulss     xmm5, xmm5, dword ptr [rsi]
    vmulss     xmm6, xmm6, xmm5
    vaddss     xmm0, xmm0, xmm6
    add        rdi, 34
    add        rsi, 40
    dec        rdx
    jmp        1b
2:  vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        0b
.Lavx2_done:
    vzeroupper
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# Helper macros for 4-row register-blocked AVX-512 VNNI matvec.
# Each macro accumulates blocks in exact sequential order into \acc so every output bit
# matches the 1-row VNNI, AVX2, and Zig scalar paths.
.macro vnni_pair_row ptr, acc
    prefetcht0 [\ptr + 136]
    vmovdqu      ymm1, [\ptr + 2]
    vinserti64x4 zmm1, zmm1, [\ptr + 36], 1
    vpxord       zmm1, zmm1, zmm7
    vpxord       zmm3, zmm3, zmm3
    vpdpbusd     zmm3, zmm1, zmm2
    vextracti64x4 ymm4, zmm3, 1
    vextracti128 xmm5, ymm3, 1
    vpaddd       xmm3, xmm3, xmm5
    vpshufd      xmm5, xmm3, 0x4E
    vpaddd       xmm3, xmm3, xmm5
    vpshufd      xmm5, xmm3, 0xB1
    vpaddd       xmm3, xmm3, xmm5
    vmovd        eax, xmm3
    sub          eax, dword ptr [rsi + 4]
    vcvtsi2ss    xmm6, xmm6, eax
    movzx        eax, word ptr [\ptr]
    vmovd        xmm5, eax
    vcvtph2ps    xmm5, xmm5
    vmulss       xmm5, xmm5, xmm11
    vmulss       xmm6, xmm6, xmm5
    vaddss       \acc, \acc, xmm6
    vextracti128 xmm5, ymm4, 1
    vpaddd       xmm4, xmm4, xmm5
    vpshufd      xmm5, xmm4, 0x4E
    vpaddd       xmm4, xmm4, xmm5
    vpshufd      xmm5, xmm4, 0xB1
    vpaddd       xmm4, xmm4, xmm5
    vmovd        eax, xmm4
    sub          eax, dword ptr [rsi + 44]
    vcvtsi2ss    xmm6, xmm6, eax
    movzx        eax, word ptr [\ptr + 34]
    vmovd        xmm5, eax
    vcvtph2ps    xmm5, xmm5
    vmulss       xmm5, xmm5, xmm12
    vmulss       xmm6, xmm6, xmm5
    vaddss       \acc, \acc, xmm6
    add          \ptr, 68
.endm

.macro vnni_odd_row ptr, acc
    vmovdqu      ymm1, [\ptr + 2]
    vpxord       ymm1, ymm1, ymm7
    vpxord       ymm3, ymm3, ymm3
    vpdpbusd     ymm3, ymm1, ymm2
    vextracti128 xmm5, ymm3, 1
    vpaddd       xmm3, xmm3, xmm5
    vpshufd      xmm5, xmm3, 0x4E
    vpaddd       xmm3, xmm3, xmm5
    vpshufd      xmm5, xmm3, 0xB1
    vpaddd       xmm3, xmm3, xmm5
    vmovd        eax, xmm3
    sub          eax, dword ptr [rsi + 4]
    vcvtsi2ss    xmm6, xmm6, eax
    movzx        eax, word ptr [\ptr]
    vmovd        xmm5, eax
    vcvtph2ps    xmm5, xmm5
    vmulss       xmm5, xmm5, xmm11
    vmulss       xmm6, xmm6, xmm5
    vaddss       \acc, \acc, xmm6
    add          \ptr, 34
.endm

# void q8_matvec_rows_avx512vnni(const u8 *w /*rdi*/, const ActBlock *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# Fully-vectorized 4-row x 2-block 512-bit AVX-512 VNNI Q8_0 matvec:
# computes 8 block dots per iteration with 4 vpdpbusd instructions, reduces all 8
# horizontally in SIMD via vshufi32x4 + vpermt2d (zero GPR<->XMM dot stalls),
# batch-converts 8 f16 weight scales with one vcvtph2ps, and FMA-accumulates in ymm0.
.global q8_matvec_rows_avx512vnni
q8_matvec_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    mov        eax, 0x80808080
    vpbroadcastd zmm7, eax
    vmovdqu32  zmm15, [rip + .Lvnni_perm_idx]
    mov        r10, rsi                  # x base
    mov        r11, rdx                  # nb
    imul       r9, r11, 34               # row_bytes = nb * 34

    cmp        rcx, 4
    jb         .Lvnni_1check
.Lvnni_4row:
    lea        rbx, [rdi + r9]           # w1
    lea        r12, [rbx + r9]           # w2
    lea        r13, [r12 + r9]           # w3
    vxorps     xmm0, xmm0, xmm0          # [r0, r1, r2, r3] exact block-order accumulators
    mov        rsi, r10
    mov        rdx, r11
.Lvnni_4loop:
    cmp        rdx, 2
    jb         .Lvnni_4tail
    prefetcht0 [rdi + 408]
    prefetcht0 [rbx + 408]
    prefetcht0 [r12 + 408]
    prefetcht0 [r13 + 408]

    # Load activation pair once: quants (zmm2), biases (ymm4), scales (ymm6)
    vmovdqu      ymm2, [rsi + 8]
    vinserti64x4 zmm2, zmm2, [rsi + 48], 1
    vmovd        xmm4, dword ptr [rsi + 4]
    vpinsrd      xmm4, xmm4, dword ptr [rsi + 44], 1
    vpbroadcastq ymm4, xmm4              # [bias0, bias1] x 4
    vmovss       xmm6, dword ptr [rsi]
    vinsertps    xmm6, xmm6, dword ptr [rsi + 40], 0x10
    vpbroadcastq ymm6, xmm6              # [dx0, dx1] x 4

    # 4 weight rows x 2 blocks -> 4 x vpdpbusd
    vmovdqu      ymm1, [rdi + 2]
    vinserti64x4 zmm1, zmm1, [rdi + 36], 1
    vpxord       zmm1, zmm1, zmm7
    vpxord       zmm10, zmm10, zmm10
    vpdpbusd     zmm10, zmm1, zmm2

    vmovdqu      ymm1, [rbx + 2]
    vinserti64x4 zmm1, zmm1, [rbx + 36], 1
    vpxord       zmm1, zmm1, zmm7
    vpxord       zmm11, zmm11, zmm11
    vpdpbusd     zmm11, zmm1, zmm2

    vmovdqu      ymm1, [r12 + 2]
    vinserti64x4 zmm1, zmm1, [r12 + 36], 1
    vpxord       zmm1, zmm1, zmm7
    vpxord       zmm12, zmm12, zmm12
    vpdpbusd     zmm12, zmm1, zmm2

    vmovdqu      ymm1, [r13 + 2]
    vinserti64x4 zmm1, zmm1, [r13 + 36], 1
    vpxord       zmm1, zmm1, zmm7
    vpxord       zmm13, zmm13, zmm13
    vpdpbusd     zmm13, zmm1, zmm2

    # Horizontal reduce all 8 block dots simultaneously in SIMD -> ymm16
    vshufi32x4   zmm16, zmm10, zmm11, 0x88
    vshufi32x4   zmm17, zmm10, zmm11, 0xDD
    vpaddd       zmm16, zmm16, zmm17
    vshufi32x4   zmm18, zmm12, zmm13, 0x88
    vshufi32x4   zmm19, zmm12, zmm13, 0xDD
    vpaddd       zmm18, zmm18, zmm19

    vpshufd      zmm17, zmm16, 0x4E
    vpaddd       zmm16, zmm16, zmm17
    vpshufd      zmm17, zmm16, 0xB1
    vpaddd       zmm16, zmm16, zmm17

    vpshufd      zmm19, zmm18, 0x4E
    vpaddd       zmm18, zmm18, zmm19
    vpshufd      zmm19, zmm18, 0xB1
    vpaddd       zmm18, zmm18, zmm19

    vpermt2d     zmm16, zmm15, zmm18     # ymm16 = [r0b0, r0b1, r1b0, r1b1, r2b0, r2b1, r3b0, r3b1]
    vpsubd       ymm16, ymm16, ymm4      # subtract VNNI unsigned biases
    vcvtdq2ps    ymm16, ymm16

    # Batch-load & convert all 8 f16 weight scales -> ymm5, exact block-order add into xmm0
    movzx        eax, word ptr [rdi]
    vmovd        xmm5, eax
    vpinsrw      xmm5, xmm5, word ptr [rdi + 34], 1
    vpinsrw      xmm5, xmm5, word ptr [rbx], 2
    vpinsrw      xmm5, xmm5, word ptr [rbx + 34], 3
    vpinsrw      xmm5, xmm5, word ptr [r12], 4
    vpinsrw      xmm5, xmm5, word ptr [r12 + 34], 5
    vpinsrw      xmm5, xmm5, word ptr [r13], 6
    vpinsrw      xmm5, xmm5, word ptr [r13 + 34], 7
    vcvtph2ps    ymm5, xmm5
    vmulps       ymm5, ymm5, ymm6        # dw * dx (8 lanes)
    vmulps       ymm16, ymm16, ymm5      # dot * (dw * dx) (8 lanes)
    vextractf32x4 xmm5, ymm16, 1         # [r2b0, r2b1, r3b0, r3b1]
    vshufps      xmm6, xmm16, xmm5, 0x88 # [r0b0, r1b0, r2b0, r3b0]
    vshufps      xmm5, xmm16, xmm5, 0xDD # [r0b1, r1b1, r2b1, r3b1]
    vaddps       xmm0, xmm0, xmm6
    vaddps       xmm0, xmm0, xmm5

    add          rdi, 68
    add          rbx, 68
    add          r12, 68
    add          r13, 68
    add          rsi, 80
    sub          rdx, 2
    jmp          .Lvnni_4loop

.Lvnni_4tail:
    test         rdx, rdx
    jz           .Lvnni_4store
    # Optional odd trailing block
    vmovss       xmm8, xmm0, xmm0
    vshufps      xmm9, xmm0, xmm0, 0x55
    vshufps      xmm10, xmm0, xmm0, 0xAA
    vshufps      xmm14, xmm0, xmm0, 0xFF
    vmovdqu      ymm2, [rsi + 8]
    vmovss       xmm11, dword ptr [rsi]
    vnni_odd_row rdi, xmm8
    vnni_odd_row rbx, xmm9
    vnni_odd_row r12, xmm10
    vnni_odd_row r13, xmm14
    vunpcklps    xmm8, xmm8, xmm9
    vunpcklps    xmm10, xmm10, xmm14
    vmovlhps     xmm0, xmm8, xmm10
.Lvnni_4store:
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13                  # r13 already sits at start of next 4-row tile
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lvnni_4row

.Lvnni_1check:
    test       rcx, rcx
    jz         .Lvnni_done
    # Remaining 1..3 rows
0:  vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
1:  cmp        rdx, 2
    jb         2f
    vmovdqu      ymm2, [rsi + 8]
    vinserti64x4 zmm2, zmm2, [rsi + 48], 1
    vmovss       xmm11, dword ptr [rsi]
    vmovss       xmm12, dword ptr [rsi + 40]
    vnni_pair_row rdi, xmm0
    add        rsi, 80
    sub        rdx, 2
    jmp        1b
2:  test       rdx, rdx
    jz         3f
    vmovdqu    ymm2, [rsi + 8]
    vmovss     xmm11, dword ptr [rsi]
    vnni_odd_row rdi, xmm0
3:  vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        0b
.Lvnni_done:
    vzeroupper
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# u64 simd_mem_read_sum_avx2(const u8 *ptr /*rdi*/, usize bytes /*rsi*/)
# Streaming 4x32B AVX2 read-sum for measuring VM DRAM read bandwidth ceiling (PRD 1.4 & 15).
.global simd_mem_read_sum_avx2
simd_mem_read_sum_avx2:
    vpxor      ymm0, ymm0, ymm0
    vpxor      ymm1, ymm1, ymm1
    vpxor      ymm2, ymm2, ymm2
    vpxor      ymm3, ymm3, ymm3
    shr        rsi, 7                    # 128 bytes per iter
    jz         2f
1:  vpaddq     ymm0, ymm0, [rdi]
    vpaddq     ymm1, ymm1, [rdi + 32]
    vpaddq     ymm2, ymm2, [rdi + 64]
    vpaddq     ymm3, ymm3, [rdi + 96]
    add        rdi, 128
    dec        rsi
    jnz        1b
2:  vpaddq     ymm0, ymm0, ymm1
    vpaddq     ymm2, ymm2, ymm3
    vpaddq     ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddq     xmm0, xmm0, xmm1
    vpsrldq    xmm1, xmm0, 8
    vpaddq     xmm0, xmm0, xmm1
    vmovq      rax, xmm0
    vzeroupper
    ret

# u64 simd_mem_read_sum_avx512(const u8 *ptr /*rdi*/, usize bytes /*rsi*/)
# Streaming 4x64B AVX-512 read-sum for measuring VM DRAM read bandwidth ceiling (PRD 1.4 & 15).
.global simd_mem_read_sum_avx512
simd_mem_read_sum_avx512:
    vpxord     zmm0, zmm0, zmm0
    vpxord     zmm1, zmm1, zmm1
    vpxord     zmm2, zmm2, zmm2
    vpxord     zmm3, zmm3, zmm3
    shr        rsi, 8                    # 256 bytes per iter
    jz         2f
1:  vpaddq     zmm0, zmm0, [rdi]
    vpaddq     zmm1, zmm1, [rdi + 64]
    vpaddq     zmm2, zmm2, [rdi + 128]
    vpaddq     zmm3, zmm3, [rdi + 192]
    add        rdi, 256
    dec        rsi
    jnz        1b
2:  vpaddq     zmm0, zmm0, zmm1
    vpaddq     zmm2, zmm2, zmm3
    vpaddq     zmm0, zmm0, zmm2
    vextracti64x4 ymm1, zmm0, 1
    vpaddq     ymm0, ymm0, ymm1
    vextracti128 xmm1, ymm0, 1
    vpaddq     xmm0, xmm0, xmm1
    vpsrldq    xmm1, xmm0, 8
    vpaddq     xmm0, xmm0, xmm1
    vmovq      rax, xmm0
    vzeroupper
    ret

.section .rodata
.align 64
.Lvnni_perm_idx:
    .long 0, 4, 8, 12, 16, 20, 24, 28, 0, 0, 0, 0, 0, 0, 0, 0
.Lq6_sc_perm:
    .long 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3
.Lq4_p0:
    .long 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1
.Lq4_p1:
    .long 2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3
.Lq4_p2:
    .long 4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5
.Lq4_p3:
    .long 6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7

.section .text

# ==============================================================================
# M7 Multi-Quant Kernels: F16, Q4_K, and Q6_K (AVX2 + AVX-512 / VNNI)
# ==============================================================================

# void f16_matvec_rows_avx2(const u8 *w /*rdi*/, const f32 *x /*rsi*/, usize cols /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 4-row register-blocked AVX2 + F16C + FMA matrix-vector product (cols must be multiple of 8).
.global f16_matvec_rows_avx2
f16_matvec_rows_avx2:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    mov        r10, rsi
    mov        r11, rdx
    lea        r9, [r11 * 2]             # row_bytes = cols * 2

    cmp        rcx, 4
    jb         .Lf16_avx2_1check
.Lf16_avx2_4row:
    lea        rbx, [rdi + r9]
    lea        r12, [rbx + r9]
    lea        r13, [r12 + r9]
    vxorps     ymm0, ymm0, ymm0
    vxorps     ymm8, ymm8, ymm8
    vxorps     ymm9, ymm9, ymm9
    vxorps     ymm10, ymm10, ymm10
    mov        rsi, r10
    mov        rdx, r11
.Lf16_avx2_4loop:
    cmp        rdx, 8
    jb         .Lf16_avx2_4store
    vmovups    ymm2, [rsi]
    vcvtph2ps  ymm1, xmmword ptr [rdi]
    vfmadd231ps ymm0, ymm1, ymm2
    vcvtph2ps  ymm1, xmmword ptr [rbx]
    vfmadd231ps ymm8, ymm1, ymm2
    vcvtph2ps  ymm1, xmmword ptr [r12]
    vfmadd231ps ymm9, ymm1, ymm2
    vcvtph2ps  ymm1, xmmword ptr [r13]
    vfmadd231ps ymm10, ymm1, ymm2
    add        rdi, 16
    add        rbx, 16
    add        r12, 16
    add        r13, 16
    add        rsi, 32
    sub        rdx, 8
    jmp        .Lf16_avx2_4loop
.Lf16_avx2_4store:
    vhaddps    ymm0, ymm0, ymm8
    vhaddps    ymm9, ymm9, ymm10
    vhaddps    ymm0, ymm0, ymm9
    vextractf128 xmm1, ymm0, 1
    vaddps     xmm0, xmm0, xmm1
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lf16_avx2_4row

.Lf16_avx2_1check:
    test       rcx, rcx
    jz         .Lf16_avx2_done
0:  vxorps     ymm0, ymm0, ymm0
    mov        rsi, r10
    mov        rdx, r11
1:  cmp        rdx, 8
    jb         2f
    vmovups    ymm2, [rsi]
    vcvtph2ps  ymm1, xmmword ptr [rdi]
    vfmadd231ps ymm0, ymm1, ymm2
    add        rdi, 16
    add        rsi, 32
    sub        rdx, 8
    jmp        1b
2:  vextractf128 xmm1, ymm0, 1
    vaddps     xmm0, xmm0, xmm1
    vhaddps    xmm0, xmm0, xmm0
    vhaddps    xmm0, xmm0, xmm0
    vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        0b
.Lf16_avx2_done:
    vzeroupper
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# void f16_matvec_rows_avx512(const u8 *w /*rdi*/, const f32 *x /*rsi*/, usize cols /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 4-row register-blocked 512-bit AVX-512F F16 matrix-vector product (cols must be multiple of 16).
.global f16_matvec_rows_avx512
f16_matvec_rows_avx512:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    mov        r10, rsi
    mov        r11, rdx
    lea        r9, [r11 * 2]

    cmp        rcx, 4
    jb         .Lf16_512_1check
.Lf16_512_4row:
    lea        rbx, [rdi + r9]
    lea        r12, [rbx + r9]
    lea        r13, [r12 + r9]
    vxorps     zmm0, zmm0, zmm0
    vxorps     zmm8, zmm8, zmm8
    vxorps     zmm9, zmm9, zmm9
    vxorps     zmm10, zmm10, zmm10
    mov        rsi, r10
    mov        rdx, r11
.Lf16_512_4loop:
    cmp        rdx, 16
    jb         .Lf16_512_4store
    vmovups    zmm2, [rsi]
    vcvtph2ps  zmm1, ymmword ptr [rdi]
    vfmadd231ps zmm0, zmm1, zmm2
    vcvtph2ps  zmm1, ymmword ptr [rbx]
    vfmadd231ps zmm8, zmm1, zmm2
    vcvtph2ps  zmm1, ymmword ptr [r12]
    vfmadd231ps zmm9, zmm1, zmm2
    vcvtph2ps  zmm1, ymmword ptr [r13]
    vfmadd231ps zmm10, zmm1, zmm2
    add        rdi, 32
    add        rbx, 32
    add        r12, 32
    add        r13, 32
    add        rsi, 64
    sub        rdx, 16
    jmp        .Lf16_512_4loop
.Lf16_512_4store:
    vextractf64x4 ymm1, zmm0, 1
    vaddps     ymm0, ymm0, ymm1
    vextractf64x4 ymm1, zmm8, 1
    vaddps     ymm8, ymm8, ymm1
    vextractf64x4 ymm1, zmm9, 1
    vaddps     ymm9, ymm9, ymm1
    vextractf64x4 ymm1, zmm10, 1
    vaddps     ymm10, ymm10, ymm1
    vhaddps    ymm0, ymm0, ymm8
    vhaddps    ymm9, ymm9, ymm10
    vhaddps    ymm0, ymm0, ymm9
    vextractf128 xmm1, ymm0, 1
    vaddps     xmm0, xmm0, xmm1
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lf16_512_4row

.Lf16_512_1check:
    test       rcx, rcx
    jz         .Lf16_512_done
0:  vxorps     zmm0, zmm0, zmm0
    mov        rsi, r10
    mov        rdx, r11
1:  cmp        rdx, 16
    jb         2f
    vmovups    zmm2, [rsi]
    vcvtph2ps  zmm1, ymmword ptr [rdi]
    vfmadd231ps zmm0, zmm1, zmm2
    add        rdi, 32
    add        rsi, 64
    sub        rdx, 16
    jmp        1b
2:  vextractf64x4 ymm1, zmm0, 1
    vaddps     ymm0, ymm0, ymm1
    vextractf128 xmm1, ymm0, 1
    vaddps     xmm0, xmm0, xmm1
    vhaddps    xmm0, xmm0, xmm0
    vhaddps    xmm0, xmm0, xmm0
    vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        0b
.Lf16_512_done:
    vzeroupper
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# ActBlockK layout (320 bytes):
#   +0:   f32  d
#   +32:  i8   qs[256]
#   +288: i16  bsums[16]
#
# block_q4_K layout (144 bytes, 256 elements):
#   +0:  f16 d
#   +2:  f16 dmin
#   +4:  u8  scales[12]
#   +16: u8  qs[128]

# Helper macro for 4-row AVX2 Q4_K: computes dot (ymm) and min_sum (xmm) for one row.
# Clobbers eax, r14d, r15d, ymm1..ymm5, [rsp+0..31]. Preserves xmm0, ymm14, ymm15, [rsp+32..47] (paired bsums).
.macro q4k_avx2_row ptr, dot_ymm, min_xmm
    prefetcht0 [\ptr + 288]
    mov        eax, dword ptr [\ptr + 4]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    vmovd      xmm1, r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    mov        r15d, dword ptr [\ptr + 12]
    mov        r14d, r15d
    and        r14d, 0x0F0F0F0F
    or         eax, r14d
    vpinsrd    xmm1, xmm1, eax, 1
    vpmovzxbd  ymm1, xmm1
    vmovdqu    [rsp], ymm1

    mov        eax, dword ptr [\ptr + 8]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    vmovd      xmm2, r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    shr        r15d, 4
    and        r15d, 0x0F0F0F0F
    or         eax, r15d
    vpinsrd    xmm2, xmm2, eax, 1
    vpmovzxbw  xmm2, xmm2
    vpmaddwd   \min_xmm, xmm2, xmmword ptr [rsp + 32]

    vpxor      \dot_ymm, \dot_ymm, \dot_ymm
    .irp grp, 0, 1, 2, 3
        vmovdqu    ymm1, [\ptr + 16 + \grp * 32]
        vpand      ymm2, ymm1, ymm15
        vpsrlw     ymm3, ymm1, 4
        vpand      ymm3, ymm3, ymm15

        vpmaddubsw ymm4, ymm2, [rsi + 32 + \grp * 64]
        vpmaddwd   ymm4, ymm4, ymm14
        vpbroadcastd ymm5, dword ptr [rsp + \grp * 8]
        vpmulld    ymm4, ymm4, ymm5
        vpaddd     \dot_ymm, \dot_ymm, ymm4

        vpmaddubsw ymm4, ymm3, [rsi + 32 + \grp * 64 + 32]
        vpmaddwd   ymm4, ymm4, ymm14
        vpbroadcastd ymm5, dword ptr [rsp + \grp * 8 + 4]
        vpmulld    ymm4, ymm4, ymm5
        vpaddd     \dot_ymm, \dot_ymm, ymm4
    .endr
.endm

# void q4k_matvec_rows_avx2(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 4-row register-blocked AVX2 Q4_K matvec (0-ULP bit-identical to scalar reference).
.global q4k_matvec_rows_avx2
q4k_matvec_rows_avx2:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    sub        rsp, 48                   # [rsp+0..31] = 8 x i32 scales; [rsp+32..47] = 8 x i16 paired bsums
    mov        eax, 0x0F0F0F0F
    vmovd      xmm15, eax
    vpbroadcastd ymm15, xmm15            # 32 x 0x0F nibble mask
    vpcmpeqw   ymm14, ymm14, ymm14
    vpsrlw     ymm14, ymm14, 15          # 16 x i16 ones
    mov        r10, rsi                  # x base
    mov        r11, rdx                  # nb
    imul       r9, r11, 144              # row_bytes = nb * 144

    cmp        rcx, 4
    jb         .Lq4k_avx2_1check
.Lq4k_avx2_4row:
    lea        rbx, [rdi + r9]
    lea        r12, [rbx + r9]
    lea        r13, [r12 + r9]
    vxorps     xmm0, xmm0, xmm0          # [r0, r1, r2, r3]
    mov        rsi, r10
    mov        rdx, r11
.Lq4k_avx2_4blk:
    test       rdx, rdx
    jz         .Lq4k_avx2_4store
    # Compute paired bsums once for all 4 rows
    vmovdqu    ymm3, [rsi + 288]
    vphaddw    ymm3, ymm3, ymm3
    vextracti128 xmm4, ymm3, 1
    vpunpcklqdq xmm3, xmm3, xmm4
    vmovdqu    [rsp + 32], xmm3

    q4k_avx2_row rdi, ymm10, xmm6
    q4k_avx2_row rbx, ymm11, xmm7
    q4k_avx2_row r12, ymm12, xmm8
    q4k_avx2_row r13, ymm13, xmm9

    # Horizontal reduce 4 x ymm dots -> xmm10, 4 x xmm mins -> xmm6
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm12, ymm12, ymm13
    vphaddd    ymm10, ymm10, ymm12
    vextracti128 xmm11, ymm10, 1
    vpaddd     xmm10, xmm10, xmm11
    vcvtdq2ps  xmm10, xmm10

    vphaddd    xmm6, xmm6, xmm7
    vphaddd    xmm8, xmm8, xmm9
    vphaddd    xmm6, xmm6, xmm8
    vcvtdq2ps  xmm6, xmm6

    # Batch-convert [d0, dm0, d1, dm1, d2, dm2, d3, dm3] in one vcvtph2ps
    vmovd      xmm3, dword ptr [rdi]
    vpinsrd    xmm3, xmm3, dword ptr [rbx], 1
    vpinsrd    xmm3, xmm3, dword ptr [r12], 2
    vpinsrd    xmm3, xmm3, dword ptr [r13], 3
    vcvtph2ps  ymm3, xmm3
    vextractf128 xmm4, ymm3, 1
    vshufps    xmm5, xmm3, xmm4, 0x88    # [d0..d3]
    vshufps    xmm4, xmm3, xmm4, 0xDD    # [dm0..dm3]
    vbroadcastss xmm2, dword ptr [rsi]
    vmulps     xmm4, xmm4, xmm2          # dmin * x.d
    vfnmadd231ps xmm0, xmm6, xmm4        # acc -= (dmin * x.d) * min_sum
    vmulps     xmm5, xmm5, xmm2          # d * x.d
    vfmadd231ps xmm0, xmm10, xmm5        # acc += (d * x.d) * isum

    add        rdi, 144
    add        rbx, 144
    add        r12, 144
    add        r13, 144
    add        rsi, 320
    dec        rdx
    jmp        .Lq4k_avx2_4blk
.Lq4k_avx2_4store:
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lq4k_avx2_4row

.Lq4k_avx2_1check:
    test       rcx, rcx
    jz         .Lq4k_avx2_done
.Lq4k_avx2_row:
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq4k_avx2_blk:
    test       rdx, rdx
    jz         .Lq4k_avx2_store
    vmovdqu    ymm3, [rsi + 288]
    vphaddw    ymm3, ymm3, ymm3
    vextracti128 xmm4, ymm3, 1
    vpunpcklqdq xmm3, xmm3, xmm4
    vmovdqu    [rsp + 32], xmm3
    q4k_avx2_row rdi, ymm10, xmm6

    vpshufd    xmm3, xmm6, 0x4E
    vpaddd     xmm6, xmm6, xmm3
    vpshufd    xmm3, xmm6, 0xB1
    vpaddd     xmm6, xmm6, xmm3
    vcvtdq2ps  xmm6, xmm6
    movzx      eax, word ptr [rdi + 2]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vfnmadd231ss xmm0, xmm6, xmm3

    vextracti128 xmm4, ymm10, 1
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0x4E
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0xB1
    vpaddd     xmm10, xmm10, xmm4
    vcvtdq2ps  xmm10, xmm10
    movzx      eax, word ptr [rdi]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vfmadd231ss xmm0, xmm10, xmm3

    add        rdi, 144
    add        rsi, 320
    dec        rdx
    jmp        .Lq4k_avx2_blk
.Lq4k_avx2_store:
    vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        .Lq4k_avx2_row

.Lq4k_avx2_done:
    vzeroupper
    add        rsp, 48
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# Helper macro for 4-row AVX-512 VNNI Q4_K (zero stack spills, preloaded x in zmm24..zmm27,
# paired bsums in xmm28, scale permute indices in zmm20..zmm23, nibble mask in ymm15).
.macro q4k_512_row ptr, dot_zmm, min_xmm
    prefetcht0 [\ptr + 576]
    mov        eax, dword ptr [\ptr + 4]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    vmovd      xmm1, r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    mov        r15d, dword ptr [\ptr + 12]
    mov        r14d, r15d
    and        r14d, 0x0F0F0F0F
    or         eax, r14d
    vpinsrd    xmm1, xmm1, eax, 1
    vpmovzxbd  ymm1, xmm1                # zmm1[0..7] = 8 x i32 scales

    mov        eax, dword ptr [\ptr + 8]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    vmovd      xmm2, r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    shr        r15d, 4
    and        r15d, 0x0F0F0F0F
    or         eax, r15d
    vpinsrd    xmm2, xmm2, eax, 1
    vpmovzxbw  xmm2, xmm2
    vpmaddwd   \min_xmm, xmm2, xmm28     # 4 x i32 min partial sums

    # Group 0 (elems 0..63)
    vmovdqu      ymm2, [\ptr + 16]
    vpand        ymm3, ymm2, ymm15
    vpsrlw       ymm4, ymm2, 4
    vpand        ymm4, ymm4, ymm15
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpxord       zmm4, zmm4, zmm4
    vpdpbusd     zmm4, zmm3, zmm24
    vpermd       zmm5, zmm20, zmm1
    vpmulld      \dot_zmm, zmm4, zmm5

    # Group 1 (elems 64..127)
    vmovdqu      ymm2, [\ptr + 48]
    vpand        ymm3, ymm2, ymm15
    vpsrlw       ymm4, ymm2, 4
    vpand        ymm4, ymm4, ymm15
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpxord       zmm4, zmm4, zmm4
    vpdpbusd     zmm4, zmm3, zmm25
    vpermd       zmm5, zmm21, zmm1
    vpmulld      zmm4, zmm4, zmm5
    vpaddd       \dot_zmm, \dot_zmm, zmm4

    # Group 2 (elems 128..191)
    vmovdqu      ymm2, [\ptr + 80]
    vpand        ymm3, ymm2, ymm15
    vpsrlw       ymm4, ymm2, 4
    vpand        ymm4, ymm4, ymm15
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpxord       zmm4, zmm4, zmm4
    vpdpbusd     zmm4, zmm3, zmm26
    vpermd       zmm5, zmm22, zmm1
    vpmulld      zmm4, zmm4, zmm5
    vpaddd       \dot_zmm, \dot_zmm, zmm4

    # Group 3 (elems 192..255)
    vmovdqu      ymm2, [\ptr + 112]
    vpand        ymm3, ymm2, ymm15
    vpsrlw       ymm4, ymm2, 4
    vpand        ymm4, ymm4, ymm15
    vinserti64x4 zmm3, zmm3, ymm4, 1
    vpxord       zmm4, zmm4, zmm4
    vpdpbusd     zmm4, zmm3, zmm27
    vpermd       zmm5, zmm23, zmm1
    vpmulld      zmm4, zmm4, zmm5
    vpaddd       \dot_zmm, \dot_zmm, zmm4
.endm

# void q4k_matvec_rows_avx512vnni(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 4-row register-blocked 512-bit AVX-512 VNNI Q4_K matvec (zero stack spills, 4x activation reuse,
# single-instruction vpermd scale broadcast, 8-lane batch vcvtph2ps, 0-ULP scalar parity).
.global q4k_matvec_rows_avx512vnni
q4k_matvec_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    mov        eax, 0x0F0F0F0F
    vpbroadcastd ymm15, eax
    vmovdqu32  zmm20, [rip + .Lq4_p0]
    vmovdqu32  zmm21, [rip + .Lq4_p1]
    vmovdqu32  zmm22, [rip + .Lq4_p2]
    vmovdqu32  zmm23, [rip + .Lq4_p3]
    mov        r10, rsi
    mov        r11, rdx
    imul       r9, r11, 144

    cmp        rcx, 4
    jb         .Lq4k_512_1check
.Lq4k_512_4row:
    lea        rbx, [rdi + r9]
    lea        r12, [rbx + r9]
    lea        r13, [r12 + r9]
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq4k_512_4blk:
    test       rdx, rdx
    jz         .Lq4k_512_4store

    # Preload full 256-byte activation block + paired bsums + d ONCE across all 4 rows
    vmovdqu32  zmm24, [rsi + 32]
    vmovdqu32  zmm25, [rsi + 96]
    vmovdqu32  zmm26, [rsi + 160]
    vmovdqu32  zmm27, [rsi + 224]
    vmovdqu    ymm3, [rsi + 288]
    vphaddw    ymm3, ymm3, ymm3
    vextracti128 xmm4, ymm3, 1
    vpunpcklqdq xmm3, xmm3, xmm4
    vmovdqa32  xmm28, xmm3
    vbroadcastss xmm29, dword ptr [rsi]

    q4k_512_row rdi, zmm10, xmm6
    q4k_512_row rbx, zmm11, xmm7
    q4k_512_row r12, zmm12, xmm8
    q4k_512_row r13, zmm13, xmm9

    # Fold 4 x zmm -> 4 x ymm -> xmm10 = [dot0..dot3]
    vextracti64x4 ymm1, zmm10, 1
    vpaddd     ymm10, ymm10, ymm1
    vextracti64x4 ymm1, zmm11, 1
    vpaddd     ymm11, ymm11, ymm1
    vextracti64x4 ymm1, zmm12, 1
    vpaddd     ymm12, ymm12, ymm1
    vextracti64x4 ymm1, zmm13, 1
    vpaddd     ymm13, ymm13, ymm1
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm12, ymm12, ymm13
    vphaddd    ymm10, ymm10, ymm12
    vextracti128 xmm11, ymm10, 1
    vpaddd     xmm10, xmm10, xmm11
    vcvtdq2ps  xmm10, xmm10

    # Reduce 4 x xmm min sums -> xmm6 = [min0..min3]
    vphaddd    xmm6, xmm6, xmm7
    vphaddd    xmm8, xmm8, xmm9
    vphaddd    xmm6, xmm6, xmm8
    vcvtdq2ps  xmm6, xmm6

    # Batch-convert all 8 f16 scales (d0,dm0..d3,dm3) in one vcvtph2ps
    vmovd      xmm3, dword ptr [rdi]
    vpinsrd    xmm3, xmm3, dword ptr [rbx], 1
    vpinsrd    xmm3, xmm3, dword ptr [r12], 2
    vpinsrd    xmm3, xmm3, dword ptr [r13], 3
    vcvtph2ps  ymm3, xmm3
    vextractf128 xmm4, ymm3, 1
    vshufps    xmm5, xmm3, xmm4, 0x88    # [d0..d3]
    vshufps    xmm4, xmm3, xmm4, 0xDD    # [dm0..dm3]
    vmulps     xmm4, xmm4, xmm29         # dmin * x.d
    vfnmadd231ps xmm0, xmm6, xmm4
    vmulps     xmm5, xmm5, xmm29         # d * x.d
    vfmadd231ps xmm0, xmm10, xmm5

    add        rdi, 144
    add        rbx, 144
    add        r12, 144
    add        r13, 144
    add        rsi, 320
    dec        rdx
    jmp        .Lq4k_512_4blk
.Lq4k_512_4store:
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lq4k_512_4row

.Lq4k_512_1check:
    test       rcx, rcx
    jz         .Lq4k_512_done
.Lq4k_512_row:
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq4k_512_blk:
    test       rdx, rdx
    jz         .Lq4k_512_store
    vmovdqu32  zmm24, [rsi + 32]
    vmovdqu32  zmm25, [rsi + 96]
    vmovdqu32  zmm26, [rsi + 160]
    vmovdqu32  zmm27, [rsi + 224]
    vmovdqu    ymm3, [rsi + 288]
    vphaddw    ymm3, ymm3, ymm3
    vextracti128 xmm4, ymm3, 1
    vpunpcklqdq xmm3, xmm3, xmm4
    vmovdqa32  xmm28, xmm3

    q4k_512_row rdi, zmm10, xmm6

    vpshufd    xmm3, xmm6, 0x4E
    vpaddd     xmm6, xmm6, xmm3
    vpshufd    xmm3, xmm6, 0xB1
    vpaddd     xmm6, xmm6, xmm3
    vcvtdq2ps  xmm6, xmm6
    movzx      eax, word ptr [rdi + 2]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vfnmadd231ss xmm0, xmm6, xmm3

    vextracti64x4 ymm4, zmm10, 1
    vpaddd     ymm10, ymm10, ymm4
    vextracti128 xmm4, ymm10, 1
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0x4E
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0xB1
    vpaddd     xmm10, xmm10, xmm4
    vcvtdq2ps  xmm10, xmm10
    movzx      eax, word ptr [rdi]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vfmadd231ss xmm0, xmm10, xmm3

    add        rdi, 144
    add        rsi, 320
    dec        rdx
    jmp        .Lq4k_512_blk
.Lq4k_512_store:
    vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        .Lq4k_512_row

.Lq4k_512_done:
    vzeroupper
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# block_q6_K layout (210 bytes, 256 elements):
#   +0:   u8  ql[128]
#   +128: u8  qh[64]
#   +192: i8  scales[16]
#   +208: f16 d

# Helper macro for AVX2 Q6_K row: computes 8 x i32 partial sums (including -32*sc*bsums) into \acc_ymm.
# Clobbers eax, ymm1..ymm7. Preserves xmm0, ymm11..ymm15, \acc_ymm.
.macro q6k_avx2_row ptr, acc_ymm
    prefetcht0 [\ptr + 420]
    vpmovsxbw  ymm1, xmmword ptr [\ptr + 192]
    vpmaddwd   ymm1, ymm1, ymmword ptr [rsi + 288]
    vpslld     ymm1, ymm1, 5
    vpxor      \acc_ymm, \acc_ymm, \acc_ymm
    vpsubd     \acc_ymm, \acc_ymm, ymm1

    .irp half, 0, 1
        vmovdqu    ymm1, [\ptr + \half * 64]
        vmovdqu    ymm2, [\ptr + \half * 64 + 32]
        vmovdqu    ymm3, [\ptr + 128 + \half * 32]

        # u1 (elems 0..31, scales [0,1])
        vpand      ymm4, ymm1, ymm15
        vpand      ymm5, ymm3, ymm14
        vpsllw     ymm5, ymm5, 4
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 0]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 0]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 1]
        vmovd      xmm4, eax
        vpbroadcastd xmm4, xmm4
        vinserti128 ymm7, ymm7, xmm4, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     \acc_ymm, \acc_ymm, ymm6

        # u2 (elems 32..63, scales [2,3])
        vpand      ymm4, ymm2, ymm15
        vpand      ymm5, ymm3, ymm13
        vpsllw     ymm5, ymm5, 2
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 32]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 2]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 3]
        vmovd      xmm4, eax
        vpbroadcastd xmm4, xmm4
        vinserti128 ymm7, ymm7, xmm4, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     \acc_ymm, \acc_ymm, ymm6

        # u3 (elems 64..95, scales [4,5])
        vpsrlw     ymm4, ymm1, 4
        vpand      ymm4, ymm4, ymm15
        vpand      ymm5, ymm3, ymm12
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 64]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 4]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 5]
        vmovd      xmm4, eax
        vpbroadcastd xmm4, xmm4
        vinserti128 ymm7, ymm7, xmm4, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     \acc_ymm, \acc_ymm, ymm6

        # u4 (elems 96..127, scales [6,7])
        vpsrlw     ymm4, ymm2, 4
        vpand      ymm4, ymm4, ymm15
        vpsrlw     ymm5, ymm3, 2
        vpand      ymm5, ymm5, ymm12
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 96]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 6]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [\ptr + 192 + \half * 8 + 7]
        vmovd      xmm4, eax
        vpbroadcastd xmm4, xmm4
        vinserti128 ymm7, ymm7, xmm4, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     \acc_ymm, \acc_ymm, ymm6
    .endr
.endm

# void q6k_matvec_rows_avx2(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 4-row AVX2 Q6_K matvec (0-ULP bit-identical to scalar reference).
.global q6k_matvec_rows_avx2
q6k_matvec_rows_avx2:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    sub        rsp, 32                   # spill ymm8..ymm9 slot for 4-row reduce (only need 1 temp)
    mov        eax, 0x0F0F0F0F
    vmovd      xmm15, eax
    vpbroadcastd ymm15, xmm15            # 0x0F
    mov        eax, 0x03030303
    vmovd      xmm14, eax
    vpbroadcastd ymm14, xmm14            # 0x03
    mov        eax, 0x0C0C0C0C
    vmovd      xmm13, eax
    vpbroadcastd ymm13, xmm13            # 0x0C
    mov        eax, 0x30303030
    vmovd      xmm12, eax
    vpbroadcastd ymm12, xmm12            # 0x30
    vpcmpeqw   ymm11, ymm11, ymm11
    vpsrlw     ymm11, ymm11, 15          # 16 x i16 ones
    mov        r10, rsi
    mov        r11, rdx
    imul       r9, r11, 210

    cmp        rcx, 4
    jb         .Lq6k_avx2_1check
.Lq6k_avx2_4row:
    lea        rbx, [rdi + r9]
    lea        r12, [rbx + r9]
    lea        r13, [r12 + r9]
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq6k_avx2_4blk:
    test       rdx, rdx
    jz         .Lq6k_avx2_4store

    q6k_avx2_row rdi, ymm8
    q6k_avx2_row rbx, ymm9
    vphaddd    ymm8, ymm8, ymm9
    vmovdqu    [rsp], ymm8               # save paired [r0, r1]
    q6k_avx2_row r12, ymm9
    q6k_avx2_row r13, ymm10
    vphaddd    ymm9, ymm9, ymm10
    vmovdqu    ymm8, [rsp]
    vphaddd    ymm8, ymm8, ymm9
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9
    vcvtdq2ps  xmm8, xmm8

    movzx      eax, word ptr [rdi + 208]
    vmovd      xmm1, eax
    vpinsrw    xmm1, xmm1, word ptr [rbx + 208], 1
    vpinsrw    xmm1, xmm1, word ptr [r12 + 208], 2
    vpinsrw    xmm1, xmm1, word ptr [r13 + 208], 3
    vcvtph2ps  xmm1, xmm1
    vbroadcastss xmm2, dword ptr [rsi]
    vmulps     xmm1, xmm1, xmm2
    vfmadd231ps xmm0, xmm8, xmm1

    add        rdi, 210
    add        rbx, 210
    add        r12, 210
    add        r13, 210
    add        rsi, 320
    dec        rdx
    jmp        .Lq6k_avx2_4blk
.Lq6k_avx2_4store:
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lq6k_avx2_4row

.Lq6k_avx2_1check:
    test       rcx, rcx
    jz         .Lq6k_avx2_done
.Lq6k_avx2_row:
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq6k_avx2_blk:
    test       rdx, rdx
    jz         .Lq6k_avx2_store
    q6k_avx2_row rdi, ymm10
    vextracti128 xmm4, ymm10, 1
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0x4E
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0xB1
    vpaddd     xmm10, xmm10, xmm4
    vcvtdq2ps  xmm10, xmm10
    movzx      eax, word ptr [rdi + 208]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vfmadd231ss xmm0, xmm10, xmm3

    add        rdi, 210
    add        rsi, 320
    dec        rdx
    jmp        .Lq6k_avx2_blk
.Lq6k_avx2_store:
    vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        .Lq6k_avx2_row

.Lq6k_avx2_done:
    vzeroupper
    add        rsp, 32
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# Helper macro for 4-row AVX-512 VNNI Q6_K (zero stack spills, preloaded x in zmm24..zmm27,
# bsums in ymm28, scale permute in zmm20, bit masks in ymm12..ymm15).
# Outputs folded 8 x i32 (with -32*sc*bsums subtracted) into \acc_ymm (ymm8..ymm11).
.macro q6k_512_row ptr, acc_ymm
    prefetcht0 [\ptr + 840]

    # Half 0, elems 0..63 (u1 | u2)
    vmovdqu      ymm1, [\ptr + 0]
    vmovdqu      ymm2, [\ptr + 32]
    vmovdqu      ymm3, [\ptr + 128]
    vpand        ymm4, ymm1, ymm15
    vpand        ymm5, ymm3, ymm14
    vpsllw       ymm5, ymm5, 4
    vpor         ymm4, ymm4, ymm5
    vpand        ymm6, ymm2, ymm15
    vpand        ymm7, ymm3, ymm13
    vpsllw       ymm7, ymm7, 2
    vpor         ymm6, ymm6, ymm7
    vinserti64x4 zmm4, zmm4, ymm6, 1
    vpxord       zmm6, zmm6, zmm6
    vpdpbusd     zmm6, zmm4, zmm24
    vpmovsxbd    xmm7, dword ptr [\ptr + 192]
    vpermd       zmm7, zmm20, zmm7
    vpmulld      zmm21, zmm6, zmm7

    # Half 0, elems 64..127 (u3 | u4)
    vpsrlw       ymm4, ymm1, 4
    vpand        ymm4, ymm4, ymm15
    vpand        ymm5, ymm3, ymm12
    vpor         ymm4, ymm4, ymm5
    vpsrlw       ymm6, ymm2, 4
    vpand        ymm6, ymm6, ymm15
    vpsrlw       ymm7, ymm3, 2
    vpand        ymm7, ymm7, ymm12
    vpor         ymm6, ymm6, ymm7
    vinserti64x4 zmm4, zmm4, ymm6, 1
    vpxord       zmm6, zmm6, zmm6
    vpdpbusd     zmm6, zmm4, zmm25
    vpmovsxbd    xmm7, dword ptr [\ptr + 196]
    vpermd       zmm7, zmm20, zmm7
    vpmulld      zmm6, zmm6, zmm7
    vpaddd       zmm21, zmm21, zmm6

    # Half 1, elems 128..191 (u1 | u2)
    vmovdqu      ymm1, [\ptr + 64]
    vmovdqu      ymm2, [\ptr + 96]
    vmovdqu      ymm3, [\ptr + 160]
    vpand        ymm4, ymm1, ymm15
    vpand        ymm5, ymm3, ymm14
    vpsllw       ymm5, ymm5, 4
    vpor         ymm4, ymm4, ymm5
    vpand        ymm6, ymm2, ymm15
    vpand        ymm7, ymm3, ymm13
    vpsllw       ymm7, ymm7, 2
    vpor         ymm6, ymm6, ymm7
    vinserti64x4 zmm4, zmm4, ymm6, 1
    vpxord       zmm6, zmm6, zmm6
    vpdpbusd     zmm6, zmm4, zmm26
    vpmovsxbd    xmm7, dword ptr [\ptr + 200]
    vpermd       zmm7, zmm20, zmm7
    vpmulld      zmm6, zmm6, zmm7
    vpaddd       zmm21, zmm21, zmm6

    # Half 1, elems 192..255 (u3 | u4)
    vpsrlw       ymm4, ymm1, 4
    vpand        ymm4, ymm4, ymm15
    vpand        ymm5, ymm3, ymm12
    vpor         ymm4, ymm4, ymm5
    vpsrlw       ymm6, ymm2, 4
    vpand        ymm6, ymm6, ymm15
    vpsrlw       ymm7, ymm3, 2
    vpand        ymm7, ymm7, ymm12
    vpor         ymm6, ymm6, ymm7
    vinserti64x4 zmm4, zmm4, ymm6, 1
    vpxord       zmm6, zmm6, zmm6
    vpdpbusd     zmm6, zmm4, zmm27
    vpmovsxbd    xmm7, dword ptr [\ptr + 204]
    vpermd       zmm7, zmm20, zmm7
    vpmulld      zmm6, zmm6, zmm7
    vpaddd       zmm21, zmm21, zmm6

    # Fold zmm21 -> \acc_ymm and subtract 32 * sc * bsums
    vextracti64x4 ymm1, zmm21, 1
    vpaddd       \acc_ymm, ymm21, ymm1
    vpmovsxbw    ymm2, xmmword ptr [\ptr + 192]
    vpmaddwd     ymm2, ymm2, ymm28
    vpslld       ymm2, ymm2, 5
    vpsubd       \acc_ymm, \acc_ymm, ymm2
.endm

# void q6k_matvec_rows_avx512vnni(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 4-row register-blocked 512-bit AVX-512 VNNI Q6_K matvec (zero stack spills, 4x activation reuse,
# 4-lane batch vcvtph2ps, 0-ULP scalar parity).
.global q6k_matvec_rows_avx512vnni
q6k_matvec_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    mov        eax, 0x0F0F0F0F
    vpbroadcastd ymm15, eax
    mov        eax, 0x03030303
    vpbroadcastd ymm14, eax
    mov        eax, 0x0C0C0C0C
    vpbroadcastd ymm13, eax
    mov        eax, 0x30303030
    vpbroadcastd ymm12, eax
    vmovdqu32  zmm20, [rip + .Lq6_sc_perm]
    mov        r10, rsi
    mov        r11, rdx
    imul       r9, r11, 210

    cmp        rcx, 4
    jb         .Lq6k_512_1check
.Lq6k_512_4row:
    lea        rbx, [rdi + r9]
    lea        r12, [rbx + r9]
    lea        r13, [r12 + r9]
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq6k_512_4blk:
    test       rdx, rdx
    jz         .Lq6k_512_4store

    # Preload full 256-byte activation block + bsums + d ONCE across all 4 rows
    vmovdqu32  zmm24, [rsi + 32]
    vmovdqu32  zmm25, [rsi + 96]
    vmovdqu32  zmm26, [rsi + 160]
    vmovdqu32  zmm27, [rsi + 224]
    vmovdqu16  ymm28, [rsi + 288]
    vbroadcastss xmm29, dword ptr [rsi]

    q6k_512_row rdi, ymm8
    q6k_512_row rbx, ymm9
    q6k_512_row r12, ymm10
    q6k_512_row r13, ymm11

    vphaddd    ymm8, ymm8, ymm9
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm8, ymm8, ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9
    vcvtdq2ps  xmm8, xmm8

    movzx      eax, word ptr [rdi + 208]
    vmovd      xmm1, eax
    vpinsrw    xmm1, xmm1, word ptr [rbx + 208], 1
    vpinsrw    xmm1, xmm1, word ptr [r12 + 208], 2
    vpinsrw    xmm1, xmm1, word ptr [r13 + 208], 3
    vcvtph2ps  xmm1, xmm1
    vmulps     xmm1, xmm1, xmm29
    vfmadd231ps xmm0, xmm8, xmm1

    add        rdi, 210
    add        rbx, 210
    add        r12, 210
    add        r13, 210
    add        rsi, 320
    dec        rdx
    jmp        .Lq6k_512_4blk
.Lq6k_512_4store:
    vmovups    [r8], xmm0
    add        r8, 16
    mov        rdi, r13
    sub        rcx, 4
    cmp        rcx, 4
    jae        .Lq6k_512_4row

.Lq6k_512_1check:
    test       rcx, rcx
    jz         .Lq6k_512_done
.Lq6k_512_row:
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq6k_512_blk:
    test       rdx, rdx
    jz         .Lq6k_512_store
    vmovdqu32  zmm24, [rsi + 32]
    vmovdqu32  zmm25, [rsi + 96]
    vmovdqu32  zmm26, [rsi + 160]
    vmovdqu32  zmm27, [rsi + 224]
    vmovdqu16  ymm28, [rsi + 288]

    q6k_512_row rdi, ymm8

    vextracti128 xmm4, ymm8, 1
    vpaddd     xmm8, xmm8, xmm4
    vpshufd    xmm4, xmm8, 0x4E
    vpaddd     xmm8, xmm8, xmm4
    vpshufd    xmm4, xmm8, 0xB1
    vpaddd     xmm8, xmm8, xmm4
    vcvtdq2ps  xmm8, xmm8
    movzx      eax, word ptr [rdi + 208]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vfmadd231ss xmm0, xmm8, xmm3

    add        rdi, 210
    add        rsi, 320
    dec        rdx
    jmp        .Lq6k_512_blk
.Lq6k_512_store:
    vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        .Lq6k_512_row

.Lq6k_512_done:
    vzeroupper
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# ==============================================================================
# v1.1 Batched Prefill GEMM Kernels (4-row / 8-token register-blocked)
# ==============================================================================
# Common SysV C ABI signature:
#   void *_gemm_rows_*(
#       const u8 *w,          /* rdi */
#       const Act* x,         /* rsi */
#       usize nb,             /* rdx */
#       usize rows,           /* rcx */
#       usize batch,          /* r8  */
#       f32 *y,               /* r9  */
#       usize y_stride_bytes, /* [rsp+8]  on entry -> [rsp+112] after 5 pushes + sub rsp, 64 */
#       usize x_stride_bytes  /* [rsp+16] on entry -> [rsp+120] after 5 pushes + sub rsp, 64 */
#   );

.macro q8g_avx2_tok acc_xmm
    vmovdqu    ymm12, [r15 + 8]
    vpsignb    ymm13, ymm4, ymm4
    vpsignb    ymm8, ymm12, ymm4
    vpmaddubsw ymm8, ymm13, ymm8
    vpmaddwd   ymm8, ymm8, ymm15

    vpsignb    ymm13, ymm5, ymm5
    vpsignb    ymm9, ymm12, ymm5
    vpmaddubsw ymm9, ymm13, ymm9
    vpmaddwd   ymm9, ymm9, ymm15

    vpsignb    ymm13, ymm6, ymm6
    vpsignb    ymm10, ymm12, ymm6
    vpmaddubsw ymm10, ymm13, ymm10
    vpmaddwd   ymm10, ymm10, ymm15

    vpsignb    ymm13, ymm7, ymm7
    vpsignb    ymm11, ymm12, ymm7
    vpmaddubsw ymm11, ymm13, ymm11
    vpmaddwd   ymm11, ymm11, ymm15

    vphaddd    ymm8, ymm8, ymm9
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm8, ymm8, ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9
    vcvtdq2ps  xmm8, xmm8
    vbroadcastss xmm9, dword ptr [r15]
    vmulps     xmm9, xmm9, xmm14
    vmulps     xmm8, xmm8, xmm9
    vaddps     \acc_xmm, \acc_xmm, xmm8
    add        r15, r14
.endm

# 4-row x 4-token AVX2 Q8_0 GEMM (zero stack spills in inner loop, 0-ULP bit-identical to q8_matvec_rows_avx2).
.global q8_gemm_rows_avx2
q8_gemm_rows_avx2:
    test       rcx, rcx
    jz         9f
    test       r8, r8
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    sub        rsp, 64
    mov        [rsp + 0], rsi            # x_base
    mov        [rsp + 8], r9             # y_base
    mov        [rsp + 16], rdx           # nb
    mov        [rsp + 24], r8            # batch
    imul       rax, rdx, 34
    mov        [rsp + 32], rax           # row_bytes
    mov        [rsp + 40], rcx           # rows_left
    mov        [rsp + 48], rdi           # w_cur

    cmp        qword ptr [rsp + 40], 4
    jb         .Lq8g_avx2_rowtail

.Lq8g_avx2_4row:
    vpcmpeqw   ymm15, ymm15, ymm15
    vpsrlw     ymm15, ymm15, 15          # 16 x i16 ones
    mov        rax, [rsp + 24]
    mov        [rsp + 56], rax           # t_left = batch
    mov        r10, [rsp + 0]            # x_tile_base
    mov        r11, [rsp + 8]            # y_tile_base

.Lq8g_avx2_t4:
    cmp        qword ptr [rsp + 56], 4
    jb         .Lq8g_avx2_t1
    mov        rdi, [rsp + 48]
    mov        rax, [rsp + 32]
    lea        rbx, [rdi + rax]
    lea        r12, [rbx + rax]
    lea        r13, [r12 + rax]
    vxorps     xmm0, xmm0, xmm0
    vxorps     xmm1, xmm1, xmm1
    vxorps     xmm2, xmm2, xmm2
    vxorps     xmm3, xmm3, xmm3
    mov        rsi, r10
    mov        rdx, [rsp + 16]
    mov        r14, [rsp + 120]          # x_stride_bytes
.Lq8g_avx2_blk:
    test       rdx, rdx
    jz         .Lq8g_avx2_t4store
    prefetcht0 [rdi + 136]
    prefetcht0 [rbx + 136]
    prefetcht0 [r12 + 136]
    prefetcht0 [r13 + 136]
    vmovdqu    ymm4, [rdi + 2]
    vmovdqu    ymm5, [rbx + 2]
    vmovdqu    ymm6, [r12 + 2]
    vmovdqu    ymm7, [r13 + 2]
    movzx      eax, word ptr [rdi]
    vmovd      xmm14, eax
    vpinsrw    xmm14, xmm14, word ptr [rbx], 1
    vpinsrw    xmm14, xmm14, word ptr [r12], 2
    vpinsrw    xmm14, xmm14, word ptr [r13], 3
    vcvtph2ps  xmm14, xmm14

    mov        r15, rsi
    q8g_avx2_tok xmm0
    q8g_avx2_tok xmm1
    q8g_avx2_tok xmm2
    q8g_avx2_tok xmm3

    add        rdi, 34
    add        rbx, 34
    add        r12, 34
    add        r13, 34
    add        rsi, 40
    dec        rdx
    jmp        .Lq8g_avx2_blk

.Lq8g_avx2_t4store:
    mov        r14, [rsp + 112]          # y_stride_bytes
    mov        r15, r11
    vmovups    [r15], xmm0
    add        r15, r14
    vmovups    [r15], xmm1
    add        r15, r14
    vmovups    [r15], xmm2
    add        r15, r14
    vmovups    [r15], xmm3
    mov        rax, [rsp + 120]
    shl        rax, 2
    add        r10, rax
    shl        r14, 2
    add        r11, r14
    sub        qword ptr [rsp + 56], 4
    jmp        .Lq8g_avx2_t4

.Lq8g_avx2_t1:
    cmp        qword ptr [rsp + 56], 0
    je         .Lq8g_avx2_next4
    # Tail 1..3 tokens on the same 4 L1d-resident rows via q8_matvec_rows_avx2
    mov        r12, r10
    mov        r13, r11
.Lq8g_avx2_t1loop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, 4
    mov        r8, r13
    call       q8_matvec_rows_avx2
    add        r12, [rsp + 120]
    add        r13, [rsp + 112]
    dec        qword ptr [rsp + 56]
    jnz        .Lq8g_avx2_t1loop

.Lq8g_avx2_next4:
    mov        rax, [rsp + 32]
    shl        rax, 2
    add        [rsp + 48], rax           # w_cur += 4 * row_bytes
    add        qword ptr [rsp + 8], 16   # y_base += 4 floats
    sub        qword ptr [rsp + 40], 4
    cmp        qword ptr [rsp + 40], 4
    jae        .Lq8g_avx2_4row

.Lq8g_avx2_rowtail:
    cmp        qword ptr [rsp + 40], 0
    je         .Lq8g_avx2_done
    mov        r12, [rsp + 0]            # x_cur
    mov        r13, [rsp + 8]            # y_cur
    mov        rbx, [rsp + 24]           # t_left = batch
.Lq8g_avx2_rtloop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, [rsp + 40]
    mov        r8, r13
    call       q8_matvec_rows_avx2
    add        r12, [rsp + 120]
    add        r13, [rsp + 112]
    dec        rbx
    jnz        .Lq8g_avx2_rtloop

.Lq8g_avx2_done:
    vzeroupper
    add        rsp, 64
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# Helper macro for 4-row x 8-token AVX-512 VNNI Q8_0 GEMM (2 blocks per iter, 0-ULP block-order).
# Expects unpacked weights in zmm20..zmm23, converted 8 f32 weight scales in ymm24,
# permute indices in zmm31, token ptr in r15, x_stride_bytes in r14.
.macro q8g_512_tok_pair acc_xmm
    vmovdqu32    ymm25, [r15 + 8]
    vinserti64x4 zmm25, zmm25, [r15 + 48], 1
    vmovd        xmm9, dword ptr [r15 + 4]
    vpinsrd      xmm9, xmm9, dword ptr [r15 + 44], 1
    vpbroadcastq ymm26, xmm9
    vmovss       xmm9, dword ptr [r15]
    vinsertps    xmm9, xmm9, dword ptr [r15 + 40], 0x10
    vpbroadcastq ymm27, xmm9

    vpxord       zmm10, zmm10, zmm10
    vpdpbusd     zmm10, zmm20, zmm25
    vpxord       zmm11, zmm11, zmm11
    vpdpbusd     zmm11, zmm21, zmm25
    vpxord       zmm12, zmm12, zmm12
    vpdpbusd     zmm12, zmm22, zmm25
    vpxord       zmm13, zmm13, zmm13
    vpdpbusd     zmm13, zmm23, zmm25

    vshufi32x4   zmm16, zmm10, zmm11, 0x88
    vshufi32x4   zmm17, zmm10, zmm11, 0xDD
    vpaddd       zmm16, zmm16, zmm17
    vshufi32x4   zmm18, zmm12, zmm13, 0x88
    vshufi32x4   zmm19, zmm12, zmm13, 0xDD
    vpaddd       zmm18, zmm18, zmm19

    vpshufd      zmm17, zmm16, 0x4E
    vpaddd       zmm16, zmm16, zmm17
    vpshufd      zmm17, zmm16, 0xB1
    vpaddd       zmm16, zmm16, zmm17
    vpshufd      zmm19, zmm18, 0x4E
    vpaddd       zmm18, zmm18, zmm19
    vpshufd      zmm19, zmm18, 0xB1
    vpaddd       zmm18, zmm18, zmm19

    vpermt2d     zmm16, zmm31, zmm18
    vpsubd       ymm16, ymm16, ymm26
    vcvtdq2ps    ymm16, ymm16
    vmulps       ymm27, ymm24, ymm27
    vmulps       ymm16, ymm16, ymm27
    vextractf32x4 xmm17, ymm16, 1
    vshufps      xmm18, xmm16, xmm17, 0x88
    vshufps      xmm17, xmm16, xmm17, 0xDD
    vaddps       \acc_xmm, \acc_xmm, xmm18
    vaddps       \acc_xmm, \acc_xmm, xmm17
    add          r15, r14
.endm

.macro q8g_512_tok_odd acc_xmm
    vmovdqu32    ymm25, [r15 + 8]
    vpxord       ymm10, ymm10, ymm10
    vpdpbusd     ymm10, ymm20, ymm25
    vpxord       ymm11, ymm11, ymm11
    vpdpbusd     ymm11, ymm21, ymm25
    vpxord       ymm12, ymm12, ymm12
    vpdpbusd     ymm12, ymm22, ymm25
    vpxord       ymm13, ymm13, ymm13
    vpdpbusd     ymm13, ymm23, ymm25

    vphaddd      ymm10, ymm10, ymm11
    vphaddd      ymm12, ymm12, ymm13
    vphaddd      ymm10, ymm10, ymm12
    vextracti128 xmm11, ymm10, 1
    vpaddd       xmm10, xmm10, xmm11
    vpbroadcastd xmm9, dword ptr [r15 + 4]
    vpsubd       xmm10, xmm10, xmm9
    vcvtdq2ps    xmm10, xmm10
    vbroadcastss xmm9, dword ptr [r15]
    vmulps       xmm9, xmm9, xmm24
    vmulps       xmm10, xmm10, xmm9
    vaddps       \acc_xmm, \acc_xmm, xmm10
    add          r15, r14
.endm

# 4-row x 8-token 512-bit AVX-512 VNNI Q8_0 GEMM (unpacks weights & scales ONCE per 8 tokens,
# 0-ULP bit-identical to q8_matvec_rows_avx512vnni).
.global q8_gemm_rows_avx512vnni
q8_gemm_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    test       r8, r8
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    sub        rsp, 64
    mov        [rsp + 0], rsi            # x_base
    mov        [rsp + 8], r9             # y_base
    mov        [rsp + 16], rdx           # nb
    mov        [rsp + 24], r8            # batch
    imul       rax, rdx, 34
    mov        [rsp + 32], rax           # row_bytes
    mov        [rsp + 40], rcx           # rows_left
    mov        [rsp + 48], rdi           # w_cur

    cmp        qword ptr [rsp + 40], 4
    jb         .Lq8g_512_rowtail

.Lq8g_512_4row:
    mov        eax, 0x80808080
    vpbroadcastd zmm30, eax
    vmovdqu32  zmm31, [rip + .Lvnni_perm_idx]
    mov        rax, [rsp + 24]
    mov        [rsp + 56], rax           # t_left = batch
    mov        r10, [rsp + 0]            # x_tile_base
    mov        r11, [rsp + 8]            # y_tile_base

.Lq8g_512_t8:
    cmp        qword ptr [rsp + 56], 8
    jb         .Lq8g_512_t1
    mov        rdi, [rsp + 48]
    mov        rax, [rsp + 32]
    lea        rbx, [rdi + rax]
    lea        r12, [rbx + rax]
    lea        r13, [r12 + rax]
    vxorps     xmm0, xmm0, xmm0
    vxorps     xmm1, xmm1, xmm1
    vxorps     xmm2, xmm2, xmm2
    vxorps     xmm3, xmm3, xmm3
    vxorps     xmm4, xmm4, xmm4
    vxorps     xmm5, xmm5, xmm5
    vxorps     xmm6, xmm6, xmm6
    vxorps     xmm7, xmm7, xmm7
    mov        rsi, r10
    mov        rdx, [rsp + 16]
    mov        r14, [rsp + 120]          # x_stride_bytes

.Lq8g_512_pair:
    cmp        rdx, 2
    jb         .Lq8g_512_odd
    prefetcht0 [rdi + 408]
    prefetcht0 [rbx + 408]
    prefetcht0 [r12 + 408]
    prefetcht0 [r13 + 408]

    # Load & XOR 4 weight rows x 2 blocks ONCE across all 8 tokens
    vmovdqu32    ymm20, [rdi + 2]
    vinserti64x4 zmm20, zmm20, [rdi + 36], 1
    vpxord       zmm20, zmm20, zmm30
    vmovdqu32    ymm21, [rbx + 2]
    vinserti64x4 zmm21, zmm21, [rbx + 36], 1
    vpxord       zmm21, zmm21, zmm30
    vmovdqu32    ymm22, [r12 + 2]
    vinserti64x4 zmm22, zmm22, [r12 + 36], 1
    vpxord       zmm22, zmm22, zmm30
    vmovdqu32    ymm23, [r13 + 2]
    vinserti64x4 zmm23, zmm23, [r13 + 36], 1
    vpxord       zmm23, zmm23, zmm30

    # Batch-convert all 8 f16 weight scales ONCE -> ymm24
    movzx        eax, word ptr [rdi]
    vmovd        xmm9, eax
    vpinsrw      xmm9, xmm9, word ptr [rdi + 34], 1
    vpinsrw      xmm9, xmm9, word ptr [rbx], 2
    vpinsrw      xmm9, xmm9, word ptr [rbx + 34], 3
    vpinsrw      xmm9, xmm9, word ptr [r12], 4
    vpinsrw      xmm9, xmm9, word ptr [r12 + 34], 5
    vpinsrw      xmm9, xmm9, word ptr [r13], 6
    vpinsrw      xmm9, xmm9, word ptr [r13 + 34], 7
    vcvtph2ps    ymm24, xmm9

    mov          r15, rsi
    q8g_512_tok_pair xmm0
    q8g_512_tok_pair xmm1
    q8g_512_tok_pair xmm2
    q8g_512_tok_pair xmm3
    q8g_512_tok_pair xmm4
    q8g_512_tok_pair xmm5
    q8g_512_tok_pair xmm6
    q8g_512_tok_pair xmm7

    add          rdi, 68
    add          rbx, 68
    add          r12, 68
    add          r13, 68
    add          rsi, 80
    sub          rdx, 2
    jmp          .Lq8g_512_pair

.Lq8g_512_odd:
    test         rdx, rdx
    jz           .Lq8g_512_t8store
    vmovdqu32    ymm20, [rdi + 2]
    vpxord       ymm20, ymm20, ymm30
    vmovdqu32    ymm21, [rbx + 2]
    vpxord       ymm21, ymm21, ymm30
    vmovdqu32    ymm22, [r12 + 2]
    vpxord       ymm22, ymm22, ymm30
    vmovdqu32    ymm23, [r13 + 2]
    vpxord       ymm23, ymm23, ymm30
    movzx        eax, word ptr [rdi]
    vmovd        xmm9, eax
    vpinsrw      xmm9, xmm9, word ptr [rbx], 1
    vpinsrw      xmm9, xmm9, word ptr [r12], 2
    vpinsrw      xmm9, xmm9, word ptr [r13], 3
    vcvtph2ps    xmm24, xmm9

    mov          r15, rsi
    q8g_512_tok_odd xmm0
    q8g_512_tok_odd xmm1
    q8g_512_tok_odd xmm2
    q8g_512_tok_odd xmm3
    q8g_512_tok_odd xmm4
    q8g_512_tok_odd xmm5
    q8g_512_tok_odd xmm6
    q8g_512_tok_odd xmm7

.Lq8g_512_t8store:
    mov          r14, [rsp + 112]        # y_stride_bytes
    mov          r15, r11
    vmovups      [r15], xmm0
    add          r15, r14
    vmovups      [r15], xmm1
    add          r15, r14
    vmovups      [r15], xmm2
    add          r15, r14
    vmovups      [r15], xmm3
    add          r15, r14
    vmovups      [r15], xmm4
    add          r15, r14
    vmovups      [r15], xmm5
    add          r15, r14
    vmovups      [r15], xmm6
    add          r15, r14
    vmovups      [r15], xmm7
    mov          rax, [rsp + 120]
    shl          rax, 3
    add          r10, rax
    shl          r14, 3
    add          r11, r14
    sub          qword ptr [rsp + 56], 8
    jmp          .Lq8g_512_t8

.Lq8g_512_t1:
    cmp          qword ptr [rsp + 56], 0
    je           .Lq8g_512_next4
    mov          r12, r10
    mov          r13, r11
.Lq8g_512_t1loop:
    mov          rdi, [rsp + 48]
    mov          rsi, r12
    mov          rdx, [rsp + 16]
    mov          rcx, 4
    mov          r8, r13
    call         q8_matvec_rows_avx512vnni
    add          r12, [rsp + 120]
    add          r13, [rsp + 112]
    dec          qword ptr [rsp + 56]
    jnz          .Lq8g_512_t1loop

.Lq8g_512_next4:
    mov          rax, [rsp + 32]
    shl          rax, 2
    add          [rsp + 48], rax
    add          qword ptr [rsp + 8], 16
    sub          qword ptr [rsp + 40], 4
    cmp          qword ptr [rsp + 40], 4
    jae          .Lq8g_512_4row

.Lq8g_512_rowtail:
    cmp          qword ptr [rsp + 40], 0
    je           .Lq8g_512_done
    mov          r12, [rsp + 0]
    mov          r13, [rsp + 8]
    mov          rbx, [rsp + 24]
.Lq8g_512_rtloop:
    mov          rdi, [rsp + 48]
    mov          rsi, r12
    mov          rdx, [rsp + 16]
    mov          rcx, [rsp + 40]
    mov          r8, r13
    call         q8_matvec_rows_avx512vnni
    add          r12, [rsp + 120]
    add          r13, [rsp + 112]
    dec          rbx
    jnz          .Lq8g_512_rtloop

.Lq8g_512_done:
    vzeroupper
    add          rsp, 64
    pop          r15
    pop          r14
    pop          r13
    pop          r12
    pop          rbx
9:  ret

# ==============================================================================
# v1.2 Multi-Row Register-Blocked Q4_K & Q6_K Batched GEMM Kernels
# ==============================================================================

# Helper: unpack 12-byte Q4_K scales from [\ptr + 4..15] -> \sc_ymm (8 x i32 scales)
# and compute 8-token min-term via ZMM vpmaddwd against precomputed [rsp+64..191] bsums
# and [rsp+192] x_d, subtracting into \acc_ymm ([t0..t7]). Clobbers eax, r14d, r15d, zmm1..zmm5.
.macro q4kg_512_scales_min ptr, sc_ymm, acc_ymm
    mov        eax, dword ptr [\ptr + 4]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    vmovd      xmm2, r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    mov        r15d, dword ptr [\ptr + 12]
    mov        r14d, r15d
    and        r14d, 0x0F0F0F0F
    or         eax, r14d
    vpinsrd    xmm2, xmm2, eax, 1
    vpmovzxbd  \sc_ymm, xmm2

    mov        eax, dword ptr [\ptr + 8]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    vmovd      xmm2, r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    shr        r15d, 4
    and        r15d, 0x0F0F0F0F
    or         eax, r15d
    vpinsrd    xmm2, xmm2, eax, 1
    vpmovzxbw  xmm2, xmm2

    vinserti128  ymm3, ymm2, xmm2, 1
    vinserti64x4 zmm3, zmm3, ymm3, 1
    vpmaddwd   zmm4, zmm3, [rsp + 64]
    vpmaddwd   zmm5, zmm3, [rsp + 128]

    vextracti64x4 ymm1, zmm4, 1
    vphaddd    ymm4, ymm4, ymm1
    vphaddd    ymm4, ymm4, ymm4
    vextracti128 xmm1, ymm4, 1
    vpunpckldq xmm4, xmm4, xmm1

    vextracti64x4 ymm1, zmm5, 1
    vphaddd    ymm5, ymm5, ymm1
    vphaddd    ymm5, ymm5, ymm5
    vextracti128 xmm1, ymm5, 1
    vpunpckldq xmm5, xmm5, xmm1

    vinserti128 ymm4, ymm4, xmm5, 1
    vcvtdq2ps  ymm4, ymm4
    movzx      eax, word ptr [\ptr + 2]
    vmovd      xmm2, eax
    vcvtph2ps  xmm2, xmm2
    vbroadcastss ymm2, xmm2
    vmulps     ymm2, ymm2, [rsp + 192]
    vfnmadd231ps \acc_ymm, ymm4, ymm2
.endm

# Helper: one token inside 2-row x 8-token Q4_K group (loads x[t].qs[grp] ONCE for both rows).
.macro q4kg_512_2x8_tok grp, accA, accB, first
    vmovdqu32  zmm4, [r15 + 32 + \grp * 64]
    vpxord     zmm5, zmm5, zmm5
    vpdpbusd   zmm5, zmm0, zmm4
    .if \first
        vpmulld zmm\accA, zmm5, zmm1
    .else
        vpmulld zmm5, zmm5, zmm1
        vpaddd  zmm\accA, zmm\accA, zmm5
    .endif
    vpxord     zmm5, zmm5, zmm5
    vpdpbusd   zmm5, zmm2, zmm4
    .if \first
        vpmulld zmm\accB, zmm5, zmm3
    .else
        vpmulld zmm5, zmm5, zmm3
        vpaddd  zmm\accB, zmm\accB, zmm5
    .endif
    add        r15, r14
.endm

# Helper: one 64-element group across 2 weight rows (\ptrA, \ptrB) x 8 tokens.
# Expects ymm6 = scA, ymm7 = scB, ymm28 = 0x0F mask, r14 = x_stride_bytes, rsi = x_blk.
.macro q4kg_512_2x8_grp ptrA, ptrB, grp, perm_zmm, first
    vmovdqu32    ymm4, [\ptrA + 16 + \grp * 32]
    vpandd       ymm0, ymm4, ymm28
    vpsrlw       ymm5, ymm4, 4
    vpandd       ymm5, ymm5, ymm28
    vinserti64x4 zmm0, zmm0, ymm5, 1
    vpermd       zmm1, \perm_zmm, zmm6

    vmovdqu32    ymm4, [\ptrB + 16 + \grp * 32]
    vpandd       ymm2, ymm4, ymm28
    vpsrlw       ymm5, ymm4, 4
    vpandd       ymm5, ymm5, ymm28
    vinserti64x4 zmm2, zmm2, ymm5, 1
    vpermd       zmm3, \perm_zmm, zmm7

    mov          r15, rsi
    q4kg_512_2x8_tok \grp, 8,  16, \first
    q4kg_512_2x8_tok \grp, 9,  17, \first
    q4kg_512_2x8_tok \grp, 10, 18, \first
    q4kg_512_2x8_tok \grp, 11, 19, \first
    q4kg_512_2x8_tok \grp, 12, 20, \first
    q4kg_512_2x8_tok \grp, 13, 21, \first
    q4kg_512_2x8_tok \grp, 14, 22, \first
    q4kg_512_2x8_tok \grp, 15, 23, \first
.endm

# Helper: full super-block for 2 rows (\ptrA, \ptrB) x 8 tokens -> accumulates into \accA_ymm, \accB_ymm.
.macro q4kg_512_pair ptrA, ptrB, accA_ymm, accB_ymm
    q4kg_512_scales_min \ptrA, ymm6, \accA_ymm
    q4kg_512_scales_min \ptrB, ymm7, \accB_ymm

    mov        r14, [rsp + 312]          # x_stride_bytes
    q4kg_512_2x8_grp \ptrA, \ptrB, 0, zmm29, 1
    q4kg_512_2x8_grp \ptrA, \ptrB, 1, zmm30, 0
    q4kg_512_2x8_grp \ptrA, \ptrB, 2, zmm31, 0

    # Group 3 uses .Lq4_p3 loaded into zmm1/zmm3 via temporary zmm5 before token loop
    vmovdqu32    ymm4, [\ptrA + 16 + 3 * 32]
    vpandd       ymm0, ymm4, ymm28
    vpsrlw       ymm5, ymm4, 4
    vpandd       ymm5, ymm5, ymm28
    vinserti64x4 zmm0, zmm0, ymm5, 1
    vmovdqu32    zmm5, [rip + .Lq4_p3]
    vpermd       zmm1, zmm5, zmm6

    vmovdqu32    ymm4, [\ptrB + 16 + 3 * 32]
    vpandd       ymm2, ymm4, ymm28
    vpsrlw       ymm3, ymm4, 4
    vpandd       ymm3, ymm3, ymm28
    vinserti64x4 zmm2, zmm2, ymm3, 1
    vpermd       zmm3, zmm5, zmm7

    mov          r15, rsi
    q4kg_512_2x8_tok 3, 8,  16, 0
    q4kg_512_2x8_tok 3, 9,  17, 0
    q4kg_512_2x8_tok 3, 10, 18, 0
    q4kg_512_2x8_tok 3, 11, 19, 0
    q4kg_512_2x8_tok 3, 12, 20, 0
    q4kg_512_2x8_tok 3, 13, 21, 0
    q4kg_512_2x8_tok 3, 14, 22, 0
    q4kg_512_2x8_tok 3, 15, 23, 0

    # Fold row A (zmm8..15) -> ymm8 = [dot_t0..t7]
    vextracti64x4 ymm4, zmm8, 1
    vpaddd     ymm8, ymm8, ymm4
    vextracti64x4 ymm4, zmm9, 1
    vpaddd     ymm9, ymm9, ymm4
    vextracti64x4 ymm4, zmm10, 1
    vpaddd     ymm10, ymm10, ymm4
    vextracti64x4 ymm4, zmm11, 1
    vpaddd     ymm11, ymm11, ymm4
    vphaddd    ymm8, ymm8, ymm9
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm8, ymm8, ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9

    vextracti64x4 ymm4, zmm12, 1
    vpaddd     ymm12, ymm12, ymm4
    vextracti64x4 ymm4, zmm13, 1
    vpaddd     ymm13, ymm13, ymm4
    vextracti64x4 ymm4, zmm14, 1
    vpaddd     ymm14, ymm14, ymm4
    vextracti64x4 ymm4, zmm15, 1
    vpaddd     ymm15, ymm15, ymm4
    vphaddd    ymm12, ymm12, ymm13
    vphaddd    ymm14, ymm14, ymm15
    vphaddd    ymm12, ymm12, ymm14
    vextracti128 xmm13, ymm12, 1
    vpaddd     xmm12, xmm12, xmm13

    vinserti128 ymm8, ymm8, xmm12, 1
    vcvtdq2ps  ymm8, ymm8
    movzx      eax, word ptr [\ptrA]
    vmovd      xmm2, eax
    vcvtph2ps  xmm2, xmm2
    vbroadcastss ymm2, xmm2
    vmulps     ymm2, ymm2, [rsp + 192]
    vfmadd231ps \accA_ymm, ymm8, ymm2

    # Fold row B (zmm16..23 -> ymm0..3 and ymm1..4, all <16 for VEX vphaddd)
    vextracti64x4 ymm4, zmm16, 1
    vpaddd     ymm0, ymm16, ymm4
    vextracti64x4 ymm4, zmm17, 1
    vpaddd     ymm1, ymm17, ymm4
    vextracti64x4 ymm4, zmm18, 1
    vpaddd     ymm2, ymm18, ymm4
    vextracti64x4 ymm4, zmm19, 1
    vpaddd     ymm3, ymm19, ymm4
    vphaddd    ymm0, ymm0, ymm1
    vphaddd    ymm2, ymm2, ymm3
    vphaddd    ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd     xmm0, xmm0, xmm1

    vextracti64x4 ymm5, zmm20, 1
    vpaddd     ymm1, ymm20, ymm5
    vextracti64x4 ymm5, zmm21, 1
    vpaddd     ymm2, ymm21, ymm5
    vextracti64x4 ymm5, zmm22, 1
    vpaddd     ymm3, ymm22, ymm5
    vextracti64x4 ymm5, zmm23, 1
    vpaddd     ymm4, ymm23, ymm5
    vphaddd    ymm1, ymm1, ymm2
    vphaddd    ymm3, ymm3, ymm4
    vphaddd    ymm1, ymm1, ymm3
    vextracti128 xmm2, ymm1, 1
    vpaddd     xmm1, xmm1, xmm2

    vinserti128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps  ymm0, ymm0
    movzx      eax, word ptr [\ptrB]
    vmovd      xmm2, eax
    vcvtph2ps  xmm2, xmm2
    vbroadcastss ymm2, xmm2
    vmulps     ymm2, ymm2, [rsp + 192]
    vfmadd231ps \accB_ymm, ymm0, ymm2
.endm

# 4-row outer / 2-row x 8-token inner AVX-512 VNNI Q4_K GEMM (0-ULP scalar parity).
# Precomputes paired bsums + x.d ONCE across 4 rows, uses ZMM vpmaddwd min-terms,
# shares each 512-bit activation load across 2 rows, transposes 4x8 to 16B stores,
# and calls full 4-row matvec on <8 token tails.
.global q4k_gemm_rows_avx512vnni
q4k_gemm_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    test       r8, r8
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    sub        rsp, 256                  # 5 pushes(40)+ret(8)+256 = 304 (16B aligned); args at +304/+312
    mov        [rsp + 0], rsi            # x_base
    mov        [rsp + 8], r9             # y_base
    mov        [rsp + 16], rdx           # nb
    mov        [rsp + 24], r8            # batch
    imul       rax, rdx, 144
    mov        [rsp + 32], rax           # row_bytes
    mov        [rsp + 40], rcx           # rows_left
    mov        [rsp + 48], rdi           # w_cur

    cmp        rcx, 4
    jb         .Lq4kg_512_rowtail

.Lq4kg_512_4row:
    mov        eax, 0x0F0F0F0F
    vpbroadcastd ymm28, eax
    vmovdqu32  zmm29, [rip + .Lq4_p0]
    vmovdqu32  zmm30, [rip + .Lq4_p1]
    vmovdqu32  zmm31, [rip + .Lq4_p2]
    mov        rax, [rsp + 24]
    mov        [rsp + 56], rax           # t_left = batch
    mov        r10, [rsp + 0]            # x_tile_base
    mov        r11, [rsp + 8]            # y_tile_base

.Lq4kg_512_t8:
    cmp        qword ptr [rsp + 56], 8
    jb         .Lq4kg_512_t1
    mov        rdi, [rsp + 48]
    mov        rax, [rsp + 32]
    lea        rbx, [rdi + rax]
    lea        r12, [rbx + rax]
    lea        r13, [r12 + rax]
    mov        rsi, r10
    mov        rdx, [rsp + 16]
    vxorps     ymm24, ymm24, ymm24
    vxorps     ymm25, ymm25, ymm25
    vxorps     ymm26, ymm26, ymm26
    vxorps     ymm27, ymm27, ymm27

.Lq4kg_512_blk:
    test       rdx, rdx
    jz         .Lq4kg_512_t8store
    prefetcht0 [rdi + 288]
    prefetcht0 [rbx + 288]
    prefetcht0 [r12 + 288]
    prefetcht0 [r13 + 288]

    # Precompute paired bsums[t0..t7] -> [rsp+64..191] and x[t0..t7].d -> [rsp+192..223] ONCE for all 4 rows
    mov        r14, [rsp + 312]
    mov        r15, rsi
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
        mov        eax, dword ptr [r15]
        mov        dword ptr [rsp + 192 + \idx * 4], eax
        vmovdqu    ymm3, [r15 + 288]
        vphaddw    ymm3, ymm3, ymm3
        vextracti128 xmm4, ymm3, 1
        vpunpcklqdq xmm3, xmm3, xmm4
        vmovdqu    [rsp + 64 + \idx * 16], xmm3
        add        r15, r14
    .endr

    q4kg_512_pair rdi, rbx, ymm24, ymm25
    q4kg_512_pair r12, r13, ymm26, ymm27

    add        rdi, 144
    add        rbx, 144
    add        r12, 144
    add        r13, 144
    add        rsi, 320
    dec        rdx
    jmp        .Lq4kg_512_blk

.Lq4kg_512_t8store:
    # Transpose 4 rows x 8 tokens (ymm24..ymm27) -> 8 contiguous 16-byte stores
    vunpcklps  ymm0, ymm24, ymm25
    vunpckhps  ymm1, ymm24, ymm25
    vunpcklps  ymm2, ymm26, ymm27
    vunpckhps  ymm3, ymm26, ymm27
    vshufps    ymm4, ymm0, ymm2, 0x44
    vshufps    ymm5, ymm0, ymm2, 0xEE
    vshufps    ymm6, ymm1, ymm3, 0x44
    vshufps    ymm7, ymm1, ymm3, 0xEE

    mov        r14, [rsp + 304]          # y_stride_bytes
    mov        r15, r11
    vmovups    [r15], xmm4
    add        r15, r14
    vmovups    [r15], xmm5
    add        r15, r14
    vmovups    [r15], xmm6
    add        r15, r14
    vmovups    [r15], xmm7
    add        r15, r14
    vextractf128 [r15], ymm4, 1
    add        r15, r14
    vextractf128 [r15], ymm5, 1
    add        r15, r14
    vextractf128 [r15], ymm6, 1
    add        r15, r14
    vextractf128 [r15], ymm7, 1

    mov        rax, [rsp + 312]
    shl        rax, 3
    add        r10, rax
    shl        r14, 3
    add        r11, r14
    sub        qword ptr [rsp + 56], 8
    jmp        .Lq4kg_512_t8

.Lq4kg_512_t1:
    cmp        qword ptr [rsp + 56], 0
    je         .Lq4kg_512_next4
    mov        r12, r10
    mov        r13, r11
.Lq4kg_512_t1loop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, 4
    mov        r8, r13
    call       q4k_matvec_rows_avx512vnni
    add        r12, [rsp + 312]
    add        r13, [rsp + 304]
    dec        qword ptr [rsp + 56]
    jnz        .Lq4kg_512_t1loop

.Lq4kg_512_next4:
    mov        rax, [rsp + 32]
    shl        rax, 2
    add        [rsp + 48], rax
    add        qword ptr [rsp + 8], 16
    sub        qword ptr [rsp + 40], 4
    cmp        qword ptr [rsp + 40], 4
    jae        .Lq4kg_512_4row

.Lq4kg_512_rowtail:
    cmp        qword ptr [rsp + 40], 0
    je         .Lq4kg_512_done
    mov        r12, [rsp + 0]
    mov        r13, [rsp + 8]
    mov        rbx, [rsp + 24]
.Lq4kg_512_rtloop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, [rsp + 40]
    mov        r8, r13
    call       q4k_matvec_rows_avx512vnni
    add        r12, [rsp + 312]
    add        r13, [rsp + 304]
    dec        rbx
    jnz        .Lq4kg_512_rtloop

.Lq4kg_512_done:
    vzeroupper
    add        rsp, 256
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# ==============================================================================
# 4-row outer / 2-row x 8-token inner AVX-512 VNNI Q6_K GEMM (0-ULP scalar parity)
# ==============================================================================
.macro q6kg_512_2x8_chunk ptrA, ptrB, half, hi, cidx, first
    # Unpack row A -> zmm0 (weights), zmm1 (scales)
    vmovdqu32  ymm4, [\ptrA + \half * 64]
    vmovdqu32  ymm5, [\ptrA + \half * 64 + 32]
    vmovdqu32  ymm6, [\ptrA + 128 + \half * 32]
    .if \hi == 0
        vpandd     ymm0, ymm4, ymm28
        vpandd     ymm4, ymm6, ymm29
        vpsllw     ymm4, ymm4, 4
        vpord      ymm0, ymm0, ymm4
        vpandd     ymm7, ymm5, ymm28
        vpandd     ymm5, ymm6, ymm30
        vpsllw     ymm5, ymm5, 2
        vpord      ymm5, ymm7, ymm5
        vinserti64x4 zmm0, zmm0, ymm5, 1
        vpmovsxbd  xmm4, dword ptr [\ptrA + 192 + \half * 8]
    .else
        vpsrlw     ymm4, ymm4, 4
        vpandd     ymm0, ymm4, ymm28
        vpandd     ymm7, ymm6, ymm31
        vpord      ymm0, ymm0, ymm7
        vpsrlw     ymm5, ymm5, 4
        vpandd     ymm5, ymm5, ymm28
        vpsrlw     ymm6, ymm6, 2
        vpandd     ymm6, ymm6, ymm31
        vpord      ymm5, ymm5, ymm6
        vinserti64x4 zmm0, zmm0, ymm5, 1
        vpmovsxbd  xmm4, dword ptr [\ptrA + 196 + \half * 8]
    .endif
    vmovdqu32  zmm7, [rip + .Lq6_sc_perm]
    vpermd     zmm1, zmm7, zmm4

    # Unpack row B -> zmm2 (weights), zmm3 (scales)
    vmovdqu32  ymm4, [\ptrB + \half * 64]
    vmovdqu32  ymm5, [\ptrB + \half * 64 + 32]
    vmovdqu32  ymm6, [\ptrB + 128 + \half * 32]
    .if \hi == 0
        vpandd     ymm2, ymm4, ymm28
        vpandd     ymm4, ymm6, ymm29
        vpsllw     ymm4, ymm4, 4
        vpord      ymm2, ymm2, ymm4
        vpandd     ymm4, ymm5, ymm28
        vpandd     ymm5, ymm6, ymm30
        vpsllw     ymm5, ymm5, 2
        vpord      ymm5, ymm4, ymm5
        vinserti64x4 zmm2, zmm2, ymm5, 1
        vpmovsxbd  xmm4, dword ptr [\ptrB + 192 + \half * 8]
    .else
        vpsrlw     ymm4, ymm4, 4
        vpandd     ymm2, ymm4, ymm28
        vpandd     ymm4, ymm6, ymm31
        vpord      ymm2, ymm2, ymm4
        vpsrlw     ymm5, ymm5, 4
        vpandd     ymm5, ymm5, ymm28
        vpsrlw     ymm6, ymm6, 2
        vpandd     ymm6, ymm6, ymm31
        vpord      ymm5, ymm5, ymm6
        vinserti64x4 zmm2, zmm2, ymm5, 1
        vpmovsxbd  xmm4, dword ptr [\ptrB + 196 + \half * 8]
    .endif
    vpermd     zmm3, zmm7, zmm4

    mov        r15, rsi
    q4kg_512_2x8_tok \cidx, 8,  16, \first
    q4kg_512_2x8_tok \cidx, 9,  17, \first
    q4kg_512_2x8_tok \cidx, 10, 18, \first
    q4kg_512_2x8_tok \cidx, 11, 19, \first
    q4kg_512_2x8_tok \cidx, 12, 20, \first
    q4kg_512_2x8_tok \cidx, 13, 21, \first
    q4kg_512_2x8_tok \cidx, 14, 22, \first
    q4kg_512_2x8_tok \cidx, 15, 23, \first
.endm

# Fold zmm\src -> ymm\dst and subtract 32 * sc(ymm7) * bsums([rsp + 96 + tk*32]). Clobbers ymm5, ymm6.
.macro q6kg_512_fold_one dst_num, src_num, tk
    vextracti64x4 ymm5, zmm\src_num, 1
    vpaddd     ymm\dst_num, ymm\src_num, ymm5
    vpmaddwd   ymm6, ymm7, [rsp + 96 + \tk * 32]
    vpslld     ymm6, ymm6, 5
    vpsubd     ymm\dst_num, ymm\dst_num, ymm6
.endm

.macro q6kg_512_pair ptrA, ptrB, accA_ymm, accB_ymm
    mov        r14, [rsp + 440]          # x_stride_bytes
    q6kg_512_2x8_chunk \ptrA, \ptrB, 0, 0, 0, 1
    q6kg_512_2x8_chunk \ptrA, \ptrB, 0, 1, 1, 0
    q6kg_512_2x8_chunk \ptrA, \ptrB, 1, 0, 2, 0
    q6kg_512_2x8_chunk \ptrA, \ptrB, 1, 1, 3, 0

    # Row A: fold zmm8..15 -> ymm8..15, subtract 32*sc*bsums, horizontal reduce -> accA_ymm
    vpmovsxbw  ymm7, xmmword ptr [\ptrA + 192]
    q6kg_512_fold_one 8,  8,  0
    q6kg_512_fold_one 9,  9,  1
    q6kg_512_fold_one 10, 10, 2
    q6kg_512_fold_one 11, 11, 3
    q6kg_512_fold_one 12, 12, 4
    q6kg_512_fold_one 13, 13, 5
    q6kg_512_fold_one 14, 14, 6
    q6kg_512_fold_one 15, 15, 7

    vphaddd    ymm8, ymm8, ymm9
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm8, ymm8, ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9

    vphaddd    ymm12, ymm12, ymm13
    vphaddd    ymm14, ymm14, ymm15
    vphaddd    ymm12, ymm12, ymm14
    vextracti128 xmm13, ymm12, 1
    vpaddd     xmm12, xmm12, xmm13

    vinserti128 ymm8, ymm8, xmm12, 1
    vcvtdq2ps  ymm8, ymm8
    movzx      eax, word ptr [\ptrA + 208]
    vmovd      xmm2, eax
    vcvtph2ps  xmm2, xmm2
    vbroadcastss ymm2, xmm2
    vmulps     ymm2, ymm2, [rsp + 64]
    vfmadd231ps \accA_ymm, ymm8, ymm2

    # Row B: fold zmm16..23 -> ymm0..3 and ymm1..4 (all <16 for VEX vphaddd)
    vpmovsxbw  ymm7, xmmword ptr [\ptrB + 192]
    q6kg_512_fold_one 0, 16, 0
    q6kg_512_fold_one 1, 17, 1
    q6kg_512_fold_one 2, 18, 2
    q6kg_512_fold_one 3, 19, 3
    vphaddd    ymm0, ymm0, ymm1
    vphaddd    ymm2, ymm2, ymm3
    vphaddd    ymm0, ymm0, ymm2
    vextracti128 xmm1, ymm0, 1
    vpaddd     xmm0, xmm0, xmm1

    q6kg_512_fold_one 1, 20, 4
    q6kg_512_fold_one 2, 21, 5
    q6kg_512_fold_one 3, 22, 6
    q6kg_512_fold_one 4, 23, 7
    vphaddd    ymm1, ymm1, ymm2
    vphaddd    ymm3, ymm3, ymm4
    vphaddd    ymm1, ymm1, ymm3
    vextracti128 xmm2, ymm1, 1
    vpaddd     xmm1, xmm1, xmm2

    vinserti128 ymm0, ymm0, xmm1, 1
    vcvtdq2ps  ymm0, ymm0
    movzx      eax, word ptr [\ptrB + 208]
    vmovd      xmm2, eax
    vcvtph2ps  xmm2, xmm2
    vbroadcastss ymm2, xmm2
    vmulps     ymm2, ymm2, [rsp + 64]
    vfmadd231ps \accB_ymm, ymm0, ymm2
.endm

.global q6k_gemm_rows_avx512vnni
q6k_gemm_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    test       r8, r8
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    sub        rsp, 384                  # 5 pushes(40)+ret(8)+384 = 432 (16B aligned); args at +432/+440
    mov        [rsp + 0], rsi            # x_base
    mov        [rsp + 8], r9             # y_base
    mov        [rsp + 16], rdx           # nb
    mov        [rsp + 24], r8            # batch
    imul       rax, rdx, 210
    mov        [rsp + 32], rax           # row_bytes
    mov        [rsp + 40], rcx           # rows_left
    mov        [rsp + 48], rdi           # w_cur

    cmp        rcx, 4
    jb         .Lq6kg_512_rowtail

.Lq6kg_512_4row:
    mov        eax, 0x0F0F0F0F
    vpbroadcastd ymm28, eax
    mov        eax, 0x03030303
    vpbroadcastd ymm29, eax
    mov        eax, 0x0C0C0C0C
    vpbroadcastd ymm30, eax
    mov        eax, 0x30303030
    vpbroadcastd ymm31, eax
    mov        rax, [rsp + 24]
    mov        [rsp + 56], rax           # t_left = batch
    mov        r10, [rsp + 0]            # x_tile_base
    mov        r11, [rsp + 8]            # y_tile_base

.Lq6kg_512_t8:
    cmp        qword ptr [rsp + 56], 8
    jb         .Lq6kg_512_t1
    mov        rdi, [rsp + 48]
    mov        rax, [rsp + 32]
    lea        rbx, [rdi + rax]
    lea        r12, [rbx + rax]
    lea        r13, [r12 + rax]
    mov        rsi, r10
    mov        rdx, [rsp + 16]
    vxorps     ymm24, ymm24, ymm24
    vxorps     ymm25, ymm25, ymm25
    vxorps     ymm26, ymm26, ymm26
    vxorps     ymm27, ymm27, ymm27

.Lq6kg_512_blk:
    test       rdx, rdx
    jz         .Lq6kg_512_t8store
    prefetcht0 [rdi + 420]
    prefetcht0 [rbx + 420]
    prefetcht0 [r12 + 420]
    prefetcht0 [r13 + 420]

    # Preload x[t0..t7].d -> [rsp+64..95] and bsums[t0..t7] -> [rsp+96..351] ONCE for all 4 rows
    mov        r14, [rsp + 440]
    mov        r15, rsi
    .irp idx, 0, 1, 2, 3, 4, 5, 6, 7
        mov        eax, dword ptr [r15]
        mov        dword ptr [rsp + 64 + \idx * 4], eax
        vmovdqu    ymm3, [r15 + 288]
        vmovdqu    [rsp + 96 + \idx * 32], ymm3
        add        r15, r14
    .endr

    q6kg_512_pair rdi, rbx, ymm24, ymm25
    q6kg_512_pair r12, r13, ymm26, ymm27

    add        rdi, 210
    add        rbx, 210
    add        r12, 210
    add        r13, 210
    add        rsi, 320
    dec        rdx
    jmp        .Lq6kg_512_blk

.Lq6kg_512_t8store:
    vunpcklps  ymm0, ymm24, ymm25
    vunpckhps  ymm1, ymm24, ymm25
    vunpcklps  ymm2, ymm26, ymm27
    vunpckhps  ymm3, ymm26, ymm27
    vshufps    ymm4, ymm0, ymm2, 0x44
    vshufps    ymm5, ymm0, ymm2, 0xEE
    vshufps    ymm6, ymm1, ymm3, 0x44
    vshufps    ymm7, ymm1, ymm3, 0xEE

    mov        r14, [rsp + 432]          # y_stride_bytes
    mov        r15, r11
    vmovups    [r15], xmm4
    add        r15, r14
    vmovups    [r15], xmm5
    add        r15, r14
    vmovups    [r15], xmm6
    add        r15, r14
    vmovups    [r15], xmm7
    add        r15, r14
    vextractf128 [r15], ymm4, 1
    add        r15, r14
    vextractf128 [r15], ymm5, 1
    add        r15, r14
    vextractf128 [r15], ymm6, 1
    add        r15, r14
    vextractf128 [r15], ymm7, 1

    mov        rax, [rsp + 440]
    shl        rax, 3
    add        r10, rax
    shl        r14, 3
    add        r11, r14
    sub        qword ptr [rsp + 56], 8
    jmp        .Lq6kg_512_t8

.Lq6kg_512_t1:
    cmp        qword ptr [rsp + 56], 0
    je         .Lq6kg_512_next4
    mov        r12, r10
    mov        r13, r11
.Lq6kg_512_t1loop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, 4
    mov        r8, r13
    call       q6k_matvec_rows_avx512vnni
    add        r12, [rsp + 440]
    add        r13, [rsp + 432]
    dec        qword ptr [rsp + 56]
    jnz        .Lq6kg_512_t1loop

.Lq6kg_512_next4:
    mov        rax, [rsp + 32]
    shl        rax, 2
    add        [rsp + 48], rax
    add        qword ptr [rsp + 8], 16
    sub        qword ptr [rsp + 40], 4
    cmp        qword ptr [rsp + 40], 4
    jae        .Lq6kg_512_4row

.Lq6kg_512_rowtail:
    cmp        qword ptr [rsp + 40], 0
    je         .Lq6kg_512_done
    mov        r12, [rsp + 0]
    mov        r13, [rsp + 8]
    mov        rbx, [rsp + 24]
.Lq6kg_512_rtloop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, [rsp + 40]
    mov        r8, r13
    call       q6k_matvec_rows_avx512vnni
    add        r12, [rsp + 440]
    add        r13, [rsp + 432]
    dec        rbx
    jnz        .Lq6kg_512_rtloop

.Lq6kg_512_done:
    vzeroupper
    add        rsp, 384
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# ==============================================================================
# 1-row x 4-token AVX2 Q4_K GEMM (4x weight/scale unpack reuse, 0-ULP parity)
# ==============================================================================
.macro q4kg_avx2_grp grp
    vmovdqu    ymm1, [rdi + 16 + \grp * 32]
    vpand      ymm12, ymm1, ymm15
    vpsrlw     ymm13, ymm1, 4
    vpand      ymm13, ymm13, ymm15
    movzx      eax, byte ptr [rsp + 80 + \grp * 2]
    vmovd      xmm6, eax
    vpbroadcastd ymm6, xmm6
    movzx      eax, byte ptr [rsp + 80 + \grp * 2 + 1]
    vmovd      xmm7, eax
    vpbroadcastd ymm7, xmm7

    mov        r15, rsi
    .irp tk, 8, 9, 10, 11
        vpmaddubsw ymm4, ymm12, [r15 + 32 + \grp * 64]
        vpmaddwd   ymm4, ymm4, ymm14
        vpmulld    ymm4, ymm4, ymm6
        vpaddd     ymm\tk, ymm\tk, ymm4
        vpmaddubsw ymm5, ymm13, [r15 + 64 + \grp * 64]
        vpmaddwd   ymm5, ymm5, ymm14
        vpmulld    ymm5, ymm5, ymm7
        vpaddd     ymm\tk, ymm\tk, ymm5
        add        r15, r14
    .endr
.endm

.global q4k_gemm_rows_avx2
q4k_gemm_rows_avx2:
    test       rcx, rcx
    jz         9f
    test       r8, r8
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    sub        rsp, 128                  # 5 pushes(40)+ret(8)+128 = 176 (16B aligned); args at +176/+184
    mov        [rsp + 0], rsi            # x_base
    mov        [rsp + 8], r9             # y_base
    mov        [rsp + 16], rdx           # nb
    mov        [rsp + 24], r8            # batch
    imul       rax, rdx, 144
    mov        [rsp + 32], rax           # row_bytes
    mov        [rsp + 40], rcx           # rows_left
    mov        [rsp + 48], rdi           # w_cur

.Lq4kg_avx2_row:
    mov        eax, 0x0F0F0F0F
    vmovd      xmm15, eax
    vpbroadcastd ymm15, xmm15
    vpcmpeqw   ymm14, ymm14, ymm14
    vpsrlw     ymm14, ymm14, 15          # 16 x i16 ones
    mov        rax, [rsp + 24]
    mov        [rsp + 56], rax           # t_left = batch
    mov        r10, [rsp + 0]            # x_tile_base
    mov        r11, [rsp + 8]            # y_tile_base

.Lq4kg_avx2_t4:
    cmp        qword ptr [rsp + 56], 4
    jb         .Lq4kg_avx2_t1
    mov        rdi, [rsp + 48]
    mov        rsi, r10
    mov        rdx, [rsp + 16]
    vxorps     xmm0, xmm0, xmm0          # [t0, t1, t2, t3]

.Lq4kg_avx2_blk:
    test       rdx, rdx
    jz         .Lq4kg_avx2_t4store
    prefetcht0 [rdi + 288]

    # Unpack 8 x u8 scales -> [rsp+80..87] and 8 x i16 mins -> xmm3
    mov        eax, dword ptr [rdi + 4]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    mov        dword ptr [rsp + 80], r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    mov        r15d, dword ptr [rdi + 12]
    mov        r14d, r15d
    and        r14d, 0x0F0F0F0F
    or         eax, r14d
    mov        dword ptr [rsp + 84], eax

    mov        eax, dword ptr [rdi + 8]
    mov        r14d, eax
    and        r14d, 0x3F3F3F3F
    vmovd      xmm3, r14d
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    shr        r15d, 4
    and        r15d, 0x0F0F0F0F
    or         eax, r15d
    vpinsrd    xmm3, xmm3, eax, 1
    vpmovzxbw  xmm3, xmm3

    mov        r14, [rsp + 184]          # x_stride_bytes
    mov        r15, rsi
    vmovss     xmm2, dword ptr [r15]
    vmovdqu    ymm4, [r15 + 288]
    vphaddw    ymm4, ymm4, ymm4
    vextracti128 xmm5, ymm4, 1
    vpunpcklqdq xmm4, xmm4, xmm5
    vpmaddwd   xmm8, xmm3, xmm4
    add        r15, r14

    vinsertps  xmm2, xmm2, dword ptr [r15], 0x10
    vmovdqu    ymm4, [r15 + 288]
    vphaddw    ymm4, ymm4, ymm4
    vextracti128 xmm5, ymm4, 1
    vpunpcklqdq xmm4, xmm4, xmm5
    vpmaddwd   xmm9, xmm3, xmm4
    add        r15, r14

    vinsertps  xmm2, xmm2, dword ptr [r15], 0x20
    vmovdqu    ymm4, [r15 + 288]
    vphaddw    ymm4, ymm4, ymm4
    vextracti128 xmm5, ymm4, 1
    vpunpcklqdq xmm4, xmm4, xmm5
    vpmaddwd   xmm10, xmm3, xmm4
    add        r15, r14

    vinsertps  xmm2, xmm2, dword ptr [r15], 0x30
    vmovdqu    ymm4, [r15 + 288]
    vphaddw    ymm4, ymm4, ymm4
    vextracti128 xmm5, ymm4, 1
    vpunpcklqdq xmm4, xmm4, xmm5
    vpmaddwd   xmm11, xmm3, xmm4
    vmovups    [rsp + 64], xmm2          # save x[t0..t3].d

    vphaddd    xmm8, xmm8, xmm9
    vphaddd    xmm10, xmm10, xmm11
    vphaddd    xmm8, xmm8, xmm10
    vcvtdq2ps  xmm8, xmm8
    movzx      eax, word ptr [rdi + 2]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vbroadcastss xmm3, xmm3
    vmulps     xmm3, xmm3, xmm2
    vfnmadd231ps xmm0, xmm8, xmm3

    vpxor      ymm8, ymm8, ymm8
    vpxor      ymm9, ymm9, ymm9
    vpxor      ymm10, ymm10, ymm10
    vpxor      ymm11, ymm11, ymm11
    q4kg_avx2_grp 0
    q4kg_avx2_grp 1
    q4kg_avx2_grp 2
    q4kg_avx2_grp 3

    vphaddd    ymm8, ymm8, ymm9
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm8, ymm8, ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9
    vcvtdq2ps  xmm8, xmm8
    movzx      eax, word ptr [rdi]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vbroadcastss xmm3, xmm3
    vmulps     xmm3, xmm3, [rsp + 64]
    vfmadd231ps xmm0, xmm8, xmm3

    add        rdi, 144
    add        rsi, 320
    dec        rdx
    jmp        .Lq4kg_avx2_blk

.Lq4kg_avx2_t4store:
    mov        r14, [rsp + 176]          # y_stride_bytes
    mov        r15, r11
    vmovss     dword ptr [r15], xmm0
    add        r15, r14
    vextractps dword ptr [r15], xmm0, 1
    add        r15, r14
    vextractps dword ptr [r15], xmm0, 2
    add        r15, r14
    vextractps dword ptr [r15], xmm0, 3

    mov        rax, [rsp + 184]
    shl        rax, 2
    add        r10, rax
    shl        r14, 2
    add        r11, r14
    sub        qword ptr [rsp + 56], 4
    jmp        .Lq4kg_avx2_t4

.Lq4kg_avx2_t1:
    cmp        qword ptr [rsp + 56], 0
    je         .Lq4kg_avx2_nextrow
    mov        r12, r10
    mov        r13, r11
.Lq4kg_avx2_t1loop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, 1
    mov        r8, r13
    call       q4k_matvec_rows_avx2
    add        r12, [rsp + 184]
    add        r13, [rsp + 176]
    dec        qword ptr [rsp + 56]
    jnz        .Lq4kg_avx2_t1loop

.Lq4kg_avx2_nextrow:
    mov        rax, [rsp + 32]
    add        [rsp + 48], rax
    add        qword ptr [rsp + 8], 4
    dec        qword ptr [rsp + 40]
    jnz        .Lq4kg_avx2_row

    vzeroupper
    add        rsp, 128
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# ==============================================================================
# 1-row x 4-token AVX2 Q6_K GEMM (4x weight/scale unpack reuse, 0-ULP parity)
# ==============================================================================
.macro q6kg_avx2_sub x_off, sc0_off, sc1_off
    movsx      eax, byte ptr [rdi + \sc0_off]
    vmovd      xmm7, eax
    vpbroadcastd xmm7, xmm7
    movsx      eax, byte ptr [rdi + \sc1_off]
    vmovd      xmm5, eax
    vpbroadcastd xmm5, xmm5
    vinserti128 ymm7, ymm7, xmm5, 1
    mov        r15, rsi
    .irp tk, 8, 9, 10, 11
        vpmaddubsw ymm6, ymm4, [r15 + \x_off]
        vpmaddwd   ymm6, ymm6, [rsp + 96]
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     ymm\tk, ymm\tk, ymm6
        add        r15, r14
    .endr
.endm

.global q6k_gemm_rows_avx2
q6k_gemm_rows_avx2:
    test       rcx, rcx
    jz         9f
    test       r8, r8
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    push       r15
    sub        rsp, 128                  # 5 pushes(40)+ret(8)+128 = 176 (16B aligned); args at +176/+184
    mov        [rsp + 0], rsi            # x_base
    mov        [rsp + 8], r9             # y_base
    mov        [rsp + 16], rdx           # nb
    mov        [rsp + 24], r8            # batch
    imul       rax, rdx, 210
    mov        [rsp + 32], rax           # row_bytes
    mov        [rsp + 40], rcx           # rows_left
    mov        [rsp + 48], rdi           # w_cur

.Lq6kg_avx2_row:
    mov        eax, 0x0F0F0F0F
    vmovd      xmm15, eax
    vpbroadcastd ymm15, xmm15
    mov        eax, 0x03030303
    vmovd      xmm14, eax
    vpbroadcastd ymm14, xmm14
    mov        eax, 0x0C0C0C0C
    vmovd      xmm13, eax
    vpbroadcastd ymm13, xmm13
    mov        eax, 0x30303030
    vmovd      xmm12, eax
    vpbroadcastd ymm12, xmm12
    vpcmpeqw   ymm6, ymm6, ymm6
    vpsrlw     ymm6, ymm6, 15            # 16 x i16 ones
    vmovdqu    [rsp + 96], ymm6          # stash ones at [rsp+96..127] so ymm8..11 hold all 4 tokens
    mov        rax, [rsp + 24]
    mov        [rsp + 56], rax           # t_left = batch
    mov        r10, [rsp + 0]            # x_tile_base
    mov        r11, [rsp + 8]            # y_tile_base

.Lq6kg_avx2_t4:
    cmp        qword ptr [rsp + 56], 4
    jb         .Lq6kg_avx2_t1
    mov        rdi, [rsp + 48]
    mov        rsi, r10
    mov        rdx, [rsp + 16]
    vxorps     xmm0, xmm0, xmm0          # [t0, t1, t2, t3]

.Lq6kg_avx2_blk:
    test       rdx, rdx
    jz         .Lq6kg_avx2_t4store
    prefetcht0 [rdi + 420]

    # Init ymm8..11 = -32 * sc * bsums[t0..t3] and collect x[t0..t3].d -> [rsp+64]
    mov        r14, [rsp + 184]
    mov        r15, rsi
    vpmovsxbw  ymm1, xmmword ptr [rdi + 192]
    vpxor      ymm7, ymm7, ymm7
    .irp idx, 0, 1, 2, 3
        mov        eax, dword ptr [r15]
        mov        dword ptr [rsp + 64 + \idx * 4], eax
        vpmaddwd   ymm2, ymm1, [r15 + 288]
        vpslld     ymm2, ymm2, 5
        .if \idx == 0
            vpsubd ymm8, ymm7, ymm2
        .elseif \idx == 1
            vpsubd ymm9, ymm7, ymm2
        .elseif \idx == 2
            vpsubd ymm10, ymm7, ymm2
        .else
            vpsubd ymm11, ymm7, ymm2
        .endif
        add        r15, r14
    .endr
    .irp half, 0, 1
        vmovdqu    ymm1, [rdi + \half * 64]
        vmovdqu    ymm2, [rdi + \half * 64 + 32]
        vmovdqu    ymm3, [rdi + 128 + \half * 32]

        # u1
        vpand      ymm4, ymm1, ymm15
        vpand      ymm5, ymm3, ymm14
        vpsllw     ymm5, ymm5, 4
        vpor       ymm4, ymm4, ymm5
        q6kg_avx2_sub 32 + \half * 128 + 0,  192 + \half * 8 + 0, 192 + \half * 8 + 1

        # u2
        vpand      ymm4, ymm2, ymm15
        vpand      ymm5, ymm3, ymm13
        vpsllw     ymm5, ymm5, 2
        vpor       ymm4, ymm4, ymm5
        q6kg_avx2_sub 32 + \half * 128 + 32, 192 + \half * 8 + 2, 192 + \half * 8 + 3

        # u3
        vpsrlw     ymm4, ymm1, 4
        vpand      ymm4, ymm4, ymm15
        vpand      ymm5, ymm3, ymm12
        vpor       ymm4, ymm4, ymm5
        q6kg_avx2_sub 32 + \half * 128 + 64, 192 + \half * 8 + 4, 192 + \half * 8 + 5

        # u4
        vpsrlw     ymm4, ymm2, 4
        vpand      ymm4, ymm4, ymm15
        vpsrlw     ymm5, ymm3, 2
        vpand      ymm5, ymm5, ymm12
        vpor       ymm4, ymm4, ymm5
        q6kg_avx2_sub 32 + \half * 128 + 96, 192 + \half * 8 + 6, 192 + \half * 8 + 7
    .endr

    vphaddd    ymm8, ymm8, ymm9
    vphaddd    ymm10, ymm10, ymm11
    vphaddd    ymm8, ymm8, ymm10
    vextracti128 xmm9, ymm8, 1
    vpaddd     xmm8, xmm8, xmm9
    vcvtdq2ps  xmm8, xmm8
    movzx      eax, word ptr [rdi + 208]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vbroadcastss xmm3, xmm3
    vmulps     xmm3, xmm3, [rsp + 64]
    vfmadd231ps xmm0, xmm8, xmm3

    add        rdi, 210
    add        rsi, 320
    dec        rdx
    jmp        .Lq6kg_avx2_blk

.Lq6kg_avx2_t4store:
    mov        r14, [rsp + 176]          # y_stride_bytes
    mov        r15, r11
    vmovss     dword ptr [r15], xmm0
    add        r15, r14
    vextractps dword ptr [r15], xmm0, 1
    add        r15, r14
    vextractps dword ptr [r15], xmm0, 2
    add        r15, r14
    vextractps dword ptr [r15], xmm0, 3

    mov        rax, [rsp + 184]
    shl        rax, 2
    add        r10, rax
    shl        r14, 2
    add        r11, r14
    sub        qword ptr [rsp + 56], 4
    jmp        .Lq6kg_avx2_t4

.Lq6kg_avx2_t1:
    cmp        qword ptr [rsp + 56], 0
    je         .Lq6kg_avx2_nextrow
    mov        r12, r10
    mov        r13, r11
.Lq6kg_avx2_t1loop:
    mov        rdi, [rsp + 48]
    mov        rsi, r12
    mov        rdx, [rsp + 16]
    mov        rcx, 1
    mov        r8, r13
    call       q6k_matvec_rows_avx2
    add        r12, [rsp + 184]
    add        r13, [rsp + 176]
    dec        qword ptr [rsp + 56]
    jnz        .Lq6kg_avx2_t1loop

.Lq6kg_avx2_nextrow:
    mov        rax, [rsp + 32]
    add        [rsp + 48], rax
    add        qword ptr [rsp + 8], 4
    dec        qword ptr [rsp + 40]
    jnz        .Lq6kg_avx2_row

    vzeroupper
    add        rsp, 128
    pop        r15
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

