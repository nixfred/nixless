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
    prefetcht0 [rdi + 204]
    prefetcht0 [rbx + 204]
    prefetcht0 [r12 + 204]
    prefetcht0 [r13 + 204]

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

# void q4k_matvec_rows_avx2(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
.global q4k_matvec_rows_avx2
q4k_matvec_rows_avx2:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    sub        rsp, 32                   # [rsp+0..31] = 8 x i32 unpacked scales (aligned)
    mov        eax, 0x0F0F0F0F
    vmovd      xmm15, eax
    vpbroadcastd ymm15, xmm15            # 32 x 0x0F nibble mask
    vpcmpeqw   ymm14, ymm14, ymm14
    vpsrlw     ymm14, ymm14, 15          # 16 x i16 ones
    mov        r10, rsi                  # x base
    mov        r11, rdx                  # nb

.Lq4k_avx2_row:
    vxorps     xmm0, xmm0, xmm0          # row accumulator
    mov        rsi, r10
    mov        rdx, r11
.Lq4k_avx2_blk:
    test       rdx, rdx
    jz         .Lq4k_avx2_store
    prefetcht0 [rdi + 288]

    # Unpack 12-byte scales -> sc[0..7] at [rsp+0..31] (i32) and m[0..7] in r12/r13
    mov        eax, dword ptr [rdi + 4]  # u0
    mov        ebx, dword ptr [rdi + 8]  # u1
    mov        r9d, dword ptr [rdi + 12] # u2
    mov        r12d, eax
    and        r12d, 0x3F3F3F3F          # sc_lo (sc[0..3])
    mov        r13d, ebx
    and        r13d, 0x3F3F3F3F          # m_lo  (m[0..3])
    # sc_hi = (u2 & 0x0F0F0F0F) | (((u0 >> 6) & 0x03030303) << 4)
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    mov        r14d, r9d
    and        r14d, 0x0F0F0F0F
    or         eax, r14d                  # sc_hi (sc[4..7])
    # m_hi = ((u2 >> 4) & 0x0F0F0F0F) | (((u1 >> 6) & 0x03030303) << 4)
    shr        ebx, 6
    and        ebx, 0x03030303
    shl        ebx, 4
    shr        r9d, 4
    and        r9d, 0x0F0F0F0F
    or         ebx, r9d                  # m_hi  (m[4..7])

    # Store 8 x i32 scales at [rsp+0..31]
    vmovd      xmm1, r12d
    vpinsrd    xmm1, xmm1, eax, 1
    vpmovzxbd  ymm1, xmm1
    vmovdqu    [rsp], ymm1

    # Min term: -dmin * x.d * sum_{j=0..7}(m[j] * (bsums[2j] + bsums[2j+1]))
    vmovd      xmm2, r13d
    vpinsrd    xmm2, xmm2, ebx, 1
    vpmovzxbw  xmm2, xmm2                # 8 x i16 m[0..7]
    vmovdqu    ymm3, [rsi + 288]         # 16 x i16 bsums
    vphaddw    ymm3, ymm3, ymm3          # [b0+b1..b6+b7, ... | b8+b9..b14+b15, ...]
    vextracti128 xmm4, ymm3, 1
    vpunpcklqdq xmm3, xmm3, xmm4         # 8 x i16 paired bsums
    vpmaddwd   xmm2, xmm2, xmm3          # 4 x i32
    vpshufd    xmm3, xmm2, 0x4E
    vpaddd     xmm2, xmm2, xmm3
    vpshufd    xmm3, xmm2, 0xB1
    vpaddd     xmm2, xmm2, xmm3
    vcvtdq2ps  xmm2, xmm2                # f32(min_sum)
    movzx      eax, word ptr [rdi + 2]   # dmin f16
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vmulss     xmm2, xmm2, xmm3
    vsubss     xmm0, xmm0, xmm2          # acc -= dmin * x.d * min_sum

    # 4 groups of 64 weights (32 bytes packed nibbles each)
    vpxor      ymm10, ymm10, ymm10       # integer super-block sum (8 x i32)
    .irp grp, 0, 1, 2, 3
        vmovdqu    ymm1, [rdi + 16 + \grp * 32]
        vpand      ymm2, ymm1, ymm15     # low nibbles (unsigned 0..15)
        vpsrlw     ymm3, ymm1, 4
        vpand      ymm3, ymm3, ymm15     # high nibbles (unsigned 0..15)

        vpmaddubsw ymm4, ymm2, [rsi + 32 + \grp * 64]
        vpmaddwd   ymm4, ymm4, ymm14
        vpbroadcastd ymm5, dword ptr [rsp + \grp * 8]
        vpmulld    ymm4, ymm4, ymm5
        vpaddd     ymm10, ymm10, ymm4

        vpmaddubsw ymm4, ymm3, [rsi + 32 + \grp * 64 + 32]
        vpmaddwd   ymm4, ymm4, ymm14
        vpbroadcastd ymm5, dword ptr [rsp + \grp * 8 + 4]
        vpmulld    ymm4, ymm4, ymm5
        vpaddd     ymm10, ymm10, ymm4
    .endr

    vextracti128 xmm4, ymm10, 1
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0x4E
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0xB1
    vpaddd     xmm10, xmm10, xmm4
    vcvtdq2ps  xmm10, xmm10
    movzx      eax, word ptr [rdi]       # d f16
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

    vzeroupper
    add        rsp, 32
    pop        r14
    pop        r13
    pop        r12
    pop        rbx
9:  ret

# void q4k_matvec_rows_avx512vnni(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 512-bit AVX-512 VNNI Q4_K matvec: unsigned 4-bit nibbles feed vpdpbusd directly (zero bias flip).
.global q4k_matvec_rows_avx512vnni
q4k_matvec_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    push       r14
    sub        rsp, 32
    mov        eax, 0x0F0F0F0F
    vpbroadcastd ymm15, eax
    mov        r10, rsi
    mov        r11, rdx

.Lq4k_512_row:
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq4k_512_blk:
    test       rdx, rdx
    jz         .Lq4k_512_store
    prefetcht0 [rdi + 288]

    # Unpack 12-byte scales -> sc[0..7] at [rsp+0..31] (i32) and m[0..7]
    mov        eax, dword ptr [rdi + 4]
    mov        ebx, dword ptr [rdi + 8]
    mov        r9d, dword ptr [rdi + 12]
    mov        r12d, eax
    and        r12d, 0x3F3F3F3F
    mov        r13d, ebx
    and        r13d, 0x3F3F3F3F
    shr        eax, 6
    and        eax, 0x03030303
    shl        eax, 4
    mov        r14d, r9d
    and        r14d, 0x0F0F0F0F
    or         eax, r14d
    shr        ebx, 6
    and        ebx, 0x03030303
    shl        ebx, 4
    shr        r9d, 4
    and        r9d, 0x0F0F0F0F
    or         ebx, r9d

    vmovd      xmm1, r12d
    vpinsrd    xmm1, xmm1, eax, 1
    vpmovzxbd  ymm1, xmm1
    vmovdqu    [rsp], ymm1

    # Min term
    vmovd      xmm2, r13d
    vpinsrd    xmm2, xmm2, ebx, 1
    vpmovzxbw  xmm2, xmm2
    vmovdqu    ymm3, [rsi + 288]
    vphaddw    ymm3, ymm3, ymm3
    vextracti128 xmm4, ymm3, 1
    vpunpcklqdq xmm3, xmm3, xmm4
    vpmaddwd   xmm2, xmm2, xmm3
    vpshufd    xmm3, xmm2, 0x4E
    vpaddd     xmm2, xmm2, xmm3
    vpshufd    xmm3, xmm2, 0xB1
    vpaddd     xmm2, xmm2, xmm3
    vcvtdq2ps  xmm2, xmm2
    movzx      eax, word ptr [rdi + 2]
    vmovd      xmm3, eax
    vcvtph2ps  xmm3, xmm3
    vmulss     xmm3, xmm3, dword ptr [rsi]
    vmulss     xmm2, xmm2, xmm3
    vsubss     xmm0, xmm0, xmm2

    # 4 x 512-bit vpdpbusd (64 weights per instruction)
    vpxord     zmm10, zmm10, zmm10
    .irp grp, 0, 1, 2, 3
        vmovdqu      ymm1, [rdi + 16 + \grp * 32]
        vpand        ymm2, ymm1, ymm15
        vpsrlw       ymm3, ymm1, 4
        vpand        ymm3, ymm3, ymm15
        vinserti64x4 zmm2, zmm2, ymm3, 1
        vpxord       zmm4, zmm4, zmm4
        vpdpbusd     zmm4, zmm2, [rsi + 32 + \grp * 64]
        vpbroadcastd ymm5, dword ptr [rsp + \grp * 8]
        vpbroadcastd ymm6, dword ptr [rsp + \grp * 8 + 4]
        vinserti64x4 zmm5, zmm5, ymm6, 1
        vpmulld      zmm4, zmm4, zmm5
        vpaddd       zmm10, zmm10, zmm4
    .endr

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

    vzeroupper
    add        rsp, 32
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

# void q6k_matvec_rows_avx2(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
.global q6k_matvec_rows_avx2
q6k_matvec_rows_avx2:
    test       rcx, rcx
    jz         9f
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

.Lq6k_avx2_row:
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq6k_avx2_blk:
    test       rdx, rdx
    jz         .Lq6k_avx2_store
    prefetcht0 [rdi + 420]

    # Pre-subtract 32 * sum_{k=0..15} sc[k] * bsums[k] into ymm10
    vpmovsxbw  ymm9, xmmword ptr [rdi + 192]
    vpmaddwd   ymm9, ymm9, ymmword ptr [rsi + 288]
    vpslld     ymm9, ymm9, 5
    vpxor      ymm10, ymm10, ymm10
    vpsubd     ymm10, ymm10, ymm9        # ymm10 = -32 * sc * bsums

    # Two 128-element halves (half = 0, 1)
    .irp half, 0, 1
        vmovdqu    ymm1, [rdi + \half * 64]          # ql_lo (32B)
        vmovdqu    ymm2, [rdi + \half * 64 + 32]     # ql_hi (32B)
        vmovdqu    ymm3, [rdi + 128 + \half * 32]    # qh    (32B)

        # u1 = (ql_lo & 0x0F) | ((qh & 0x03) << 4) -> elems 0..31, scales [0,1]
        vpand      ymm4, ymm1, ymm15
        vpand      ymm5, ymm3, ymm14
        vpsllw     ymm5, ymm5, 4
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 0]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 0]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 1]
        vmovd      xmm8, eax
        vpbroadcastd xmm8, xmm8
        vinserti128 ymm7, ymm7, xmm8, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     ymm10, ymm10, ymm6

        # u2 = (ql_hi & 0x0F) | ((qh & 0x0C) << 2) -> elems 32..63, scales [2,3]
        vpand      ymm4, ymm2, ymm15
        vpand      ymm5, ymm3, ymm13
        vpsllw     ymm5, ymm5, 2
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 32]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 2]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 3]
        vmovd      xmm8, eax
        vpbroadcastd xmm8, xmm8
        vinserti128 ymm7, ymm7, xmm8, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     ymm10, ymm10, ymm6

        # u3 = ((ql_lo >> 4) & 0x0F) | (qh & 0x30) -> elems 64..95, scales [4,5]
        vpsrlw     ymm4, ymm1, 4
        vpand      ymm4, ymm4, ymm15
        vpand      ymm5, ymm3, ymm12
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 64]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 4]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 5]
        vmovd      xmm8, eax
        vpbroadcastd xmm8, xmm8
        vinserti128 ymm7, ymm7, xmm8, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     ymm10, ymm10, ymm6

        # u4 = ((ql_hi >> 4) & 0x0F) | ((qh >> 2) & 0x30) -> elems 96..127, scales [6,7]
        vpsrlw     ymm4, ymm2, 4
        vpand      ymm4, ymm4, ymm15
        vpsrlw     ymm5, ymm3, 2
        vpand      ymm5, ymm5, ymm12
        vpor       ymm4, ymm4, ymm5
        vpmaddubsw ymm6, ymm4, [rsi + 32 + \half * 128 + 96]
        vpmaddwd   ymm6, ymm6, ymm11
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 6]
        vmovd      xmm7, eax
        vpbroadcastd xmm7, xmm7
        movsx      eax, byte ptr [rdi + 192 + \half * 8 + 7]
        vmovd      xmm8, eax
        vpbroadcastd xmm8, xmm8
        vinserti128 ymm7, ymm7, xmm8, 1
        vpmulld    ymm6, ymm6, ymm7
        vpaddd     ymm10, ymm10, ymm6
    .endr

    vextracti128 xmm4, ymm10, 1
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0x4E
    vpaddd     xmm10, xmm10, xmm4
    vpshufd    xmm4, xmm10, 0xB1
    vpaddd     xmm10, xmm10, xmm4
    vcvtdq2ps  xmm10, xmm10
    movzx      eax, word ptr [rdi + 208] # d f16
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

    vzeroupper
9:  ret

# void q6k_matvec_rows_avx512vnni(const u8 *w /*rdi*/, const ActBlockK *x /*rsi*/, usize nb /*rdx*/, usize rows /*rcx*/, f32 *y /*r8*/)
# 512-bit AVX-512 VNNI Q6_K matvec: 4 x vpdpbusd per 256-element super-block.
.global q6k_matvec_rows_avx512vnni
q6k_matvec_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    mov        eax, 0x0F0F0F0F
    vpbroadcastd ymm15, eax
    mov        eax, 0x03030303
    vpbroadcastd ymm14, eax
    mov        eax, 0x0C0C0C0C
    vpbroadcastd ymm13, eax
    mov        eax, 0x30303030
    vpbroadcastd ymm12, eax
    vmovdqu32  zmm11, [rip + .Lq6_sc_perm]
    mov        r10, rsi
    mov        r11, rdx

.Lq6k_512_row:
    vxorps     xmm0, xmm0, xmm0
    mov        rsi, r10
    mov        rdx, r11
.Lq6k_512_blk:
    test       rdx, rdx
    jz         .Lq6k_512_store
    prefetcht0 [rdi + 420]

    vpxord     zmm10, zmm10, zmm10
    .irp half, 0, 1
        vmovdqu      ymm1, [rdi + \half * 64]        # ql_lo
        vmovdqu      ymm2, [rdi + \half * 64 + 32]   # ql_hi
        vmovdqu      ymm3, [rdi + 128 + \half * 32]  # qh

        # Pack [u1 | u2] into zmm4 -> vpdpbusd against x[0..63], scales [0..3]
        vpand        ymm4, ymm1, ymm15
        vpand        ymm5, ymm3, ymm14
        vpsllw       ymm5, ymm5, 4
        vpor         ymm4, ymm4, ymm5
        vpand        ymm6, ymm2, ymm15
        vpand        ymm7, ymm3, ymm13
        vpsllw       ymm7, ymm7, 2
        vpor         ymm6, ymm6, ymm7
        vinserti64x4 zmm4, zmm4, ymm6, 1
        vpxord       zmm8, zmm8, zmm8
        vpdpbusd     zmm8, zmm4, [rsi + 32 + \half * 128 + 0]
        vpmovsxbd    xmm9, dword ptr [rdi + 192 + \half * 8 + 0]
        vpermd       zmm9, zmm11, zmm9
        vpmulld      zmm8, zmm8, zmm9
        vpaddd       zmm10, zmm10, zmm8

        # Pack [u3 | u4] into zmm4 -> vpdpbusd against x[64..127], scales [4..7]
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
        vpxord       zmm8, zmm8, zmm8
        vpdpbusd     zmm8, zmm4, [rsi + 32 + \half * 128 + 64]
        vpmovsxbd    xmm9, dword ptr [rdi + 192 + \half * 8 + 4]
        vpermd       zmm9, zmm11, zmm9
        vpmulld      zmm8, zmm8, zmm9
        vpaddd       zmm10, zmm10, zmm8
    .endr

    # Fold zmm10 -> ymm10 and subtract 32 * sum(sc * bsums)
    vextracti64x4 ymm4, zmm10, 1
    vpaddd     ymm10, ymm10, ymm4
    vpmovsxbw  ymm9, xmmword ptr [rdi + 192]
    vpmaddwd   ymm9, ymm9, ymmword ptr [rsi + 288]
    vpslld     ymm9, ymm9, 5
    vpsubd     ymm10, ymm10, ymm9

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
    jmp        .Lq6k_512_blk
.Lq6k_512_store:
    vmovss     dword ptr [r8], xmm0
    add        r8, 4
    dec        rcx
    jnz        .Lq6k_512_row

    vzeroupper
9:  ret
