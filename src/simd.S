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
# Multi-row AVX2 Q8_0 matvec: hoists constant setup and executes a single vzeroupper.
.global q8_matvec_rows_avx2
q8_matvec_rows_avx2:
    test       rcx, rcx
    jz         9f
    vpcmpeqw   ymm7, ymm7, ymm7
    vpsrlw     ymm7, ymm7, 15
    mov        r10, rsi                  # save x base
    mov        r11, rdx                  # save nb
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
    vzeroupper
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
# Multi-row 4x register-blocked 512-bit AVX-512 VNNI Q8_0 matvec: loads each ActBlock pair
# once and reuses it across 4 weight rows, with exact block-order float accumulation so
# every bit matches q8_matvec_rows_avx2 and the Zig scalar reference.
.global q8_matvec_rows_avx512vnni
q8_matvec_rows_avx512vnni:
    test       rcx, rcx
    jz         9f
    push       rbx
    push       r12
    push       r13
    mov        eax, 0x80808080
    vpbroadcastd zmm7, eax
    mov        r10, rsi                  # x base
    mov        r11, rdx                  # nb
    imul       r9, r11, 34               # row_bytes = nb * 34

    # 4-row register-blocked fast path
    cmp        rcx, 4
    jb         .Lvnni_1check
.Lvnni_4row:
    lea        rbx, [rdi + r9]           # w1
    lea        r12, [rbx + r9]           # w2
    lea        r13, [r12 + r9]           # w3
    vxorps     xmm0, xmm0, xmm0
    vxorps     xmm8, xmm8, xmm8
    vxorps     xmm9, xmm9, xmm9
    vxorps     xmm10, xmm10, xmm10
    mov        rsi, r10
    mov        rdx, r11
.Lvnni_4loop:
    cmp        rdx, 2
    jb         .Lvnni_4tail
    vmovdqu      ymm2, [rsi + 8]
    vinserti64x4 zmm2, zmm2, [rsi + 48], 1
    vmovss       xmm11, dword ptr [rsi]
    vmovss       xmm12, dword ptr [rsi + 40]
    vnni_pair_row rdi, xmm0
    vnni_pair_row rbx, xmm8
    vnni_pair_row r12, xmm9
    vnni_pair_row r13, xmm10
    add        rsi, 80
    sub        rdx, 2
    jmp        .Lvnni_4loop
.Lvnni_4tail:
    test       rdx, rdx
    jz         .Lvnni_4store
    vmovdqu    ymm2, [rsi + 8]
    vmovss     xmm11, dword ptr [rsi]
    vnni_odd_row rdi, xmm0
    vnni_odd_row rbx, xmm8
    vnni_odd_row r12, xmm9
    vnni_odd_row r13, xmm10
.Lvnni_4store:
    vmovss     dword ptr [r8], xmm0
    vmovss     dword ptr [r8 + 4], xmm8
    vmovss     dword ptr [r8 + 8], xmm9
    vmovss     dword ptr [r8 + 12], xmm10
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
