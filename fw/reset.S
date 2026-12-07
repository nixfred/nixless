# Nixless firmware startup (PRD section 4.2 steps 1-4):
#   0xFFFFFFF0 (16-bit real mode) -> GDT -> 32-bit protected mode ->
#   copy 64-bit Zig payload from ROM (0xFFFC0000) to RAM (0x00020000) ->
#   build temporary 4 GiB identity page tables in RAM (0x00010000) ->
#   64-bit long mode -> zero BSS -> call fw_main().
.intel_syntax noprefix

.set FW_ROM_BASE,   0xFFFC0000
.set FW_RAM_BASE,   0x00020000
.set FW_PT_BASE,    0x00010000      # 24 KiB: PML4 (4K) + PDPT (4K) + 4 x PD (16K)
.set FW_STACK_TOP,  0x0007C000      # 16-byte aligned stack in low RAM

# --- Reset vector: physical 0xFFFFFFF0 (CS.base = 0xFFFF0000, IP = 0xFFF0) ---
.section .reset, "ax"
.code16
.global _reset
_reset:
    cli
    cld
    jmp entry16                     # near 16-bit jump within top 64 KiB (0xFFFF0000..0xFFFFFFFF)
    .fill 16 - (. - _reset), 1, 0x90

# --- 16-bit real mode entry at 0xFFFFE000 ---
.section .entry16, "ax"
.code16
entry16:
    # Load GDT from ROM using CS segment (base 0xFFFF0000; offset = addr & 0xFFFF).
    # 0x66 (data32) is REQUIRED in 16-bit mode so LGDT loads all 32 bits of the
    # GDT base (0xFFFFE0xx) instead of masking it to 24 bits (Intel SDM Vol. 2 LGDT).
    .byte 0x66
    cs lgdt [gdt_ptr16 - 0xFFFF0000]
    mov eax, cr0
    and eax, 0x9FFFFFFF             # clear CD (30) and NW (29) so caches are enabled
    or  eax, 1                      # CR0.PE = 1
    mov cr0, eax
    # 32-bit far jump to protected-mode CS 0x08 at physical address entry32.
    .byte 0x66, 0xEA
    .long entry32
    .word 0x08

.align 8
gdt:
    # Accessed bit (bit 40 = 0x01 in access byte) MUST be pre-set because this GDT
    # lives in read-only BIOS ROM (KVM_MEM_READONLY): real x86/SVM/VMX hardware tries
    # to atomically write Accessed=1 on segment load and traps forever on ROM if clear.
    .quad 0x0000000000000000        # 0x00: null
    .quad 0x00CF9B000000FFFF        # 0x08: 32-bit flat code (P|S|E|R|A)
    .quad 0x00CF93000000FFFF        # 0x10: 32-bit flat data (P|S|W|A)
    .quad 0x00AF9B000000FFFF        # 0x18: 64-bit code (P|S|E|R|A|L)
    .quad 0x00CF93000000FFFF        # 0x20: 64-bit data (P|S|W|A)
gdt_end:

gdt_ptr16:
    .word gdt_end - gdt - 1
    .long gdt

# --- 32-bit protected mode ---
.section .entry32, "ax"
.code32
entry32:
    mov ax, 0x10
    mov ds, ax
    mov es, ax
    mov ss, ax
    mov fs, ax
    mov gs, ax
    mov esp, FW_STACK_TOP

    # Copy firmware payload (text + rodata + data) from ROM to low RAM.
    mov esi, FW_ROM_BASE
    mov edi, FW_RAM_BASE
    mov ecx, offset __fw_copy_size
    add ecx, 3
    shr ecx, 2
    rep movsd

    # Zero firmware .bss in RAM.
    mov edi, offset __fw_bss_start
    mov ecx, offset __fw_bss_end
    sub ecx, edi
    add ecx, 3
    shr ecx, 2
    xor eax, eax
    rep stosd

    # Build temporary identity page tables for first 4 GiB (2 MiB pages) at FW_PT_BASE.
    mov edi, FW_PT_BASE
    mov ecx, 6 * 1024               # 24 KiB = 6144 dwords
    xor eax, eax
    rep stosd

    # PML4[0] -> PDPT (FW_PT_BASE + 0x1000)
    mov dword ptr [FW_PT_BASE], (FW_PT_BASE + 0x1000) | 0x03
    # PDPT[0..3] -> PD0..PD3 (FW_PT_BASE + 0x2000 .. +0x5000)
    xor ecx, ecx
1:  mov eax, ecx
    shl eax, 12
    add eax, (FW_PT_BASE + 0x2000) | 0x03
    mov [FW_PT_BASE + 0x1000 + ecx * 8], eax
    inc ecx
    cmp ecx, 4
    jne 1b

    # 2048 x 2 MiB identity pages covering 0..4 GiB (includes ROM at 0xFFFC0000).
    xor ecx, ecx
2:  mov eax, ecx
    shl eax, 21
    or  eax, 0x83                   # P | RW | PS
    mov [FW_PT_BASE + 0x2000 + ecx * 8], eax
    inc ecx
    cmp ecx, 2048
    jne 2b

    # Enable PAE, load CR3, set EFER.LME|NXE, enable paging, far jump to 64-bit code.
    mov eax, cr4
    or  eax, 1 << 5                 # PAE
    mov cr4, eax
    mov eax, FW_PT_BASE
    mov cr3, eax
    mov ecx, 0xC0000080             # IA32_EFER
    rdmsr
    or  eax, (1 << 8) | (1 << 11)   # LME | NXE
    wrmsr
    mov eax, cr0
    or  eax, 1 << 31                # PG
    mov cr0, eax

    .byte 0xEA                      # 32-bit far jump to 64-bit CS 0x18
    .long entry64
    .word 0x18

# --- 64-bit long mode ---
.section .entry64, "ax"
.code64
entry64:
    mov ax, 0x20
    mov ds, ax
    mov es, ax
    mov ss, ax
    xor eax, eax
    mov fs, ax
    mov gs, ax
    mov rsp, FW_STACK_TOP
    xor ebp, ebp
    mov rax, offset fw_main
    call rax
.Lhalt:
    cli
    hlt
    jmp .Lhalt
