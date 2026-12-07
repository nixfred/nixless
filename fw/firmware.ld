/* Nixless firmware ROM linker script (PRD section 4, M5).
   Produces a 256 KiB flat ROM image mapped by QEMU at 0xFFFC0000..0xFFFFFFFF.
   - Reset vector sits at 0xFFFFFFF0 (last 16 bytes).
   - 16/32/64-bit startup stub runs directly from ROM at 0xFFFFE000.
   - 64-bit Zig firmware payload is stored in ROM starting at 0xFFFC0000 (LMA)
     and copied to low RAM at 0x00020000 (VMA) by reset.S before entering long mode. */
ENTRY(_reset)

PHDRS {
    payload PT_LOAD FLAGS(7);
    stub    PT_LOAD FLAGS(5);
    reset   PT_LOAD FLAGS(5);
}

SECTIONS {
    /* 64-bit Zig firmware: linked for low RAM (small code model), stored at ROM base. */
    __fw_ram_start = 0x00020000;
    __fw_rom_base  = 0xFFFC0000;

    . = __fw_ram_start;
    .text : AT(__fw_rom_base) {
        *(.text .text.*)
    } :payload

    .rodata : ALIGN(16) {
        *(.rodata .rodata.*)
    } :payload

    .data : ALIGN(16) {
        *(.data .data.*)
    } :payload

    __fw_copy_end = .;
    __fw_copy_size = __fw_copy_end - __fw_ram_start;
    ASSERT(__fw_copy_size <= 0x3E000, "firmware payload outgrew 248 KiB ROM slot")

    .bss (NOLOAD) : ALIGN(16) {
        __fw_bss_start = .;
        *(.bss .bss.*)
        *(COMMON)
        __fw_bss_end = .;
    } :payload
    ASSERT(__fw_bss_end <= 0x00070000, "firmware BSS outgrew low RAM slot")

    /* 16/32/64-bit startup stub in top 8 KiB of ROM (VMA == LMA). */
    . = 0xFFFFE000;
    .entry16 : AT(0xFFFFE000) {
        KEEP(*(.entry16))
        KEEP(*(.entry32))
        KEEP(*(.entry64))
    } :stub
    ASSERT(. <= 0xFFFFFFF0, "startup stub ran into reset vector")

    /* x86 reset vector at 0xFFFFFFF0..0xFFFFFFFF (exact 16 bytes -> 256 KiB image). */
    . = 0xFFFFFFF0;
    .reset : AT(0xFFFFFFF0) {
        KEEP(*(.reset))
    } :reset

    /DISCARD/ : {
        *(.eh_frame*)
        *(.note.*)
        *(.comment)
    }
}
