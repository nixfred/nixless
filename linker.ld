/* Nixless kernel, GRUB path A: loaded at 1 MiB, identity mapped (M0).
   The Multiboot2 header must sit in the first 32 KiB of the file. */
ENTRY(_start)

PHDRS {
    text   PT_LOAD FLAGS(5);   /* R X */
    rodata PT_LOAD FLAGS(4);   /* R   */
    data   PT_LOAD FLAGS(6);   /* R W */
    note   PT_NOTE FLAGS(4);   /* R   */
}

SECTIONS {
    . = 1M;
    __kernel_start = .;

    .text : ALIGN(4096) {
        KEEP(*(.multiboot2))
        *(.boot.text)
        *(.text .text.*)
    } :text
    . = ALIGN(4096);
    __text_end = .;

    .rodata : ALIGN(4096) {
        *(.boot.rodata)
        *(.rodata .rodata.*)
    } :rodata
    .note.nixless : ALIGN(4) {
        KEEP(*(.note.nixless))
    } :rodata :note
    . = ALIGN(4096);
    __rodata_end = .;

    .data : ALIGN(4096) {
        *(.data .data.*)
    } :data

    .bss : ALIGN(4096) {
        *(.bss .bss.*)
        *(COMMON)
    } :data
    . = ALIGN(4096);
    __kernel_end = .;
    ASSERT(__kernel_end <= 0x200000, "kernel image outgrew the first 2 MiB (vmm maps it with 4 KiB pages)")

    /DISCARD/ : {
        *(.eh_frame*)
        *(.note.*)
        *(.comment)
    }
}
