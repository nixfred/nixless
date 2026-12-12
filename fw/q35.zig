//! QEMU q35 chipset initialization (PRD section 4.2 step 6, section 4.4).
//! Every chipset register write cites its Intel Q35/MCH or ICH9 datasheet section.
const io = @import("io.zig");

/// PCIe ECAM window base (256 MiB, 256 buses), matching QEMU q35's MCFG ACPI table.
pub const ECAM_BASE: u64 = 0xB000_0000;

/// ACPI PM I/O base matching QEMU q35's FADT (PM timer at PMBASE + 0x08 = 0x0608).
pub const PM_IO_BASE: u32 = 0x0600;

const PCI_CFG_ADDR: u16 = 0x0CF8;
const PCI_CFG_DATA: u16 = 0x0CFC;

fn cfgAddr(bus: u8, dev: u8, func: u8, offset: u8) u32 {
    return 0x8000_0000 |
        (@as(u32, bus) << 16) |
        (@as(u32, dev & 0x1F) << 11) |
        (@as(u32, func & 0x07) << 8) |
        (@as(u32, offset) & 0xFC);
}

pub fn cfgRead32(bus: u8, dev: u8, func: u8, offset: u8) u32 {
    io.outl(PCI_CFG_ADDR, cfgAddr(bus, dev, func, offset));
    return io.inl(PCI_CFG_DATA);
}

pub fn cfgWrite32(bus: u8, dev: u8, func: u8, offset: u8, val: u32) void {
    io.outl(PCI_CFG_ADDR, cfgAddr(bus, dev, func, offset));
    io.outl(PCI_CFG_DATA, val);
}

pub fn cfgWrite8(bus: u8, dev: u8, func: u8, offset: u8, val: u8) void {
    const shift: u5 = @intCast((offset & 3) * 8);
    const mask: u32 = @as(u32, 0xFF) << shift;
    const old = cfgRead32(bus, dev, func, offset & 0xFC);
    cfgWrite32(bus, dev, func, offset & 0xFC, (old & ~mask) | (@as(u32, val) << shift));
}

pub fn init() void {
    // 1. Q35 DRAM Controller / MCH (Bus 0, Dev 0, Func 0; vendor 0x8086, device 0x29C0).
    // Intel 3 Series / Q35 Express Chipset Datasheet, section 5.1.15 (PCIEXBAR, 0x60..0x67):
    //   Bits [31:28] = base 0xB0000000, bits [2:1] = 00 (256 MiB / 256 buses), bit 0 = 1 (enable).
    cfgWrite32(0, 0, 0, 0x64, 0x0000_0000);
    cfgWrite32(0, 0, 0, 0x60, @as(u32, @truncate(ECAM_BASE)) | 0x01);

    // Intel Q35 Datasheet, sections 5.1.18-5.1.24 (PAM0..PAM6, 0x90..0x96):
    //   Open 0xC0000..0xFFFFF as read/write RAM (0x3 = RE|WE per nibble) so QEMU's ACPI
    //   linker/loader can place the RSDP in ZONE_FSEG (0xF0000..0xFFFFF).
    cfgWrite8(0, 0, 0, 0x90, 0x30); // PAM0: 0xF0000..0xFFFFF RW
    cfgWrite8(0, 0, 0, 0x91, 0x33); // PAM1: 0xC0000..0xC7FFF RW
    cfgWrite8(0, 0, 0, 0x92, 0x33); // PAM2: 0xC8000..0xCFFFF RW
    cfgWrite8(0, 0, 0, 0x93, 0x33); // PAM3: 0xD0000..0xD7FFF RW
    cfgWrite8(0, 0, 0, 0x94, 0x33); // PAM4: 0xD8000..0xDFFFF RW
    cfgWrite8(0, 0, 0, 0x95, 0x33); // PAM5: 0xE0000..0xE7FFF RW
    cfgWrite8(0, 0, 0, 0x96, 0x33); // PAM6: 0xE8000..0xEFFFF RW

    // Intel Q35 Datasheet, section 5.1.25 (SMRAMC, 0x9D):
    //   Bit 4 (D_LCK=1 -> 0x10): lock SMRAM closed (also forces D_OPEN=0); Nixless never uses SMM.
    cfgWrite8(0, 0, 0, 0x9D, 0x10);

    // 2. ICH9 LPC Interface Bridge (Bus 0, Dev 31, Func 0; vendor 0x8086, device 0x2918).
    // Intel ICH9 Datasheet, section 13.1.16 (PMBASE, 0x40):
    //   Bits [15:7] = ACPI I/O base (0x0600), bit 0 = 1 (I/O space indicator).
    cfgWrite32(0, 31, 0, 0x40, PM_IO_BASE | 0x01);

    // Intel ICH9 Datasheet, section 13.1.17 (ACPI_CNTL, 0x44):
    //   Bit 7 (ACPI_EN = 0x80): decode PMBASE I/O range so the 3.579545 MHz PM timer ticks.
    cfgWrite8(0, 31, 0, 0x44, 0x80);

    io.write("fw-q35: ECAM ");
    io.hex(ECAM_BASE);
    io.write(", PAM open, SMRAM closed, PMBASE ");
    io.hex(PM_IO_BASE);
    io.write("\n");
}
