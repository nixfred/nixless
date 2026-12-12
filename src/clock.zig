//! The TSC is the clock (PRD section 7, Time). Calibrated once against the
//! ACPI PM timer (3.579545 MHz) over a short, bounded window.
const std = @import("std");
const cpu = @import("cpu.zig");
const serial = @import("serial.zig");

const PM_HZ: u64 = 3_579_545;
const WINDOW_TICKS: u64 = PM_HZ / 50; // 20 ms

pub var tsc_khz: u64 = 0;
var tsc_at_entry: u64 = 0;
var rtc_boot_epoch: u64 = 0;

fn cmosRead(reg: u8) u8 {
    cpu.outb(0x70, reg);
    return cpu.inb(0x71);
}

fn bcdToBin(v: u8) u8 {
    return (v & 0x0F) + ((v >> 4) * 10);
}

fn daysFromCivil(y_in: i64, m_in: i64, d: i64) i64 {
    const y = y_in - @as(i64, if (m_in <= 2) 1 else 0);
    const era = @divFloor(y, 400);
    const yoe: u64 = @intCast(y - era * 400);
    const mp: u64 = @intCast(m_in + @as(i64, if (m_in > 2) -3 else 9));
    const doy: u64 = (153 * mp + 2) / 5 + @as(u64, @intCast(d)) - 1;
    const doe: u64 = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + @as(i64, @intCast(doe)) - 719468;
}

/// Read the CMOS RTC once at boot as UTC Unix epoch seconds (best effort, PRD section 7).
pub fn readRtcBoot() void {
    var spins: u32 = 0;
    while ((cmosRead(0x0A) & 0x80) != 0 and spins < 100_000) : (spins += 1) cpu.pause();
    var sec = cmosRead(0x00);
    var min = cmosRead(0x02);
    var hour = cmosRead(0x04);
    var day = cmosRead(0x07);
    var mon = cmosRead(0x08);
    var year = cmosRead(0x09);
    const reg_b = cmosRead(0x0B);
    if ((reg_b & 0x04) == 0) {
        sec = bcdToBin(sec);
        min = bcdToBin(min);
        hour = bcdToBin(hour & 0x7F) | (hour & 0x80);
        day = bcdToBin(day);
        mon = bcdToBin(mon);
        year = bcdToBin(year);
    }
    if ((reg_b & 0x02) == 0 and (hour & 0x80) != 0) {
        hour = ((hour & 0x7F) + 12) % 24;
    }
    if (mon == 0 or mon > 12 or day == 0 or day > 31) return;
    const full_year: i64 = 2000 + @as(i64, year);
    const days = daysFromCivil(full_year, mon, day);
    if (days < 0) return;
    rtc_boot_epoch = @as(u64, @intCast(days)) * 86400 + @as(u64, hour) * 3600 + @as(u64, min) * 60 + sec;
}

pub fn unixNow() u64 {
    return rtc_boot_epoch + uptimeUs() / 1_000_000;
}

pub inline fn rdtsc() u64 {
    var lo: u32 = undefined;
    var hi: u32 = undefined;
    asm volatile ("rdtsc"
        : [lo] "={eax}" (lo),
          [hi] "={edx}" (hi),
    );
    return (@as(u64, hi) << 32) | lo;
}

/// Call first thing in kmain: uptime counts from here.
pub fn markEntry() void {
    tsc_at_entry = rdtsc();
}

fn pmRead(port: u16, is32: bool) u64 {
    const v = cpu.inl(port);
    return if (is32) v else v & 0xFFFFFF;
}

/// Calibrate tsc_khz. Returns false (and leaves tsc_khz 0) if the PM timer
/// does not advance within the bound.
pub fn calibrate(pm_port: u16, pm32: bool) bool {
    if (pm_port == 0) return false;
    const mask: u64 = if (pm32) 0xFFFF_FFFF else 0xFF_FFFF;
    const start = pmRead(pm_port, pm32);
    const t0 = rdtsc();
    var elapsed: u64 = 0;
    var spins: u32 = 0;
    while (elapsed < WINDOW_TICKS and spins < 2_000_000) : (spins += 1) {
        elapsed = (pmRead(pm_port, pm32) -% start) & mask;
    }
    const t1 = rdtsc();
    if (elapsed < WINDOW_TICKS) return false;
    tsc_khz = (t1 - t0) * PM_HZ / (elapsed * 1000);
    return true;
}

pub fn uptimeUs() u64 {
    if (tsc_khz == 0) return 0;
    const delta: u128 = rdtsc() -% tsc_at_entry;
    return @intCast((delta * 1000) / tsc_khz);
}

/// Busy-wait. Boot-time only (INIT-SIPI timing); bounded and wrap-safe by construction.
pub fn delayUs(us: u64) void {
    const t0 = rdtsc();
    const span = usToTsc(us);
    while ((rdtsc() -% t0) < span) cpu.pause();
}

pub fn usToTsc(us: u64) u64 {
    const ticks: u128 = (@as(u128, us) * tsc_khz) / 1000;
    return @intCast(@min(ticks, std.math.maxInt(u64)));
}

pub fn tscInvariant() bool {
    if (cpu.cpuid(0x80000000, 0).eax < 0x80000007) return false;
    return cpu.cpuid(0x80000007, 0).edx & (1 << 8) != 0;
}

/// Hypervisor timing leaf 0x40000010 (EAX = TSC kHz), if the hypervisor offers one.
pub fn hypervisorTscKhz() ?u32 {
    if (cpu.cpuid(1, 0).ecx & (1 << 31) == 0) return null; // not under a hypervisor
    const max = cpu.cpuid(0x40000000, 0).eax;
    if (max < 0x40000010) return null;
    const khz = cpu.cpuid(0x40000010, 0).eax;
    return if (khz == 0) null else khz;
}

pub fn print() void {
    serial.write("tsc: ");
    serial.dec(tsc_khz);
    serial.write(" kHz, invariant ");
    serial.write(if (tscInvariant()) "yes" else "NO");
    serial.write(", hypervisor leaf ");
    if (hypervisorTscKhz()) |k| {
        serial.dec(k);
        serial.write(" kHz\n");
    } else serial.write("none\n");
}
