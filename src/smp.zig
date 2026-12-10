//! Application CPUs: start them, park them in HLT, wake them with an IPI.
//! PRD 0b: an idle core executes HLT with interrupts enabled; there is no
//! unbounded polling loop and no periodic tick. During active work bursts
//! (layer-by-layer matvecs), APs spin with PAUSE for a few microseconds before
//! dropping into `sti; hlt` under a seq_cst Dekker asleep bitmask, so barriers
//! stay fast in flight and idle host CPU drops to ~0% immediately afterward.
const std = @import("std");
const acpi = @import("acpi.zig");
const clock = @import("clock.zig");
const cpuinfo = @import("cpuinfo.zig");
const cpu = @import("cpu.zig");
const abi = @import("engine_abi.zig");
const gdt = @import("gdt.zig");
const idt = @import("idt.zig");
const lapic = @import("lapic.zig");
const pmm = @import("pmm.zig");
const serial = @import("serial.zig");
const sym = @import("sym.zig");
const vmm = @import("vmm.zig");

const STACK_SIZE = 32 * 1024;
// Per-AP block: [guard][stack][guard][IST stack], 4 KiB pages.
const BLOCK_FRAMES = 1 + STACK_SIZE / 4096 + 1 + STACK_SIZE / 4096;
const ASLEEP_WORDS = (acpi.MAX_CPUS + 63) / 64;
const AP_PAUSE_SPINS: u32 = 4096;
const BSP_PAUSE_SPINS: u32 = 4096;

var apic_ids: [acpi.MAX_CPUS]u8 = undefined;
var cpu_count: usize = 1; // total online cores including BSP
var active_count = std.atomic.Value(usize).init(1); // active worker limit (1..cpu_count)
var bsp_id: u32 = 0;

var online = std.atomic.Value(usize).init(1);
var boot_index = std.atomic.Value(usize).init(0);

// Work dispatch state (BSP publishes before bumping generation).
var seen: [acpi.MAX_CPUS]std.atomic.Value(u32) = [_]std.atomic.Value(u32){std.atomic.Value(u32).init(0)} ** acpi.MAX_CPUS;
var generation = std.atomic.Value(u32).init(0);
var done = std.atomic.Value(usize).init(0);
var asleep: [ASLEEP_WORDS]std.atomic.Value(u64) = [_]std.atomic.Value(u64){std.atomic.Value(u64).init(0)} ** ASLEEP_WORDS;
var cur_work: ?abi.WorkFn = null;
var cur_ctx: usize = 0;

var results: [acpi.MAX_CPUS]u64 = [_]u64{0} ** acpi.MAX_CPUS;
const SLICE: u64 = 1 << 20;

fn sliceSum(index: usize) u64 {
    var s: u64 = 0;
    var x: u64 = index * SLICE;
    const end = x + SLICE;
    while (x < end) : (x += 1) s +%= x *% x +% 1;
    return s;
}

fn parallelSumWorker(idx: usize, _: usize, _: usize) callconv(.c) void {
    cpuinfo.selfTest();
    results[idx] = sliceSum(idx);
}

fn setAsleep(index: usize) void {
    const bit = @as(u64, 1) << @as(u6, @intCast(index & 63));
    _ = asleep[index >> 6].fetchOr(bit, .seq_cst);
}

fn clearAsleep(index: usize) void {
    const bit = @as(u64, 1) << @as(u6, @intCast(index & 63));
    _ = asleep[index >> 6].fetchAnd(~bit, .acq_rel);
}

/// Entered on each AP by the trampoline, on that AP's own stack.
export fn ap_entry() callconv(.c) noreturn {
    const index = boot_index.load(.acquire);
    const pc: *gdt.PerCpu = @ptrFromInt(percpu_base[index]);
    gdt.initAp(pc, ist_top[index]);
    idt.load();
    cpu.setCr0(cpu.cr0() | (1 << 16)); // WP, as on the BSP
    lapic.initAp();
    cpuinfo.enableSimdState();
    _ = online.fetchAdd(1, .acq_rel);

    // Wait loop: short bounded PAUSE spin for back-to-back layers, then HLT.
    while (true) {
        const my_gen = seen[index].load(.monotonic);
        var gen = generation.load(.acquire);
        if (gen == my_gen) {
            var spins: u32 = 0;
            while (spins < AP_PAUSE_SPINS) : (spins += 1) {
                gen = generation.load(.acquire);
                if (gen != my_gen) break;
                cpu.pause();
            }
        }
        if (gen != my_gen) {
            seen[index].store(gen, .monotonic);
            const lim = active_count.load(.acquire);
            if (index < lim) {
                if (cur_work) |f| f(index, lim, cur_ctx);
                const finished = done.fetchAdd(1, .acq_rel) + 1;
                if (finished == lim - 1) {
                    lapic.sendIpi(bsp_id, lapic.icrFixed(lapic.VEC_WAKE));
                }
            }
            continue;
        }
        // Dekker seq_cst fence against BSP: publish asleep bit BEFORE re-checking generation.
        // `sti; hlt` executes atomically under the x86 STI interrupt-shadow rule; if we skip
        // HLT because work arrived in the window, re-enable interrupts explicitly.
        cpu.disableInterrupts();
        setAsleep(index);
        if (generation.load(.seq_cst) == my_gen) {
            asm volatile ("sti; hlt" ::: .{ .memory = true });
        } else {
            cpu.enableInterrupts();
        }
        clearAsleep(index);
    }
}

var percpu_base: [acpi.MAX_CPUS]u64 = undefined;
var ist_top: [acpi.MAX_CPUS]u64 = undefined;

fn allBack() bool {
    const lim = active_count.load(.acquire);
    return done.load(.acquire) >= lim - 1;
}

pub fn coreCount() usize {
    return cpu_count;
}

pub fn activeCores() usize {
    return active_count.load(.acquire);
}

/// Limit worker parallelism to `n` cores (clamped to `1..cpu_count`). Unused APs stay halted.
pub fn setActiveCores(n: usize) void {
    const clamped = @max(@as(usize, 1), @min(n, cpu_count));
    active_count.store(clamped, .release);
}

fn readRflags() u64 {
    return asm volatile ("pushfq; popq %[f]"
        : [f] "=r" (-> u64),
    );
}

/// Dispatch `func(worker_idx, active_cores, ctx)` across active online cores (BSP + APs).
/// Returns once every active core has completed its slice.
pub fn runParallel(func: abi.WorkFn, ctx: usize) callconv(.c) void {
    const lim = active_count.load(.acquire);
    if (lim <= 1) {
        func(0, 1, ctx);
        return;
    }
    const saved_if = (readRflags() & 0x200) != 0;
    cur_work = func;
    cur_ctx = ctx;
    done.store(0, .release);
    // Dekker seq_cst fence against APs: bump generation BEFORE reading asleep mask.
    _ = generation.fetchAdd(1, .seq_cst);
    for (0..ASLEEP_WORDS) |w| {
        const m = asleep[w].load(.seq_cst);
        if (m == 0) continue;
        var bit_idx: usize = 0;
        while (bit_idx < 64) : (bit_idx += 1) {
            const idx = w * 64 + bit_idx;
            if (idx == 0 or idx >= lim) continue;
            if (m & (@as(u64, 1) << @as(u6, @intCast(bit_idx))) != 0) {
                lapic.sendIpi(apic_ids[idx], lapic.icrFixed(lapic.VEC_WAKE));
            }
        }
    }
    func(0, lim, ctx);

    var spins: u32 = 0;
    while (!allBack() and spins < BSP_PAUSE_SPINS) : (spins += 1) cpu.pause();
    if (!allBack()) {
        cpu.sleepUntil(allBack);
    }
    if (saved_if) cpu.enableInterrupts() else cpu.disableInterrupts();
}

/// Bring up every CPU the MADT lists. Prints the result.
pub fn start(info: *const acpi.Info) void {
    bsp_id = lapic.id();
    const tramp_len = sym.apTrampEnd() - sym.apTrampStart();
    if (tramp_len > 0xF00) @panic("AP trampoline too large");
    const dst: [*]u8 = @ptrFromInt(vmm.TRAMPOLINE);
    const src: [*]const u8 = @ptrFromInt(sym.apTrampStart());
    @memcpy(dst[0..tramp_len], src[0..tramp_len]);
    @as(*volatile u32, @ptrFromInt(vmm.TRAMPOLINE + 0xF00)).* = @intCast(vmm.cr3Value());
    @as(*volatile u64, @ptrFromInt(vmm.TRAMPOLINE + 0xF10)).* = @intFromPtr(&ap_entry);

    var started: usize = 1;
    for (info.apic_ids[0..info.cpu_count]) |id| {
        if (id == bsp_id) continue;
        const idx = started;

        // Stack block and per-CPU GDT/TSS, with unmapped guard pages.
        const block = pmm.allocContig(BLOCK_FRAMES) orelse @panic("E_OOM: no frames for an AP stack");
        const pc = pmm.alloc() orelse @panic("E_OOM: no frame for an AP GDT");
        percpu_base[idx] = pc;
        vmm.unmap4k(block);
        const stack_base = block + 4096;
        const guard2 = stack_base + STACK_SIZE;
        vmm.unmap4k(guard2);
        ist_top[idx] = guard2 + 4096 + STACK_SIZE;
        @as(*volatile u64, @ptrFromInt(vmm.TRAMPOLINE + 0xF08)).* = stack_base + STACK_SIZE;
        boot_index.store(idx, .release);

        const before = online.load(.acquire);
        lapic.sendIpi(id, lapic.ICR_INIT);
        clock.delayUs(10_000);
        lapic.sendIpi(id, lapic.icrSipi(@intCast(vmm.TRAMPOLINE >> 12)));
        clock.delayUs(200);
        lapic.sendIpi(id, lapic.icrSipi(@intCast(vmm.TRAMPOLINE >> 12)));

        var waited: u64 = 0;
        while (online.load(.acquire) == before and waited < 500_000) : (waited += 100) clock.delayUs(100);
        if (online.load(.acquire) == before) {
            serial.write("smp: AP with apic id ");
            serial.dec(id);
            serial.write(" did not start\n");
            continue;
        }
        apic_ids[idx] = id;
        started += 1;
    }
    cpu_count = started;
    active_count.store(started, .release);
    serial.write("smp: ");
    serial.dec(cpu_count);
    serial.write(" cores online\n");
}

/// Every core, the BSP included, sums its own slice; the BSP checks all of them.
pub fn parallelSumTest() void {
    results[0] = 0;
    runParallel(parallelSumWorker, 0);

    var ok = true;
    var total: u64 = 0;
    for (0..cpu_count) |i| {
        if (results[i] != sliceSum(i)) ok = false;
        total +%= results[i];
    }
    serial.write(if (ok) "smp: parallel sum ok on " else "smp: parallel sum MISMATCH on ");
    serial.dec(cpu_count);
    serial.write(" cores, total ");
    serial.hex(total);
    serial.write("\n");
    if (!ok) @panic("smp: parallel sum mismatch");
}
