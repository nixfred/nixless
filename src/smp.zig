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
// Bounded PAUSE spin windows (PRD 0b & M6): stays warm across layer-by-layer matmuls
// inside an active request (zero KVM HLT VMEXITs / IPIs), then drops to HLT 2 ms after idle.
const AP_SPIN_US: u64 = 2_000;
const BSP_SPIN_US: u64 = 5_000;

extern fn simd_mem_read_sum_avx2(ptr: [*]const u8, bytes: usize) callconv(.c) u64;
extern fn simd_mem_read_sum_avx512(ptr: [*]const u8, bytes: usize) callconv(.c) u64;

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
var bsp_asleep = std.atomic.Value(u32).init(0);
var cur_work: ?abi.WorkFn = null;
var cur_ctx: usize = 0;
pub var last_wake_us: u64 = 0;
pub var mem_bw_mb_s: u64 = 0;
pub var barrier_calls_total: u64 = 0;
pub var barrier_wait_us_total: u64 = 0;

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

    // Wait loop: bounded TSC-timed PAUSE spin for back-to-back layers, then HLT.
    const spin_ticks = clock.usToTsc(AP_SPIN_US);
    while (true) {
        const my_gen = seen[index].load(.monotonic);
        var gen = generation.load(.acquire);
        if (gen == my_gen and spin_ticks > 0) {
            const t0 = clock.rdtsc();
            while ((clock.rdtsc() -% t0) < spin_ticks) {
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
                // Dekker seq_cst fence against BSP: increment done BEFORE checking bsp_asleep.
                const finished = done.fetchAdd(1, .seq_cst) + 1;
                if (finished == lim - 1 and bsp_asleep.load(.seq_cst) != 0) {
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
    return done.load(.seq_cst) >= lim - 1;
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
    barrier_calls_total += 1;
    func(0, lim, ctx);

    if (!allBack()) {
        const wait_t0 = clock.rdtsc();
        const bsp_ticks = clock.usToTsc(BSP_SPIN_US);
        if (bsp_ticks > 0) {
            while (!allBack() and (clock.rdtsc() -% wait_t0) < bsp_ticks) cpu.pause();
        }
        while (!allBack()) {
            // Dekker seq_cst fence against APs: publish bsp_asleep BEFORE re-checking done.
            cpu.disableInterrupts();
            bsp_asleep.store(1, .seq_cst);
            if (!allBack()) {
                asm volatile ("sti; hlt" ::: .{ .memory = true });
            } else {
                cpu.enableInterrupts();
            }
            bsp_asleep.store(0, .release);
        }
        if (clock.tsc_khz > 0) {
            barrier_wait_us_total += @intCast((@as(u128, clock.rdtsc() -% wait_t0) * 1000) / clock.tsc_khz);
        }
    }
    if (saved_if) cpu.enableInterrupts() else cpu.disableInterrupts();
}

fn nopWorker(_: usize, _: usize, _: usize) callconv(.c) void {}

/// Measure parked-AP wake latency (PRD 1.4 & 14.6: target < 1000 us).
pub fn measureWakeLatency() void {
    if (activeCores() <= 1) return;
    // Wait until all active APs have entered HLT (bounded by AP_SPIN_US + 3 ms).
    clock.delayUs(AP_SPIN_US + 3_000);
    const t0 = clock.uptimeUs();
    runParallel(nopWorker, 0);
    const cold_us = clock.uptimeUs() - t0;
    const t1 = clock.uptimeUs();
    runParallel(nopWorker, 0);
    const warm_us = clock.uptimeUs() - t1;
    last_wake_us = cold_us;
    serial.write("smp: wake latency cold ");
    serial.dec(cold_us);
    serial.write(" us, warm ");
    serial.dec(warm_us);
    serial.write(" us (");
    serial.dec(activeCores());
    serial.write(" cores)\n");
}

const BwJob = struct {
    ptr: [*]const u8,
    bytes: usize,
    use_avx512: bool,
    sinks: [acpi.MAX_CPUS]u64 = [_]u64{0} ** acpi.MAX_CPUS,
};

fn bwWorker(idx: usize, count: usize, ctx: usize) callconv(.c) void {
    const j: *BwJob = @ptrFromInt(ctx);
    const chunk = (j.bytes / count) & ~@as(usize, 255);
    const p = j.ptr + idx * chunk;
    j.sinks[idx] = if (j.use_avx512)
        simd_mem_read_sum_avx512(p, chunk)
    else
        simd_mem_read_sum_avx2(p, chunk);
}

/// Measure parallel DRAM read bandwidth ceiling over `buf` (PRD 1.4 & 15, 3 passes, best MB/s).
pub fn measureMemoryBandwidth(buf: []const u8) u64 {
    const min_bytes: usize = 32 * 1024 * 1024;
    if (buf.len < min_bytes) return 0;
    const len = buf.len & ~@as(usize, 4095);
    var job: BwJob = .{
        .ptr = buf.ptr,
        .bytes = len,
        .use_avx512 = cpuinfo.features.avx512f,
    };
    // Warm up one pass, then take best of 3 passes.
    runParallel(bwWorker, @intFromPtr(&job));
    var best_mb_s: u64 = 0;
    var sink: u64 = 0;
    for (0..3) |_| {
        const t0 = clock.uptimeUs();
        runParallel(bwWorker, @intFromPtr(&job));
        const dt = clock.uptimeUs() - t0;
        for (0..activeCores()) |i| sink ^= job.sinks[i];
        if (dt > 0) {
            // bytes / us == MB/s (decimal 10^6 bytes/s); compute accurately via u128
            const mb_s: u64 = @intCast((@as(u128, len) * 1_000_000) / (@as(u128, dt) * 1_000_000));
            if (mb_s > best_mb_s) best_mb_s = mb_s;
        }
    }
    mem_bw_mb_s = best_mb_s;
    serial.write("bench: mem_bw ");
    serial.dec(best_mb_s / 1000);
    serial.write(".");
    serial.dec((best_mb_s % 1000) / 100);
    serial.write(" GB/s (");
    serial.dec(len >> 20);
    serial.write(" MiB, ");
    serial.dec(activeCores());
    serial.write(" cores, sink ");
    serial.hex(sink & 0xFFFF);
    serial.write(")\n");
    return best_mb_s;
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
