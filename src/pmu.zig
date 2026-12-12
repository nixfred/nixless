//! On-box x86-64 architectural PMU sampler (AMD Zen 4/5 PerfMonV2 + Intel Arch PMU v2+).
//! Strictly disabled (`PERF_CTL = 0`) outside active inference windows so `sti; hlt`
//! idle stays at ~0.017% host CPU with zero NMI/SMI overhead.
const std = @import("std");
const cpu = @import("cpu.zig");
const serial = @import("serial.zig");

pub const Mode = enum { none, amd_core, intel_arch };

pub var mode: Mode = .none;
pub var enabled: bool = false;
pub var num_counters: u8 = 0;

var global_ctl_msr: u32 = 0;
var ctl0_msr: u32 = 0;
var ctr0_msr: u32 = 0;
var ctl1_msr: u32 = 0;
var ctr1_msr: u32 = 0;
var ev_cycles: u64 = 0;
var ev_instr: u64 = 0;
var active: bool = false;

pub var cycles_total: u64 = 0;
pub var instructions_total: u64 = 0;
pub var last_cycles: u64 = 0;
pub var last_instructions: u64 = 0;

/// Probe architectural core PMU via CPUID. Never writes an MSR unless CPUID confirms
/// support and `pmu=0` is not present on the kernel cmdline.
pub fn init(cmdline: []const u8) void {
    mode = .none;
    enabled = false;
    num_counters = 0;
    if (std.mem.indexOf(u8, cmdline, "pmu=0") != null) return;

    const l0 = cpu.cpuid(0, 0);
    const is_amd = (l0.ebx == 0x68747541 and l0.edx == 0x69746E65 and l0.ecx == 0x444D4163);
    const is_intel = (l0.ebx == 0x756E6547 and l0.edx == 0x49656E69 and l0.ecx == 0x6C65746E);

    if (is_amd) {
        const max_ext = cpu.cpuid(0x8000_0000, 0).eax;
        if (max_ext >= 0x8000_0022) {
            const ext1 = cpu.cpuid(0x8000_0001, 0);
            const l22 = cpu.cpuid(0x8000_0022, 0);
            const has_ext_core = (ext1.ecx & (1 << 23)) != 0;
            const has_v2 = (l22.eax & 1) != 0;
            const n_core: u8 = @intCast(l22.ebx & 0x0F);
            if (has_ext_core and has_v2 and n_core >= 2) {
                mode = .amd_core;
                num_counters = n_core;
                global_ctl_msr = 0xC000_0301; // MSR_AMD64_PERF_CNTR_GLOBAL_CTL (PerfMonV2)
                ctl0_msr = 0xC001_0200;
                ctr0_msr = 0xC001_0201;
                ctl1_msr = 0xC001_0202;
                ctr1_msr = 0xC001_0203;
                // EN (bit 22) | OS (bit 17) | USR (bit 16) + event select (0x76 cycles, 0xC0 retired instrs)
                ev_cycles = 0x0043_0076;
                ev_instr = 0x0043_00C0;
                enabled = true;
            }
        }
    } else if (is_intel and l0.eax >= 0x0A) {
        const l0a = cpu.cpuid(0x0A, 0);
        const ver = l0a.eax & 0xFF;
        const n_cnt: u8 = @intCast((l0a.eax >> 8) & 0xFF);
        // EBX bit 0 = 0 => core cycles available; bit 1 = 0 => instructions retired available.
        if (ver >= 2 and n_cnt >= 2 and (l0a.ebx & 0x03) == 0) {
            mode = .intel_arch;
            num_counters = n_cnt;
            global_ctl_msr = 0x38F; // IA32_PERF_GLOBAL_CTRL (Arch PMU v2+)
            ctl0_msr = 0x186;
            ctr0_msr = 0xC1;
            ctl1_msr = 0x187;
            ctr1_msr = 0xC2;
            ev_cycles = 0x0043_003C;
            ev_instr = 0x0043_00C0;
            enabled = true;
        }
    }

    if (enabled) {
        // Ensure counters start stopped and zeroed.
        cpu.wrmsr(global_ctl_msr, 0);
        cpu.wrmsr(ctl0_msr, 0);
        cpu.wrmsr(ctl1_msr, 0);
        cpu.wrmsr(ctr0_msr, 0);
        cpu.wrmsr(ctr1_msr, 0);
        serial.write("pmu: ");
        serial.write(if (mode == .amd_core) "amd-perfmon-v2" else "intel-arch-v2");
        serial.write(" (");
        serial.dec(num_counters);
        serial.write(" core counters, gated off when idle)\n");
    }
}

/// Start BSP hardware cycle + retired-instruction counters for an active compute window.
pub fn begin() void {
    if (!enabled or active) return;
    active = true;
    cpu.wrmsr(global_ctl_msr, 0);
    cpu.wrmsr(ctl0_msr, 0);
    cpu.wrmsr(ctl1_msr, 0);
    cpu.wrmsr(ctr0_msr, 0);
    cpu.wrmsr(ctr1_msr, 0);
    cpu.wrmsr(ctl0_msr, ev_cycles);
    cpu.wrmsr(ctl1_msr, ev_instr);
    cpu.wrmsr(global_ctl_msr, 0x3);
}

/// Stop BSP counters immediately (before returning to HLT) and accumulate deltas.
pub fn end() void {
    if (!enabled or !active) return;
    cpu.wrmsr(global_ctl_msr, 0);
    cpu.wrmsr(ctl0_msr, 0);
    cpu.wrmsr(ctl1_msr, 0);
    const cyc = cpu.rdmsr(ctr0_msr) & 0x0000_FFFF_FFFF_FFFF;
    const ins = cpu.rdmsr(ctr1_msr) & 0x0000_FFFF_FFFF_FFFF;
    last_cycles = cyc;
    last_instructions = ins;
    cycles_total +|= cyc;
    instructions_total +|= ins;
    active = false;
}

/// Last measured IPC scaled by 100 (e.g., `245` = `2.45` instructions/cycle).
pub fn lastIpcX100() u64 {
    if (last_cycles == 0) return 0;
    return @intCast(@min((@as(u128, last_instructions) * 100) / last_cycles, std.math.maxInt(u64)));
}
