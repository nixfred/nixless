const std = @import("std");
const zon = @import("build.zig.zon");

pub fn build(b: *std.Build) void {
    // Early kernel code must not touch SSE or AVX: no state is enabled yet.
    const F = std.Target.x86.Feature;
    var off = std.Target.Cpu.Feature.Set.empty;
    for ([_]F{ .mmx, .sse, .sse2, .avx, .avx2 }) |f| off.addFeature(@intFromEnum(f));
    var on = std.Target.Cpu.Feature.Set.empty;
    on.addFeature(@intFromEnum(F.soft_float));

    const target = b.resolveTargetQuery(.{
        .cpu_arch = .x86_64,
        .os_tag = .freestanding,
        .abi = .none,
        .cpu_features_sub = off,
        .cpu_features_add = on,
    });
    // The kernel ships as ReleaseSafe (PRD 6b); override with -Doptimize=Debug|ReleaseFast.
    const optimize = b.option(std.builtin.OptimizeMode, "optimize", "Optimization mode (default ReleaseSafe)") orelse .ReleaseSafe;

    const git_hash = b.option([]const u8, "git-hash", "Short commit hash shown in the banner") orelse gitHash(b);
    const opts = b.addOptions();
    opts.addOption([]const u8, "version", zon.version);
    opts.addOption([]const u8, "git_hash", git_hash);
    const panic_test = b.option([]const u8, "panic-test", "Deliberate fault after boot: pf, null, ro, so, de, ud, df or assert") orelse "";
    opts.addOption([]const u8, "panic_test", panic_test);

    const kmod = b.createModule(.{
        .root_source_file = b.path("src/main.zig"),
        .target = target,
        .optimize = optimize,
        .code_model = .small, // M0 is identity mapped at 1 MiB; higher half comes in M1
        .red_zone = false,
        .single_threaded = true,
        .unwind_tables = .none,
        .omit_frame_pointer = false, // panic backtraces walk rbp
    });
    kmod.addImport("build_options", opts.createModule());
    kmod.addAssemblyFile(b.path("src/boot.S"));
    kmod.addAssemblyFile(b.path("src/isr.S"));
    kmod.addAssemblyFile(b.path("src/ap.S"));

    const kernel = b.addExecutable(.{ .name = "nixless.elf", .root_module = kmod, .use_llvm = true });
    // The SIMD self-tests and Q8_0 asm kernels need an assembler that accepts AVX2,
    // AVX-512 and VNNI, so they are their own object built for a richer CPU; the kernel stays SSE-free.
    var simd_on = std.Target.Cpu.Feature.Set.empty;
    for ([_]F{ .avx, .avx2, .fma, .f16c, .avx512f, .avx512bw, .avx512vl, .avx512vnni }) |f| simd_on.addFeature(@intFromEnum(f));
    const simd_target = b.resolveTargetQuery(.{
        .cpu_arch = .x86_64,
        .os_tag = .freestanding,
        .abi = .none,
        .cpu_features_add = simd_on,
    });
    const simd_mod = b.createModule(.{ .target = simd_target, .optimize = optimize });
    simd_mod.addAssemblyFile(b.path("src/simd.S"));
    kmod.addObject(b.addObject(.{ .name = "simd", .root_module = simd_mod }));

    // Inference engine object (PRD M3): AVX2 + FMA + F16C, hard-float, behind the
    // integer/pointer C ABI in engine_abi.zig so the kernel stays SSE-free.
    var eng_on = std.Target.Cpu.Feature.Set.empty;
    for ([_]F{ .avx, .avx2, .fma, .f16c }) |f| eng_on.addFeature(@intFromEnum(f));
    const eng_target = b.resolveTargetQuery(.{
        .cpu_arch = .x86_64,
        .os_tag = .freestanding,
        .abi = .none,
        .cpu_features_add = eng_on,
    });
    const eng_mod = b.createModule(.{
        .root_source_file = b.path("src/engine.zig"),
        .target = eng_target,
        .optimize = .ReleaseFast,
        .code_model = .small,
        .red_zone = false,
        .single_threaded = true,
        .unwind_tables = .none,
        .omit_frame_pointer = false,
    });
    kmod.addObject(b.addObject(.{ .name = "engine", .root_module = eng_mod, .use_llvm = true }));
    kernel.setLinkerScript(b.path("linker.ld"));
    b.installArtifact(kernel);

    // Nixless BIOS firmware (PRD section 4, M5): 256 KiB flat ROM with reset vector at 0xFFFFFFF0.
    const fw_mod = b.createModule(.{
        .root_source_file = b.path("fw/main.zig"),
        .target = target,
        .optimize = .ReleaseSmall,
        .code_model = .small,
        .red_zone = false,
        .single_threaded = true,
        .unwind_tables = .none,
        .omit_frame_pointer = false,
    });
    fw_mod.addImport("build_options", opts.createModule());
    fw_mod.addAssemblyFile(b.path("fw/reset.S"));
    const fw_elf = b.addExecutable(.{ .name = "nixless-fw.elf", .root_module = fw_mod, .use_llvm = true });
    fw_elf.entry = .{ .symbol_name = "_reset" };
    fw_elf.setLinkerScript(b.path("fw/firmware.ld"));
    const fw_bin = b.addObjCopy(fw_elf.getEmittedBin(), .{ .format = .bin });
    const fw_step = b.step("firmware", "Build zig-out/bin/nixless-fw.bin (256 KiB QEMU q35 BIOS ROM)");
    fw_step.dependOn(&b.addInstallBinFile(fw_bin.getOutput(), "nixless-fw.bin").step);
    fw_step.dependOn(&b.addInstallArtifact(fw_elf, .{}).step);
    fw_step.dependOn(&b.addInstallArtifact(kernel, .{}).step);

    // Hybrid ISO (SeaBIOS and OVMF): GRUB 2 + Multiboot2.
    const iso_tree = b.addWriteFiles();
    _ = iso_tree.addCopyFile(kernel.getEmittedBin(), "boot/nixless.elf");
    // The model rides along as a Multiboot2 module. Default: the small test fixture
    // (so the boot check can run the matmul test); -Dmodel=none builds an ISO with no
    // module (the E_NO_MODEL test); -Dmodel=<path> bakes a real model in.
    const model_opt = b.option([]const u8, "model", "GGUF to put on the ISO as a module, or 'none'") orelse "tests/fixtures/tiny.gguf";
    const cmdline_opt = b.option([]const u8, "cmdline", "Optional kernel command line for GRUB ISO") orelse "";
    const have_model = !std.mem.eql(u8, model_opt, "none");
    if (have_model) _ = iso_tree.addCopyFile(b.path(model_opt), "boot/model.gguf");
    const grub_tmpl = @embedFile("grub.cfg");
    const grub_step1 = std.mem.replaceOwned(u8, b.allocator, grub_tmpl, "@MODULE@", if (have_model) "module2 /boot/model.gguf model" else "") catch @panic("OOM");
    const grub_cfg = std.mem.replaceOwned(u8, b.allocator, grub_step1, "@CMDLINE@", cmdline_opt) catch @panic("OOM");
    _ = iso_tree.add("boot/grub/grub.cfg", grub_cfg);
    const mkrescue = b.addSystemCommand(&.{"grub-mkrescue"});
    mkrescue.addArg("-o");
    const iso = mkrescue.addOutputFileArg("nixless.iso");
    mkrescue.addDirectoryArg(iso_tree.getDirectory());
    const iso_step = b.step("iso", "Build zig-out/nixless.iso (needs grub-mkrescue, xorriso, mtools)");
    iso_step.dependOn(&b.addInstallFile(iso, "nixless.iso").step);

    // Convenience QEMU run steps (PRD section 13.2)
    const run_cmd = b.addSystemCommand(&.{ "scripts/qemu-boot-check.sh", "seabios" });
    run_cmd.step.dependOn(iso_step);
    b.step("run", "Boot zig-out/nixless.iso under QEMU SeaBIOS").dependOn(&run_cmd.step);

    const run_uefi_cmd = b.addSystemCommand(&.{ "scripts/qemu-boot-check.sh", "ovmf" });
    run_uefi_cmd.step.dependOn(iso_step);
    b.step("run-uefi", "Boot zig-out/nixless.iso under QEMU OVMF (UEFI)").dependOn(&run_uefi_cmd.step);

    const run_fw_cmd = b.addSystemCommand(&.{ "scripts/qemu-boot-check.sh", "nixless-fw" });
    run_fw_cmd.step.dependOn(fw_step);
    b.step("run-fw", "Boot kernel with custom Nixless BIOS (-bios nixless-fw.bin)").dependOn(&run_fw_cmd.step);

    // Host-side parser, tokenizer and engine tests: zig build test
    const test_mod = b.createModule(.{
        .root_source_file = b.path("src/gguf_test.zig"),
        .target = b.graph.host,
        .optimize = .ReleaseSafe,
    });
    const host_simd_mod = b.createModule(.{ .target = simd_target, .optimize = .ReleaseFast });
    host_simd_mod.addAssemblyFile(b.path("src/simd.S"));
    test_mod.addObject(b.addObject(.{ .name = "host_simd", .root_module = host_simd_mod }));
    const fw_pkg = b.createModule(.{ .root_source_file = b.path("fw/pkg.zig"), .target = b.graph.host, .optimize = .ReleaseSafe });
    test_mod.addImport("fw_pkg", fw_pkg);
    for ([_][]const u8{ "tiny", "mini-qwen3", "bad-arch", "qwen3-no-hparams", "qwen3-bad-shape", "qwen3-missing" }) |name| {
        test_mod.addAnonymousImport(b.fmt("{s}.gguf", .{name}), .{ .root_source_file = b.path(b.fmt("tests/fixtures/{s}.gguf", .{name})) });
    }
    const test_filter = b.option([]const u8, "filter", "Filter host tests by substring");
    const tests = b.addTest(.{ .root_module = test_mod, .use_llvm = true, .filters = if (test_filter) |f| &.{f} else &.{} });
    const test_step = b.step("test", "Run the host-side parser, tokenizer, SIMD and inference tests");
    test_step.dependOn(&b.addRunArtifact(tests).step);
}

fn gitHash(b: *std.Build) []const u8 {
    var code: u8 = undefined;
    const out = b.runAllowFail(&.{ "git", "describe", "--always", "--dirty", "--abbrev=7" }, &code, .ignore) catch return "nogit";
    return std.mem.trim(u8, out, " \n\r");
}
