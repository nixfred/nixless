//! Re-exports pure firmware modules for host-side unit testing (`zig build test`).
pub const elf = @import("elf.zig");
pub const fwcfg = @import("fwcfg.zig");
pub const mb2_build = @import("mb2_build.zig");
