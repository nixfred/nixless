//! Low-level x86 port I/O, COM1 serial logging, and halt helpers for Nixless firmware.

pub inline fn outb(port: u16, v: u8) void {
    asm volatile ("outb %[v], %[p]"
        :
        : [v] "{al}" (v),
          [p] "{dx}" (port),
    );
}

pub inline fn inb(port: u16) u8 {
    return asm volatile ("inb %[p], %[r]"
        : [r] "={al}" (-> u8),
        : [p] "{dx}" (port),
    );
}

pub inline fn outw(port: u16, v: u16) void {
    asm volatile ("outw %[v], %[p]"
        :
        : [v] "{ax}" (v),
          [p] "{dx}" (port),
    );
}

pub inline fn outl(port: u16, v: u32) void {
    asm volatile ("outl %[v], %[p]"
        :
        : [v] "{eax}" (v),
          [p] "{dx}" (port),
    );
}

pub inline fn inl(port: u16) u32 {
    return asm volatile ("inl %[p], %[r]"
        : [r] "={eax}" (-> u32),
        : [p] "{dx}" (port),
    );
}

pub inline fn pause() void {
    asm volatile ("pause");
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

pub fn haltForever() noreturn {
    while (true) asm volatile ("cli; hlt");
}

// --- 16550 UART on COM1 (0x3F8), 115200 8N1 ---
const COM1: u16 = 0x3F8;

pub fn serialInit() void {
    outb(COM1 + 1, 0x00); // interrupts off
    outb(COM1 + 3, 0x80); // DLAB on
    outb(COM1 + 0, 0x01); // 115200 baud
    outb(COM1 + 1, 0x00);
    outb(COM1 + 3, 0x03); // 8N1
    outb(COM1 + 2, 0xC7); // enable/clear FIFO
    outb(COM1 + 4, 0x0B); // RTS + DTR
}

pub fn putByte(b: u8) void {
    var spins: u32 = 0;
    while (inb(COM1 + 5) & 0x20 == 0 and spins < 100_000) : (spins += 1) pause();
    outb(COM1, b);
}

pub fn write(s: []const u8) void {
    for (s) |b| {
        if (b == '\n') putByte('\r');
        putByte(b);
    }
}

pub fn dec(v: u64) void {
    var buf: [20]u8 = undefined;
    var n = v;
    var i: usize = buf.len;
    while (true) {
        i -= 1;
        buf[i] = '0' + @as(u8, @intCast(n % 10));
        n /= 10;
        if (n == 0) break;
    }
    write(buf[i..]);
}

pub fn hex(v: u64) void {
    const digits = "0123456789abcdef";
    var buf: [16]u8 = undefined;
    var n = v;
    var i: usize = buf.len;
    while (true) {
        i -= 1;
        buf[i] = digits[@intCast(n & 0xF)];
        n >>= 4;
        if (n == 0) break;
    }
    write("0x");
    write(buf[i..]);
}

pub fn fatal(code: []const u8, detail: []const u8) noreturn {
    write("nixless-fw: FATAL ");
    write(code);
    write(": ");
    write(detail);
    write("\n");
    haltForever();
}
