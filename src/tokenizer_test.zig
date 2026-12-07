//! Host-side tokenizer tests against golden token IDs from pinned llama.cpp
//! (commit 6606b17dd38199a6320ea788536ab14007ebe60c) on Qwen3-0.6B Q8_0.
//! When models/qwen3-0.6b-q8_0.gguf is absent (e.g. clean CI checkout), the real-model
//! tests skip cleanly while the synthetic GPT-2 BPE tests still run.
const std = @import("std");
const gguf = @import("gguf.zig");
const tokenizer = @import("tokenizer.zig");

const Case = struct {
    text: []const u8,
    ids: []const u32,
};

// Golden vectors captured directly from `llama-tokenize --no-bos --ids`.
const golden_cases = [_]Case{
    .{ .text = "Hello, world!", .ids = &.{ 9707, 11, 1879, 0 } },
    .{ .text = "The quick brown fox jumps over the lazy dog.", .ids = &.{ 785, 3974, 13876, 38835, 34208, 916, 279, 15678, 5562, 13 } },
    .{ .text = "It's a test: don't, we're, I've, I'm, they'll, you'd, IT'S, WE'RE.", .ids = &.{ 2132, 594, 264, 1273, 25, 1513, 944, 11, 582, 2299, 11, 358, 3003, 11, 358, 2776, 11, 807, 3278, 11, 498, 4172, 11, 8700, 13272, 11, 19677, 94153, 13 } },
    .{ .text = "fn main() -> u64 { return 0xDEADBEEF + 1234567890; }", .ids = &.{ 8822, 1887, 368, 1464, 575, 21, 19, 314, 470, 220, 15, 78979, 94373, 7099, 37, 488, 220, 16, 17, 18, 19, 20, 21, 22, 23, 24, 15, 26, 335 } },
    .{ .text = "  leading   spaces\tand\nnewlines\r\n\r\n   trailing  ", .ids = &.{ 220, 6388, 256, 12621, 52477, 198, 931, 7969, 871, 256, 27748, 256 } },
    .{ .text = "1 23 456 7890 3.14159 -42", .ids = &.{ 16, 220, 17, 18, 220, 19, 20, 21, 220, 22, 23, 24, 15, 220, 18, 13, 16, 19, 16, 20, 24, 481, 19, 17 } },
    .{ .text = "Caf\xc3\xa9 na\xc3\xafve r\xc3\xa9sum\xc3\xa9 \xe6\x97\xa5\xe6\x9c\xac\xe8\xaa\x9e\xe3\x83\x86\xe3\x82\xb9\xe3\x83\x88 \xf0\x9f\x9a\x80\xf0\x9f\x94\xa5\xe2\x9c\xa8", .ids = &.{ 34, 2577, 963, 94880, 586, 9333, 1242, 963, 75402, 21894, 102819, 140592, 11162, 248, 222, 144670, 144232 } },
    .{ .text = "<|im_start|>user\nWhat is 2 + 2?<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .ids = &.{ 151644, 872, 198, 3838, 374, 220, 17, 488, 220, 17, 30, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 } },
    .{ .text = "Nixless is a bare-metal LLM operating system written in Zig and x86-64 assembly.", .ids = &.{ 45, 941, 1717, 374, 264, 12461, 88832, 444, 10994, 10350, 1849, 5326, 304, 73761, 323, 856, 23, 21, 12, 21, 19, 14614, 13 } },
    .{ .text = "<|im_start|>user\nExplain in one clear paragraph what a bare-metal operating system does when a computer boots.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", .ids = &.{ 151644, 872, 198, 840, 20772, 304, 825, 2797, 14311, 1128, 264, 12461, 88832, 10350, 1849, 1558, 979, 264, 6366, 25236, 13, 151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271 } },
};

test "qwen3 tokenizer matches llama-tokenize across the full golden corpus and round-trips" {
    const gpa = std.testing.allocator;
    const io = std.testing.io;
    const file = std.Io.Dir.cwd().readFileAlloc(io, "models/qwen3-0.6b-q8_0.gguf", gpa, .limited(800 * 1024 * 1024)) catch |e| switch (e) {
        error.FileNotFound => return error.SkipZigTest,
        else => return e,
    };
    defer gpa.free(file);

    const model = try gpa.create(gguf.Model);
    defer gpa.destroy(model);
    try gguf.parse(file, model);

    const need = try tokenizer.Tokenizer.arenaBytes(model);
    const arena = try gpa.alignedAlloc(u8, .@"16", need);
    defer gpa.free(arena);

    const tok = try gpa.create(tokenizer.Tokenizer);
    defer gpa.destroy(tok);
    try tokenizer.Tokenizer.init(model, arena, tok);

    try std.testing.expectEqual(@as(usize, 151936), tok.tokens.len);
    try std.testing.expectEqual(@as(usize, 151387), tok.merge_count);
    try std.testing.expectEqual(@as(u32, 151645), tok.eos_id);

    var ids_buf: [256]u32 = undefined;
    var dec_buf: [1024]u8 = undefined;
    for (golden_cases) |c| {
        const n = try tok.encode(c.text, &ids_buf, true);
        try std.testing.expectEqualSlices(u32, c.ids, ids_buf[0..n]);

        // Round-trip decode must reproduce the exact UTF-8 bytes.
        var total: usize = 0;
        for (ids_buf[0..n]) |id| {
            const piece = try tok.decodeToken(id, dec_buf[total..], true);
            total += piece.len;
        }
        try std.testing.expectEqualStrings(c.text, dec_buf[0..total]);
    }
}
