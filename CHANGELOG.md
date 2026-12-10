# Changelog

All notable milestones for Nixless are documented here.

## [1.1.0] - 2026-12-10

Performance release: 4-row vectorized `Q4_K`/`Q6_K` SIMD kernels, register-blocked batched prefill GEMM engine, and boot-time arena pre-faulting.

### Added
- **4-Row Vectorized `Q4_K` & `Q6_K` Kernels (`src/simd.S`)**: Replaced 1-row `Q4_K` and `Q6_K` loops with 4-row register-blocked AVX-512 VNNI and AVX2 matvec kernels (`q4k_matvec_rows_avx512vnni`, `q4k_matvec_rows_avx2`, `q6k_matvec_rows_avx512vnni`, `q6k_matvec_rows_avx2`), zero stack spills on AVX-512 VNNI, 4x activation reuse, single-instruction `vpermd` scale broadcasts, 8-lane batch `vcvtph2ps`, and unified FMA block accumulation (0-ULP identical across AVX2 and AVX-512 VNNI).
  - `Qwen3-0.6B Q4_K_M` 16t decode: `61.7` -> **`145.4 tok/s` mean (`150.9` peak, 2.36x to 2.45x faster, 91.2% to 94.7% of `llama.cpp`)**.
  - `Llama-3.2-1B Q4_K_M` 16t decode: `26.7` -> **`81.2 tok/s` mean (`85.2` peak, 3.04x to 3.19x faster, 83.9% to 88.0% of `llama.cpp`)**.
- **Batched Prefill GEMM Engine (`src/simd.S`, `src/engine.zig`, `src/infer.zig`)**:
  - Added register-blocked `q8_gemm_rows_avx512vnni` (4x8, 0-ULP bit-identical to sequential scalar), `q8_gemm_rows_avx2` (4x4, 0-ULP bit-identical), and `q4k_gemm_rows_avx512vnni` (1x8, zero-copy GGUF), plus L1d-tiled multi-token dispatch for `F16`/`Q6_K`.
  - Added `State.prefillBatch` and C ABI `nixless_engine_prefill_batch` (`PREFILL_MAX_BATCH = 64`), streaming every layer's weight matrices from DRAM once per 64-token chunk across parallel RMSNorm/quantize, fused QKV GEMM, RoPE+KV store, causal GQA attention, and fused Gate+Up+SwiGLU GEMM workers while preserving KV prefix reuse and mid-prefill disconnect polling.
  - `Qwen3-0.6B Q8_0` 16t `pp34` prefill: `136.6 to 155.6` -> **`990.5 tok/s` mean (`1,006.5` peak, 6.4x to 7.25x faster)**, **beating pinned `llama.cpp` (`981.2 tok/s`)** at both 1t (`138.7` vs `132.9`) and 16t.
  - `Qwen3-0.6B Q4_K_M` 16t `pp34` prefill: **`933.2 tok/s` mean (`978.8` peak)**; `Llama-3.2-1B Q4_K_M` 16t `pp34`: **`520.0 tok/s` mean (`574.1` peak)**.
- **Boot-Time Arena Pre-Faulting (`src/infer.zig`)**: Added `prefaultArena()` over scratch and KV buffers at boot, eliminating `400 to 1,300 ms` KVM NPT/THP demand-fault stalls on the first inference request (`run 1` Q8_0 prefill improved 38.5x from `24.9` to `959.3 tok/s`).
- **Verification & Benchmark Report (`src/engine_test.zig`, `bench/results/2026-12-10-v1.1.md`)**: Expanded host test suite to **33/33 tests** (0-ULP Q8_0 and Q4_K GEMM parity across odd/even blocks, rows, batch sizes, and non-tight strides; multi-chunk >64 and KV prefix reuse `prefillBatch` bit-identity; 5/5 real HuggingFace GGUFs 64/64 exact via `prefillBatch`), Grok Build audited, `0.017%` 60s idle CPU verified on `hex`.

## [1.0.0] - 2026-12-10

Complete v1.0 bare-metal LLM inference operating system and custom x86-64 QEMU `q35` BIOS (Milestones M0 through M7).

### Added
- **M0 (Boot & Hybrid ISO)**: Freestanding Zig 0.16.0 + x86-64 assembly kernel (`src/boot.S`, `src/main.zig`), Multiboot2 header, 64-bit long mode, COM1 serial console, hybrid SeaBIOS + OVMF GRUB ISO, and `scripts/qemu-boot-check.sh`.
- **M1 (Kernel Core & SMP)**: GDT/TSS/IST stacks, full 32-vector IDT with frame-pointer panic backtraces (`src/panic.zig`, 8/8 `scripts/panic-check.sh`), bitmap PMM supporting RAM above 4 GiB, VMM with unmapped null/guard pages and RX/RO permissions, ACPI MADT/FADT/MCFG, PM-timer calibrated TSC, LAPIC one-shot/TSC-deadline timers, INIT-SIPI-SIPI SMP with `sti; hlt` worker parking, and CPUID + XCR0 AVX2/AVX-512 state enablement.
- **M2 (GGUF & Q8_0 Reference)**: In-place bounds-checked GGUF v3 parser (`src/gguf.zig`, 30,000-mutation fuzz test), Q8_0 Zig reference and bit-identical AVX2/AVX-512 VNNI kernels matching NumPy at 0 ppm, and 8/8 `scripts/fatal-check.sh` boot-fatal codes.
- **M3 (Transformer Inference Engine)**: Separate hard-float AVX2/FMA/F16C + AVX-512 VNNI engine object behind an integer/pointer C ABI (`src/engine_abi.zig`, `src/engine.zig`, `src/simd.S`), freestanding math (`src/math.zig`), pure-integer in-place byte-level BPE tokenizer (`src/tokenizer.zig`), F16 KV cache, and 64/64 exact greedy decode parity vs pinned `llama.cpp` (`6606b17`) on Qwen3-0.6B Q8_0.
- **M4a + M4b (VirtIO 1.2 Net, RFC TCP/IP, OpenAI HTTP/1.1 + SSE API)**: PCIe ECAM + >4 GiB MMIO BAR mapping + MSI-X interrupts, modern VirtIO 1.2 net driver (`src/virtio_net.zig`), zero-heap ARP/IPv4/ICMP/DHCP/TCP stack (`src/net.zig`) with 16 concurrent connections, RFC 6298 RTT/RTO, Karn's algorithm, 3-dup-ACK fast retransmit, 4-slot OOO reassembly, zero-window persist probing, TIME_WAIT/FIN_WAIT_2 eviction, HTTP/1.1 keep-alive, FIFO inference queue with immediate `/health` and `/metrics`, mid-stream disconnect abort, optional static Bearer auth (`token=`), `min_p`/`repetition_penalty`/`logprobs_top`, KV prefix reuse, and chunked SSE streaming (`10,105 req/s` keep-alive `/health`, clean recovery under `tc netem` 5% loss / 20 ms delay / 25% reorder).
- **M5 (Custom q35 BIOS Firmware)**: 256 KiB flat ROM (`fw/`, `11.5 KiB` `.text`) starting at reset vector `0xFFFFFFF0` with real -> protected -> long mode bring-up, q35 ECAM/PAM/SMRAM/PMBASE init, recursive PCIe Type-1 bridge walking and 32/64-bit BAR assignment, QEMU `fw_cfg` DMA (e820, ACPI table-loader, kernel ELF, optional model and cmdline), and direct Multiboot2-format handoff to `kmain` with no SeaBIOS, OVMF, or GRUB.
- **M6 (Performance Tuning & Head-to-Head Benchmark)**: 4-row vectorized AVX-512 VNNI and AVX2 Q8_0 kernels (0-ULP sequential block order), AVX2 `vcvtps2dq` activation quantizer, 1 GiB huge pages (`pdpe1gb`, lifting VM DRAM BW from `47.7` to `98.8 GB/s`), Dekker zero-IPI 2 ms bounded PAUSE spin barrier (`1 us` warm / `220 us` cold wake), fused L1d parallel SwiGLU, prefill LM-head skip, `threads=`/`simd=`/`ctx=`/`bench=1` controls, and head-to-head KVM benchmark report (`bench/results/2026-12-10.md`: `120.8 to 122.0 tok/s` mean, `139.2 tok/s` peak = `89.2%` DRAM BW vs `113.3 tok/s` on `llama.cpp`, 10/10 byte-identical determinism).
- **M7 (Multi-Quant, Multi-Arch, VirtIO-blk & Proxmox 4-Mode Gate)**:
  - `F16`, `Q4_K`, and `Q6_K` scalar, AVX2, and AVX-512 VNNI kernels.
  - Generalized engine and validator for `qwen3`, `qwen2` (QKV biases), and `llama` (Llama 3.x / SmolLM2, interleaved RoPE, optional `rope_freqs.weight`).
  - `qwen2`, `llama-bpe`/`llama3`, `smollm`, and `gpt-2` pre-tokenizers with per-model chat templates (Qwen3, ChatML, Llama-3).
  - Modern VirtIO 1.2 block driver (`src/virtio_blk.zig`, `0x1042`/`0x1001`, >4 GiB RAM, `686 MiB/s` measured KVM load).
  - 31/31 host tests passing with 64/64 exact `llama.cpp` parity across 5 real GGUFs (`Qwen3-0.6B Q8_0`, `Qwen3-0.6B Q4_K_M`, `Qwen2.5-0.5B Q8_0`, `Llama-3.2-1B Q4_K_M`, `SmolLM2-135M F16`).
  - Parameterized 4-mode Proxmox KVM boot gate (`scripts/proxmox-boot-check.sh`) verified live across SeaBIOS (`0.050%` idle), OVMF UEFI (`0.033%` idle), `nixless-fw` (`0.050%` idle), and VirtIO-blk (`0.017%` idle).
  - Standalone dark-theme engineering report (`docs/nixless-v1-report.html`).
