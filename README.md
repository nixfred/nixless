<p align="center">
  <img src="assets/nixless-banner.svg" alt="Nixless" width="720">
</p>

<p align="center">
  <img alt="visibility: public" src="https://img.shields.io/badge/visibility-public-0c9793?style=flat-square&labelColor=070707">
  <img alt="license: TBD" src="https://img.shields.io/badge/license-TBD-52ca9a?style=flat-square&labelColor=070707">
  <img alt="status: v1.2.0" src="https://img.shields.io/badge/status-v1.2.0-89e0b7?style=flat-square&labelColor=070707">
</p>

## What Nixless is

Nixless is a bare-metal LLM inference operating system and custom x86-64 QEMU `q35` BIOS, written from scratch in **Zig 0.16.0** and **x86-64 assembly** with zero libc, zero POSIX, zero shell, and zero userland.

Power on a VM, run our 11.5 KiB firmware (or GRUB under SeaBIOS / OVMF), boot directly into our freestanding kernel, load a GGUF model straight into huge-paged physical RAM, bring up all CPU cores with AVX-512 VNNI / AVX2, acquire an IP via DHCP, and serve an OpenAI-compatible HTTP/1.1 + SSE inference API. When no request is in flight, every core parks in `sti; hlt` and costs **0.017% to 0.050%** of one host core.

## v1 Architecture (M0 through M7 Complete)

- **Custom x86-64 `q35` BIOS (`fw/`)**: 256 KiB flat ROM (`11.5 KiB` `.text`) starting at reset vector `0xFFFFFFF0`. Transitions real -> protected -> long mode, opens q35 ECAM (`0xB0000000`), PAM, and SMRAM, enumerates PCIe bridges and assigns 32/64-bit BARs, parses QEMU `fw_cfg` DMA (e820 memory map, ACPI table-loader, kernel ELF, optional model GGUF and cmdline), builds a Multiboot2-compatible handoff, and jumps directly to `kmain` with no SeaBIOS, OVMF, or GRUB.
- **Freestanding Kernel (`src/`)**: Soft-float, SSE-free core (`~806 KiB` ELF total) with GDT/TSS/IST stacks, full 32-vector IDT + frame-pointer panic backtraces, bitmap PMM (>4 GiB support), 1 GiB huge-page direct map with on-demand 2 MiB splitting and unmapped guard/null pages, ACPI MADT/FADT/MCFG, PM-timer calibrated TSC + LAPIC one-shot/TSC-deadline timer, INIT-SIPI-SIPI SMP with Dekker zero-IPI 2 ms bounded PAUSE barriers and `sti; hlt` worker parking, CPUID-gated AMD PerfMonV2 / Intel Arch PMU v2+ counters (strictly gated OFF during idle), and boot-time scratch/KV arena pre-faulting.
- **SIMD Inference Engine (`src/engine.zig`, `src/simd.S`)**: Separate hard-float AVX2/FMA/F16C + AVX-512 VNNI object linked behind an integer/pointer C ABI (`src/engine_abi.zig`).
  - **Architectures**: `qwen3` (QK-norm, NeoX RoPE), `qwen2` (QKV biases, NeoX RoPE), `llama` (Llama 3.x / SmolLM2, interleaved RoPE, optional `rope_freqs.weight`).
  - **Quantizations & Kernels**: 4-row vectorized AVX-512 VNNI & AVX2 decode kernels for `Q8_0` (0-ULP sequential block order), `Q4_K`, and `Q6_K`, vectorized RMSNorm/RoPE/F16C KV/attention/residual ops, wider prefetch lookahead, `F16` matvec, `F32` norms/biases, and `F16` (default, 64/64 exact) or opt-in `Q8_0` (`kv=q8`, 53.1% RAM) KV caches with prefix reuse.
  - **Batched Prefill & Continuous Multi-Slot Decode (`v1.1` / `v1.2`)**: Register-blocked `q8_gemm_rows_avx512vnni` (4x8, 0-ULP), `q8_gemm_rows_avx2` (4x4, 0-ULP), 4-row / 2x8 `q4k_gemm_rows_avx512vnni` & `q6k_gemm_rows_avx512vnni` (0-ULP vs AVX2 1x4), 64-token chunked parallel prefill (`prefillSlot`), and continuous 4-slot decode batching (`decodeBatch`, `slots=1..4`) stepping up to 4 concurrent HTTP/SSE sequences in a single DRAM weight pass (0-ULP bit-identical to serial decode).
  - **Tokenizers**: In-place GGUF byte-level BPE supporting `qwen2`/`qwen3`, `llama-bpe`/`llama3`, `smollm`, and `gpt-2`.
- **Model Delivery**: Multiboot2 module on hybrid ISO (`-Dmodel=...`), QEMU `fw_cfg` DMA (`opt/nixless/model`), or read-only modern VirtIO 1.2 block disk (`src/virtio_blk.zig`, `0x1042`/`0x1001`, supporting >4 GiB RAM).
- **Network & OpenAI API (`src/virtio_net.zig`, `src/net.zig`, `src/http.zig`, `src/server.zig`)**: Modern VirtIO 1.2 net driver with MSI-X wake, ARP/IPv4/ICMP/DHCP, 16 concurrent TCP connections with RFC 6298 RTT/RTO + Karn's algorithm + 3-dup-ACK fast retransmit + 4-slot OOO reassembly + zero-window probing, HTTP/1.1 keep-alive, continuous 4-slot HTTP/SSE batch scheduling with longest-prefix slot affinity and non-blocking `/health` + `/metrics` (TTFT, live DRAM-BW %, batch depth/steps/tokens, Dekker barrier wait, hardware PMU cycles/instructions), isolated mid-stream disconnect abort, optional static Bearer auth (`token=`), `temperature`/`top_k`/`top_p`/`min_p`/`repetition_penalty`/`logprobs_top`, and SSE streaming on `/v1/completions` and `/v1/chat/completions` (Qwen3, ChatML, and Llama-3 templates).

## Verified Correctness (64/64 Exact `llama.cpp` Parity)

Every supported architecture, quantization format, and tokenizer is verified 64-of-64 greedy tokens against pinned `llama.cpp` (`6606b17`) in `zig build test` and live on KVM:

| Model | Arch | Quants | Tokenizer / Chat | 64-Token Greedy Match |
| --- | --- | --- | --- | --- |
| Qwen3-0.6B Q8_0 | `qwen3` | `Q8_0` | `qwen2` / Qwen3 | 64/64 exact (10/10 byte-identical across boot paths, SIMD tiers, thread counts) |
| Qwen3-0.6B Q4_K_M | `qwen3` | `Q4_K` + `Q6_K` | `qwen2` / Qwen3 | 64/64 exact |
| Qwen2.5-0.5B-Instruct Q8_0 | `qwen2` | `Q8_0` | `qwen2` / ChatML | 64/64 exact |
| Llama-3.2-1B-Instruct Q4_K_M | `llama` | `Q4_K` + `Q6_K` | `llama-bpe` / Llama-3 | 64/64 exact (also verified via VirtIO-blk at 686 MiB/s) |
| SmolLM2-135M-Instruct F16 | `llama` | `F16` | `smollm` / ChatML | 64/64 exact (also verified via GRUB + VirtIO-blk) |

## Measured Performance (KVM Head-to-Head vs `llama.cpp`)

Head-to-head on identical 16-vCPU `q35` `cpu=host` KVM VMs (AMD Ryzen AI MAX+ 395, Zen 5 AVX-512 VNNI), `pp34` / `tg64` + 4-slot `batch4` decode (full methodology and scaling tables in [bench/results/2026-12-12-v1.2.md](bench/results/2026-12-12-v1.2.md), [bench/results/2026-12-10-v1.1.md](bench/results/2026-12-10-v1.1.md), and [bench/results/2026-12-10.md](bench/results/2026-12-10.md)):

| Model & Metric (16t unless noted) | Nixless v1.1.0 | **Nixless v1.2.0** (mean / peak) | `llama.cpp` (`6606b17`) | Delta |
| --- | :---: | :---: | :---: | :---: |
| **Qwen3-0.6B Q8_0 `pp34` (`kv=f16` / `kv=q8`)** | 990.5 (1,006.5) | **995.0** (peak **1,040.7**) / **1,059.3** (peak **1,088.2**) | 981.2 tok/s | **+1.4% to +8.0% faster** than `llama.cpp` |
| **Qwen3-0.6B Q8_0 `tg64` decode** | 120.2 (121.6) | **119.5 tok/s** (peak **125.0**; v1.0 peak 139.2) | 113.3 to 128.9 tok/s | Up to **97.8%** live DRAM BW; IPC `0.34-0.35` |
| **Qwen3-0.6B Q8_0 4-slot `batch4` decode** | - | **352.4 tok/s agg** (`kv=q8`) / **328.2** (`kv=f16`) | - | **2.84x to 2.95x** single-stream (`88.1`/`82.0` tok/s/seq) |
| **Qwen3-0.6B Q4_K_M `pp34` prefill** | 933.2 (978.8) | **1,189.7 tok/s** (peak **1,275.9**) | 1,553.9 tok/s | **+27.5% mean / +30.4% peak** vs v1.1 (zero-copy GGUF) |
| **Qwen3-0.6B Q4_K_M `tg64` / `batch4`** | 145.4 (150.9) | **130.8** (peak 134.2, host load 14-21) / **338.2 agg** (8t) | 159.4 tok/s | IPC `0.46-0.49`; 4-row/2x8 Q4_K + Q6_K |
| **Llama-3.2-1B Q4_K_M `pp34` (AVX-512 / AVX2)** | 520.0 / 296.5 | **640.8** (peak **672.0**) / **460.4** (peak **474.6**) | 914.2 tok/s | **+23.2% AVX-512 / +55.3% AVX2** vs v1.1 |
| **Llama-3.2-1B Q4_K_M `tg64` / `batch4` (AVX2)** | 59.2 (62.9) | **72.5** (peak **73.5**) / **310.6 tok/s agg** | - | **+22.5%** 1-seq, **4.29x** aggregate on AVX2 |

- **Live Multi-Client SSE Continuous Batching**: 4 concurrent streaming HTTP/SSE clients completed together in `1.65 to 1.67 s` (`154.8 tok/s` live TCP/SSE aggregate, `nixless_batch_slots_active = 4` mid-flight, aggregate hardware IPC `0.681`) with clean mid-stream disconnect isolation (hard-closing 1 client left the other 3 unaffected, `0` errors, `0` retransmits).
- **Hardware PMU Idle-Gating Proof**: AMD PerfMonV2 cycle counter delta over 60 seconds idle = **`0`** (`0.050%` host idle CPU), proving zero PMU/NMI overhead while parked in `sti; hlt`.
- **Cold-Start TTFT**: Boot-time `prefaultArena()` eliminates KVM NPT/THP demand-fault stalls on the first request (`run 1` Q8_0 prefill jumped **38.5x**, from `24.9` to `959.3 tok/s`).
- **Proxmox 4-Mode Boot & Idle CPU Gate (60s post-request idle, v1.2.0)**: SeaBIOS **0.033%**, OVMF UEFI **0.017%**, `nixless-fw` **0.050%**, VirtIO-blk **0.050%** (all 40x to 117x below the 2% ceiling).
- **HTTP/1.1 Load (`M4b` stress suite)**: `10,105 req/s` keep-alive `/health`, `7,847 req/s` fresh-conn `/health`, 16 concurrent sockets, clean recovery under `tc netem` (5% packet loss, 20 ms delay, 25% reorder), zero panics.

## Build, Test, and Run

Requirements: Zig `0.16.0`, QEMU (`qemu-system-x86_64`), `grub-mkrescue`, `xorriso`, `mtools`, and OVMF firmware packages for UEFI boot checks.

```bash
# Host unit tests (39 tests; real-model 64/64 tests run automatically if GGUFs exist in models/)
zig build test --summary all

# Build custom 256 KiB BIOS ROM + freestanding kernel
zig build firmware

# Build hybrid SeaBIOS + OVMF ISO (default tiny test fixture, or pass -Dmodel=path/to/model.gguf or -Dmodel=none)
zig build iso
zig build iso -Dmodel=models/qwen3-0.6b-q8_0.gguf

# Convenience local QEMU boot gates (SeaBIOS, OVMF UEFI, custom nixless-fw BIOS)
zig build run
zig build run-uefi
zig build run-fw

# Negative/fault gates (8 boot-fatal tests + 8 CPU exception/panic tests)
scripts/fatal-check.sh
scripts/panic-check.sh

# Full 4-mode Proxmox KVM gate (SeaBIOS, OVMF, nixless-fw, VirtIO-blk + 60s idle CPU check)
PROXMOX_HOST=<ssh-host> VM_ID=901 VM_IP=<guest-ip> \
  STORAGE_DIR=/path/on/host ISO_STORAGE=local ISO_DIR=/var/lib/vz/template/iso \
  scripts/proxmox-boot-check.sh seabios ovmf nixless-fw virtio-blk
```

### Kernel Command-Line Flags

Pass via `-Dcmdline="..."` on GRUB ISOs or `-fw_cfg name=opt/nixless/cmdline,string="..."` under `nixless-fw`:

- `ip=A.B.C.D mask=A.B.C.D gw=A.B.C.D`: static IPv4 instead of DHCP
- `token=<secret>`: require `Authorization: Bearer <secret>` on inference endpoints
- `threads=<N>`: cap active SMP worker threads
- `simd=avx2` or `simd=scalar`: force lower SIMD tier
- `ctx=<N>`: cap KV cache context length per slot (256..4096)
- `slots=<N>`: concurrent continuous-batch KV slots (1..4, auto-sized by free RAM)
- `kv=q8`: opt-in `Q8_0` KV cache (`53.1%` of F16 RAM, doubles context capacity; default `f16` for 64/64 exact parity)
- `pmu=0`: disable hardware PMU cycle/instruction sampling (enabled automatically on AMD PerfMonV2 / Intel Arch PMU v2+, strictly gated off when idle)
- `bench=1`: run the 3-run `pp34`/`tg64` + 4-slot `batch4` serial benchmark at boot
- `panic=reboot`: triple-fault/reset after printing panic dump

### Note on VirtIO-blk Raw GGUF Images

QEMU raw block devices expose `floor(file_size / 512)` 512-byte sectors. Because GGUF aligns to 32 bytes rather than 512 bytes, pad raw disk copies up to the next 512-byte boundary (`truncate -s $(( (sz + 511) / 512 * 512 )) model.raw`) before attaching with `-drive file=model.raw,format=raw,readonly=on,if=none,id=m0 -device virtio-blk-pci,drive=m0,disable-legacy=on`.

## Documentation

- [DESIGN.md](DESIGN.md): full PRD, architecture, and M0-M7 milestone record.
- [bench/results/2026-12-12-v1.2.md](bench/results/2026-12-12-v1.2.md): v1.2 multi-row Q4_K/Q6_K GEMM, 4-slot continuous decode batching, Q8_0 KV cache, live SSE, and hardware PMU benchmark report.
- [bench/results/2026-12-10-v1.1.md](bench/results/2026-12-10-v1.1.md): v1.1 multi-model head-to-head benchmark report (Q8_0 + Q4_K_M decode & batched prefill GEMM).
- [bench/results/2026-12-10.md](bench/results/2026-12-10.md): v1.0 M6 Q8_0 head-to-head benchmark report.
- [docs/nixless-v1-report.html](docs/nixless-v1-report.html): standalone dark-theme engineering report.

## License

All rights reserved by default until a `LICENSE` file is chosen. Model weights retain their original licenses and are never committed to this repository.
