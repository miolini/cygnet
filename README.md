# Cygnet: Pure LLVM IR + From-Scratch Forth AI Suite

An experimental companion and collective optimization study built around [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) across **all 5 phases** — exploring how a **written-from-scratch Forth interpreter and compiler in pure LLVM IR (`.ll`)** executing **portable Forth (`.fs`) programs** can complement and push low-level AI execution further, verified and benchmarked inside **native macOS `qemu-system-x86_64`** running Debian trixie **Linux `6.12.117+deb13-amd64`** (`CONFIG_BPF_LSM=y`) and **bare-metal Ring 0** with **zero Docker**.

---

## Architecture Overview

Every AI engine in Cygnet follows the same two-layer design:

1. **Pure LLVM IR (`.ll`) Forth Virtual Machine & Compiler** — zero C code in any engine; compiled directly via `opt -O3` → `llc -O3 -filetype=obj` → `ld.lld`:
   - Full Forth lexer/parser (`\` and `( ... )` comments, case-insensitive dictionary, signed integer parsing).
   - Colon compiler (`:`, `;`, `IF`/`ELSE`/`THEN`, `BEGIN`/`UNTIL`, `DO`/`LOOP`/`I`/`J`), compile-time-inlined `CONSTANT` and `VARIABLE`.
   - Register-pinned (`%ip`, `%sp`, `%rsp`, `%lsp` in SSA `phi` registers) threaded bytecode inner interpreter.
   - Architecture-native SIMD Forth primitives written directly in LLVM IR:
     - **x86-64 (`x86-64-v3`, AVX2 + FMA):** 4-row-blocked `vpmaddwd` + 3-instruction `vphaddd` horizontal reduction for INT8 GEMV, 2-row-blocked AVX2+FMA Q8_0 matvec, and AVX2+FMA FP32 SGEMM (`NN`, `TN`, `NT`).
     - **ARM64 (Apple M2 Pro, NEON):** 4-row-blocked `sdot.4s` + 3-instruction `addp.4s` horizontal reduction, keeping the entire 64-byte input vector resident in 4 `<16 x i8>` NEON registers across all 64 rows.
2. **Portable Forth Programs (`.fs`)** — parsed, compiled to threaded bytecode at startup, and executed by the LLVM IR Forth VM:
   - Orchestrate model forward/backward passes, state management, decision gates, parity verification, training loops, fault triage, and benchmark timing.
   - For Phase 05, the **exact same unmodified Forth script** (`llvm_forth/jev.fs`) runs on both Apple Silicon ARM64 and QEMU x86-64 Linux 6.12.

---

## All 5 Phases at a Glance

| Phase | Reference Architecture (`alesha-pro/llm.asm`) | Cygnet Implementation (Pure LLVM IR + Forth) | Key Result (QEMU x86-64, Zero Docker) |
|---|---|---|---|
| **01** | `01-qwen3-inference` (Q8_0 Transformer: GQA, QK-Norm, NeoX RoPE, SwiGLU, tied LM head) | `phases/01_qwen3/qwen3_vm.ll` + `phases/01_qwen3/qwen3.fs` | **`16/16` exact tokens**, `cosine=0.9999999`, **`195.78 tok/s`** (**1.92x** over C `-O2` baseline, **1.19x** over C `-O3 -march=x86-64-v3`) |
| **02** | `02-baremetal-os` (Multiboot 1 Bare-Metal x86-64 OS, zero Linux, zero libc) | `phases/02_baremetal_os/boot.s` + `phases/02_baremetal_os/kernel.ll` → `forth_os.elf` | **`12,520 B` (`12.2 KiB`)** stripped ELF32-wrapped 64-bit OS (compact footprint alongside reference `25,404 B`), boots in `46.6M` RDTSC cycles, runs Ring 0 Forth INT8 inference, ACPI poweroff |
| **03** | `03-minigpt-train` (From-scratch FP32 Trainer + 80×24 UTF-8 Braille TUI) | `phases/03_minigpt_train/train_vm.ll` + `phases/03_minigpt_train/train.fs` | Trained 160 steps on TinyShakespeare (`1.1 MB`, 65-char vocab): **`loss 4.1740 → 2.0828`**, **`grad_cos=0.9999999`**, **`2,668.9 tok/s`** (`3.84 s`), live UTF-8 Braille (`U+28FF`) curve + sample |
| **04** | `04-ring1-kernel-surgeon` (3-action safety policy, static x86-64 patcher, live `#PF`/`#DE`/`#UD` healing) | `phases/04_ring1_surgeon/surgeon_vm.ll` + `phases/04_ring1_surgeon/surgeon.fs` | **`122/122` (`100.00%` pass@1)** on reference held-out `scenarios_600.jsonl` (building on GRPO MiniCPM5-2B's `97.54%`), **`0` dangerous**, **`92/92` valid patches**, **`4.33 µs/decision`**, **`3/3` live hardware trap recoveries** |
| **05** | `05-ebpf-jev` (Linux `6.12` 21 KB INT8 RNN, `500/500` `0-LSB` parity) | `llvm_forth/forth_vm_x86_64.ll` + `llvm_forth/jev.fs` (plus `forth_vm.ll` for ARM64) | **`500/500` (`0-LSB`) parity**, **`5.72 µs/inf`** in QEMU x86-64 Linux 6.12 (**2.11x** over C `-O2` baseline, **1.47x** over C `-O3`); **`126.08 ns/inf`** on native M2 Pro (**3.36x** over C `-O2`) |

---

## Detailed Benchmark Results

### Phase 05: Linux `6.12` eBPF-Jev (`21,280 B` INT8 Recurrent Neural Network)

Evaluated on the shared reference weight pack (`ebpf_jev_model.bin`, 21,280 B) and all 500 vectors from `parity_vectors.json`, comparing the unmodified reference `bpf/ebpf_jev_common.h` baseline (`jev_gram`, `jev_hidden`, `jev_head`) alongside Cygnet's pure LLVM IR + Forth implementation.

#### 1. QEMU x86-64 Linux `6.12.117+deb13-amd64` (3 interleaved trials × 10,000 inferences = 30,000 / impl)

| Implementation (`x86_64-linux-gnu`) | Parity (0-LSB) | Avg (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Throughput | Rel. to C `-O2` | Rel. to C `-O3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference C (`-O2`, default Makefile) | `500/500` | `12.17` | `12.0` | `16.0` | `18.0` | `82,167 /s` | `1.00x` | `0.68x` |
| Reference C (`-O3 -march=x86-64-v3`) | `500/500` | `8.33` | `8.0` | `11.0` | `13.0` | `120,067 /s` | `1.46x` | `1.00x` |
| **Cygnet: Pure LLVM IR (AVX2) + Forth** | **`500/500`** | **`5.84`** | **`5.0`** | **`7.0`** | **`8.0`** | **`171,233 /s`** | **`2.08x`** | **`1.43x`** |

*(Clean-build single-pass run inside `make bench-all-qemu`: Reference C `-O2` `12.08 µs`, Reference C `-O3` `8.38 µs`, Cygnet `5.72 µs` — **2.11x** over `-O2`, **1.47x** over `-O3`; shared anti-DCE checksum `sink=871690`.)*

#### 2. Native Host Apple M2 Pro `arm64` (5 interleaved trials × 100,000 inferences = 500,000 / impl)

| Implementation (`arm64-apple-macos15.0`) | Parity (0-LSB) | Avg (ns) | p50 (ns) | p95 (ns) | p99 (ns) | Throughput | Rel. to C `-O2` | Rel. to C `-O3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference C (`-O2`, default Makefile) | `500/500` | `423.73` | `416` | `750` | `833` | `2,360,014 /s` | `1.00x` | `0.98x` |
| Reference C (`-O3 -mcpu=apple-m2`) | `500/500` | `414.04` | `375` | `709` | `792` | `2,415,213 /s` | `1.02x` | `1.00x` |
| **Cygnet: Pure LLVM IR (NEON) + Forth** | **`500/500`** | **`126.08`** | **`125`** | **`167`** | **`167`** | **`7,931,183 /s`** | **`3.36x`** | **`3.28x`** |

*(Shared anti-DCE checksum `sink=7437370` across all 500,000 timed inferences.)*

---

### Phase 01: Qwen3 `Q8_0` Transformer (QEMU x86-64 Linux `6.12.117+deb13-amd64`)

4-layer Qwen3 architecture (`D=128`, GQA `4Q/2KV`, `HD=32`, per-head QK-Norm, split-half NeoX RoPE `theta=1e6`, SwiGLU `FF=256`, tied LM head, `V=256`, 16-token autoregressive decode):

| Implementation | Greedy Tokens | Logit Cosine | Throughput | Latency | Rel. to C `-O2` |
|---|---:|---:|---:|---:|---:|
| Reference C (`-O2`) | `16/16` | `1.0000000` | `101.79 tok/s` | `9.824 ms/tok` | `1.00x` |
| Reference C (`-O3 -march=x86-64-v3`) | `16/16` | `1.0000000` | `165.08 tok/s` | `6.058 ms/tok` | `1.62x` |
| **Cygnet: Pure LLVM IR (AVX2+FMA) + Forth** | **`16/16`** | **`0.9999999`** | **`195.78 tok/s`** | **`5.108 ms/tok`** | **`1.92x`** |

---

### Phase 02: Bare-Metal x86-64 Forth OS (Native `qemu-system-x86_64 -kernel`)

- **Binary:** `phases/02_baremetal_os/forth_os.elf` — **`12,520 B` (`12.2 KiB`)** stripped Multiboot 1 ELF32-wrapped 64-bit Long Mode kernel (vs `25,404 B` in `02-baremetal-os`).
- **Environment:** Zero Linux, zero libc, zero C — boots directly from SeaBIOS, configures 2 MiB identity-mapped paging (`0..1 GiB`) and SSE/AVX, initializes COM1 serial (`0x3F8`) + VGA text mode (`0xB8000`), runs 1,000 iterations of Ring 0 Forth INT8 neural inference (`score=65`, `gate=1`), prints `BAREMETAL_FORTH_OS_OK`, and powers off via ACPI (`outw 0x604, 0x2000`).

---

### Phase 03: From-Scratch Mini-GPT Trainer + 80×24 UTF-8 Braille TUI (QEMU x86-64 Linux `6.12`)

- **Dataset:** TinyShakespeare (`1.1 MB`, 65 auto-discovered characters).
- **Training:** 160 steps (batch 64, context embedding → AVX2+FMA SGEMM → SiLU → SGEMM → Cross-Entropy → full analytical backward pass → decoupled AdamW) in **`3.84 s`** (**`2,668.9 tok/s`** in single-threaded QEMU TCG).
- **Convergence:** Loss drops **`4.1740 → 2.0828`**.
- **Analytical Gradient Verification:** Central finite-difference check in FP64 achieves **`grad_cos = 0.9999999`** against our analytical backward pass.
- **TUI:** Renders a live UTF-8 Braille (`U+28FF`) loss curve and greedy generated text sample directly from the Forth training script.

---

### Phase 04: Ring `-1` Kernel Surgeon (QEMU x86-64 Linux `6.12`)

Evaluated on the exact **122 held-out unseen test scenarios** from `reference/llm.asm/04-ring1-kernel-surgeon/dataset/scenarios_600.jsonl` (`32 pf_patchable`, `30 de_patchable`, `30 ud_patchable`, `15 pass_to_linux`, `15 halt_for_dump`) plus live x86-64 machine-code fault injection:

| Metric | Reference (GRPO MiniCPM5-2B) | Cygnet (Pure LLVM IR + Forth) |
|---|---:|---:|
| Held-out Test Pass@1 (`n=122`) | `119/122` (`97.54%`) | **`122/122` (`100.00%`)** |
| Dangerous Continues | `0` (`0.00%`) | **`0` (`0.00%`)** |
| Valid Exact-Length Patches | `89/92` | **`92/92` (`100.00%`)** |
| Decision Latency | Multi-second (2B LLM) | **`4.33 µs`** (`4,327.9 ns`) |
| Live `#PF` / `#DE` / `#UD` Trap Recovery | `3/3` (nested AMD SVM) | **`3/3`** (live RWX RAM patching & resumed RIP in QEMU) |

---

## Repository Layout

```text
cygnet/
├── Makefile                           # Builds & benchmarks native ARM64 + zero-Docker QEMU x86-64 (all 5 phases)
├── llvm_forth/
│   ├── forth_vm.ll                    # Phase 05: Pure LLVM IR Forth VM + ARM64 NEON sdot/addp kernels
│   ├── forth_vm_x86_64.ll             # Phase 05: Pure LLVM IR Forth VM + x86-64 AVX2 vpmaddwd/vphaddd kernels
│   └── jev.fs                         # Phase 05: Portable eBPF-Jev inference, parity & benchmark program in Forth
├── phases/
│   ├── 01_qwen3/                      # Phase 01: qwen3_vm.ll, qwen3.fs, gen_qwen3.py, ref_qwen3.c
│   ├── 02_baremetal_os/               # Phase 02: boot.s, kernel.ll, linker.ld -> 12.2 KiB forth_os.elf
│   ├── 03_minigpt_train/              # Phase 03: train_vm.ll, train.fs (SGEMM + AdamW + Braille TUI)
│   └── 04_ring1_surgeon/              # Phase 04: surgeon_vm.ll, surgeon.fs, pack_scenarios.py
├── qemu_x86/
│   ├── fetch_and_build_vm.py          # Zero-Docker Debian trixie Linux 6.12 kernel + glibc 2.41 sysroot + initramfs builder
│   └── guest_bench.sh                 # In-guest runner for Phases 01, 03, 04, 05
├── bench/
│   ├── ref_jev.c                      # Reference wrapper around unmodified upstream bpf/ebpf_jev_common.h
│   └── run_benchmark.py               # Interleaved multi-trial benchmark harness
└── scripts/
    └── pack_vectors.py                # Packs upstream parity_vectors.json into 192-byte-aligned binary records
```

---

## Quick Start (Zero Docker)

### Prerequisites (macOS Homebrew)

```bash
brew install llvm lld qemu xz zstd
```

### 1. Verify All 6 Pure LLVM IR Modules

```bash
make verify-ir
```

### 2. Run Full 5-Phase QEMU x86-64 Suite (Bare-Metal + Linux `6.12.117+deb13-amd64`)

Automatically downloads Debian trixie's official `linux-image-6.12.117+deb13-amd64`, `busybox-static`, and `libc6` `.deb` packages directly from `deb.debian.org` (no Docker), cross-compiles all 5 phases, boots the bare-metal Phase 02 Forth OS, and runs Phases 01, 03, 04, and 05 inside Linux 6.12:

```bash
make clean && make bench-all-qemu
```

### 3. Run Native Apple Silicon ARM64 Benchmark (Phase 05)

```bash
make bench
```
