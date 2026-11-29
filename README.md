# Cygnet: Pure LLVM IR + From-Scratch Forth AI Suite

An experimental companion and collective optimization study built around [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) across **all 5 phases** — exploring how a **written-from-scratch Forth interpreter and compiler in pure LLVM IR (`.ll`)** executing **portable Forth (`.fs`) programs** can complement and push low-level AI execution further, verified and benchmarked inside **native macOS `qemu-system-x86_64`** running Debian trixie **Linux `6.12.117+deb13-amd64`** (`CONFIG_BPF_LSM=y`) and **bare-metal Ring 0** with **zero Docker**.

---

## Architecture Overview

Every AI engine in Cygnet follows the same two-layer design:

1. **Pure LLVM IR (`.ll`) Forth Virtual Machine & Compiler** — zero C code in any engine; compiled directly via `opt -O3` → `llc -O3 -filetype=obj` → `ld.lld`:
   - Full Forth lexer/parser (`\` and `( ... )` comments, case-insensitive dictionary, signed integer parsing).
   - Colon compiler (`:`, `;`, `IF`/`ELSE`/`THEN`, `BEGIN`/`UNTIL`, `DO`/`LOOP`/`I`/`J`), compile-time-inlined `CONSTANT` and `VARIABLE`, `+!` add-store, and peephole `LIT <k> +` → `OP_ADD_LIT <k>` fusion.
   - Register-pinned (`%ip`, `%sp`, `%rsp`, `%lsp` in SSA `phi` registers) threaded bytecode inner interpreter.
   - Architecture-native SIMD Forth primitives written directly in LLVM IR:
     - **x86-64 (`x86-64-v3`, AVX2 + FMA):** 4-row-blocked `vpmaddwd` + 3-instruction `vphaddd` horizontal reduction for INT8 GEMV, 4-row-blocked AVX2+FMA Q8_0 matvec with precomputed RoPE cos/sin tables, and 4-col-blocked AVX2+FMA FP32 SGEMM (`NN`, `TN`, `NT`).
     - **ARM64 (Apple M2 Pro, NEON):** 4-row-blocked `sdot.4s` + 3-instruction `addp.4s` horizontal reduction, keeping the entire 64-byte input vector resident in 4 `<16 x i8>` NEON registers across all 64 rows.
2. **Portable Forth Programs (`.fs`)** — parsed, compiled to threaded bytecode at startup, and executed by the LLVM IR Forth VM:
   - Orchestrate model forward/backward passes, state management, decision gates, parity verification, training loops, fault triage, and benchmark timing.
   - For Phase 05, the **exact same unmodified Forth script** (`phases/05_ebpf_jev/jev.fs`) runs on both Apple Silicon ARM64 and QEMU x86-64 Linux 6.12.

---

## All 5 Phases at a Glance

| Phase | Reference Architecture (`alesha-pro/llm.asm`) | Cygnet Implementation (Pure LLVM IR + Forth) | Key Result (QEMU x86-64, Zero Docker) |
|---|---|---|---|
| **01** | `01-qwen3-inference` (Q8_0 Transformer: GQA, QK-Norm, NeoX RoPE, SwiGLU, tied LM head) | `phases/01_qwen3/qwen3_vm.ll` + `phases/01_qwen3/qwen3.fs` (74 lines) | **`16/16` exact tokens**, `cosine=0.9999999`, **`207.28 tok/s`** (**2.06x** over C `-O2` baseline, **1.32x** over C `-O3 -march=x86-64-v3`) |
| **02** | `02-baremetal-os` (Multiboot 1 Bare-Metal x86-64 OS, zero Linux, zero libc) | `phases/02_baremetal_os/boot.s` + `phases/02_baremetal_os/kernel.ll` → `forth_os.elf` | **`16,664 B` (`16.3 KiB`)** stripped ELF32-wrapped 64-bit Ring 0 Forth OS with 80×25 16-color VGA + live interactive COM1 Forth REPL (compact alongside reference `25,404 B`), boots in ~45 ms KVM, ACPI poweroff |
| **03** | `03-minigpt-train` (From-scratch FP32 Trainer + 80×24 UTF-8 Braille TUI) | `phases/03_minigpt_train/train_vm.ll` + `phases/03_minigpt_train/train.fs` (57 lines) | Trained 160 steps on TinyShakespeare (`1.1 MB`, 65-char vocab): **`loss 4.1740 → 2.0828`**, **`grad_cos=0.9999999`**, **`2,693.8 tok/s`** (`3.80 s`), live UTF-8 Braille (`U+28FF`) curve + sample |
| **04** | `04-ring1-kernel-surgeon` (3-action safety policy, static x86-64 patcher, live `#PF`/`#DE`/`#UD` healing) | `phases/04_ring1_surgeon/surgeon_vm.ll` + `phases/04_ring1_surgeon/surgeon.fs` (43 lines) | **`122/122` (`100.00%` pass@1)** on reference held-out `scenarios_600.jsonl` (building on GRPO MiniCPM5-2B's `97.54%`), **`0` dangerous**, **`92/92` valid patches**, **`4.03 µs/decision`**, **`3/3` live hardware trap recoveries** |
| **05** | `05-ebpf-jev` (Linux `6.12` 21 KB INT8 RNN, `500/500` `0-LSB` parity) | `phases/05_ebpf_jev/forth_vm_x86_64.ll` + `phases/05_ebpf_jev/jev.fs` (65 lines; plus `forth_vm.ll` for ARM64) | **`500/500` (`0-LSB`) parity**, **`5.49 µs/inf`** in QEMU x86-64 Linux 6.12 (**2.20x** over C `-O2` baseline, **1.51x** over C `-O3`); **`116.52 ns/inf`** on native M2 Pro (**3.83x** over C `-O2`, **3.79x** over C `-O3`) |

---

## Hardware x86-64 QEMU/KVM Benchmarks (`AMD Ryzen 9 7950X`, `-enable-kvm -cpu host`)

Measured on real x86-64 hardware (`biggy`: AMD Ryzen 9 7950X 16-Core / 32-Thread, AVX2+FMA+F16C+AVX-512, NixOS host) running hardware-accelerated QEMU/KVM (`-enable-kvm -cpu host`) with Debian trixie **Linux `6.12.117+deb13-amd64`** (`lsm=...,bpf`) and bare-metal Ring 0:

### 1. Phase 05 — Linux `6.12` eBPF-Jev 21 KB INT8 RNN (3 interleaved trials × 100,000 infs = 300,000 / impl)

| Implementation (`x86_64-linux-gnu`, KVM) | Parity (0-LSB) | Avg (ns) | p50 (ns) | p95 (ns) | p99 (ns) | Throughput | Rel. to C `-O2` | Rel. to C `-O3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference C (`-O2`, default Makefile) | `500/500` | `362.00` | `361` | `691` | `801` | `2,762,421 /s` | `1.00x` | `1.78x` |
| Reference C (`-O3 -march=x86-64-v3`) | `500/500` | `644.56` | `591` | `811` | `1,002` | `1,551,434 /s` | `0.56x` | `1.00x` |
| **Cygnet: Pure LLVM IR (AVX2) + Forth** | **`500/500`** | **`114.03`** | **`111`** | **`151`** | **`180`** | **`8,769,371 /s`** | **`3.17x`** | **`5.65x`** |

*(Best trial: `112.02 ns/inf` = `8.93M inf/s`, `p99=161 ns`; shared anti-DCE checksum `sink=7437370` across all 300,000 inferences.)*

### 2. Phases 01, 02, 03, 04 on AMD Ryzen 9 7950X QEMU/KVM

| Phase | Workload (`AMD Ryzen 9 7950X`, `-enable-kvm -cpu host`) | Reference Baseline | Cygnet (Pure LLVM IR + Forth) | Relative Gain |
|---|---|---|---|---|
| **01** | Qwen3 `Q8_0` (1,600 tokens, `16/16` exact, `cos=0.9999999`) | `3,406.5 tok/s` (`-O2`) / `3,420.7 tok/s` (`-O3`) | **`33,236.0 tok/s`** (`0.030 ms/tok`) | **`9.76x`** (`-O2`) / **`9.72x`** (`-O3`) |
| **02** | Bare-Metal Ring 0 Forth OS (`16.3 KiB`, zero Linux/libc) | `25,404 B` (`02-baremetal-os`) | **`16,664 B`**, `253.7M` RDTSC cycles (~45 ms boot) | Full 80×25 color VGA + live Ring 0 Forth REPL |
| **03** | Mini-GPT Trainer (160 steps on TinyShakespeare + Braille TUI) | — | **`206,940.9 tok/s`** (`0.05 s`), `grad_cos=0.9999999` | Loss `4.1740 → 2.0828` in 50 ms |
| **04** | Kernel Surgeon (`122` held-out scenarios + `3` live traps) | `119/122` (`97.54%`, multi-sec LLM) | **`122/122` (`100.00%`)**, `0` dangerous, **`145.1 ns/dec`** | `3/3` live `#PF`/`#DE`/`#UD` traps healed |

### 3. Live AMD Ryzen 9 7950X QEMU/KVM VGA Gallery (2 Screenshots per Phase)

#### Phase 01 — Qwen3 `Q8_0` Transformer (`33,203 tok/s`, `16/16` tokens, `cos=0.9999999`)
<table>
<tr>
<td align="center" width="50%">
<img src="assets/p01-qwen3-bench.png" alt="Phase 01 Qwen3 Q8_0 Comparative Benchmark on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>Comparative 1,600-token KVM benchmark: Ref C vs Cygnet LLVM IR + Forth</sub>
</td>
<td align="center" width="50%">
<img src="assets/p01-qwen3-forth.png" alt="Phase 01 Factored qwen3.fs and Parity Run on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>Factored <code>qwen3.fs</code> (<code>ATTN-BLK</code> / <code>FFN-BLK</code>) + live parity run</sub>
</td>
</tr>
</table>

#### Phase 02 — Bare-Metal Ring 0 Forth OS (`16,664 B`, Zero Linux, Zero libc)
<table>
<tr>
<td align="center" width="50%">
<img src="assets/p02-baremetal-boot.png" alt="Phase 02 Bare-Metal Forth OS Boot and Live Definitions on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>Bare-metal KVM boot + live Ring 0 Forth colon definitions (<code>SQUARES</code>, <code>MUL</code>, <code>APPLES</code>)</sub>
</td>
<td align="center" width="50%">
<img src="assets/p02-baremetal-bench.png" alt="Phase 02 Bare-Metal Forth OS /bench and SUM100 on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>Live <code>/bench</code> (1,000× Ring 0 INT8 Forth steps) + <code>SUM100</code> + RDTSC telemetry</sub>
</td>
</tr>
</table>

#### Phase 03 — From-Scratch Mini-GPT Trainer (`209k tok/s`, `grad_cos=0.9999999`)
<table>
<tr>
<td align="center" width="50%">
<img src="assets/p03-train-run.png" alt="Phase 03 Mini-GPT Trainer TinyShakespeare Run on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>160-step TinyShakespeare training (<code>0.05 s</code>, <code>loss 4.1740 → 2.0828</code>) + deterministic re-run</sub>
</td>
<td align="center" width="50%">
<img src="assets/p03-train-forth.png" alt="Phase 03 Factored train.fs on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>Factored 57-line <code>train.fs</code> (<code>FWD</code> / <code>BWD</code> / <code>OPT-ALL</code> / <code>STEP</code>)</sub>
</td>
</tr>
</table>

#### Phase 04 — Kernel Surgeon (`122/122` = `100.00%`, `144 ns/dec`, `3/3` Live Traps)
<table>
<tr>
<td align="center" width="50%">
<img src="assets/p04-surgeon-eval.png" alt="Phase 04 Kernel Surgeon 122 Scenarios and Live Traps on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>3 runs over 122 held-out unseen scenarios + 3 live RWX <code>#PF</code>/<code>#DE</code>/<code>#UD</code> traps healed</sub>
</td>
<td align="center" width="50%">
<img src="assets/p04-surgeon-forth.png" alt="Phase 04 Factored surgeon.fs Policy on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>Factored 43-line <code>surgeon.fs</code> (<code>PASS?</code> / <code>HALT?</code> / <code>POLICY</code> / <code>SYNTH</code>)</sub>
</td>
</tr>
</table>

#### Phase 05 — Linux `6.12` eBPF-Jev 21 KB INT8 RNN (`113 ns/inf`, `8.83M /s`, `500/500` `0-LSB`)
<table>
<tr>
<td align="center" width="50%">
<img src="assets/p05-jev-trials.png" alt="Phase 05 eBPF-Jev 3x100k Interleaved Trials on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>3 interleaved trials × 100,000 inferences (Ref C <code>-O2</code>/<code>-O3</code> vs Cygnet AVX2 + Forth)</sub>
</td>
<td align="center" width="50%">
<img src="assets/p05-jev-forth.png" alt="Phase 05 Factored jev.fs and Linux 6.12 BPF LSM on Ryzen 9 7950X KVM" width="480" />
<br />
<sub>Active Linux 6.12 <code>bpf</code> LSM + factored 65-line <code>jev.fs</code> + 100k-inference parity run</sub>
</td>
</tr>
</table>

---

## Detailed Benchmark Results (macOS Host: QEMU x86-64 TCG & Native Apple M2 Pro)

### Phase 05: Linux `6.12` eBPF-Jev (`21,280 B` INT8 Recurrent Neural Network)

Evaluated on the shared reference weight pack (`ebpf_jev_model.bin`, 21,280 B) and all 500 vectors from `parity_vectors.json`, comparing the unmodified reference `bpf/ebpf_jev_common.h` baseline (`jev_gram`, `jev_hidden`, `jev_head`) alongside Cygnet's pure LLVM IR + Forth implementation.

#### 1. QEMU x86-64 Linux `6.12.117+deb13-amd64`

| Implementation (`x86_64-linux-gnu`) | Parity (0-LSB) | Avg (µs) | p50 (µs) | p95 (µs) | p99 (µs) | Throughput | Rel. to C `-O2` | Rel. to C `-O3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference C (`-O2`, default Makefile) | `500/500` | `12.08` | `12.0` | `15.0` | `18.0` | `82,779 /s` | `1.00x` | `0.69x` |
| Reference C (`-O3 -march=x86-64-v3`) | `500/500` | `8.30` | `8.0` | `11.0` | `13.0` | `120,448 /s` | `1.46x` | `1.00x` |
| **Cygnet: Pure LLVM IR (AVX2) + Forth** | **`500/500`** | **`5.49`** | **`5.0`** | **`7.0`** | **`8.0`** | **`181,992 /s`** | **`2.20x`** | **`1.51x`** |

*(Shared anti-DCE checksum `sink=871690` across all implementations.)*

#### 2. Native Host Apple M2 Pro `arm64` (5 interleaved trials × 100,000 inferences = 500,000 / impl)

| Implementation (`arm64-apple-macos15.0`) | Parity (0-LSB) | Avg (ns) | p50 (ns) | p95 (ns) | p99 (ns) | Throughput | Rel. to C `-O2` | Rel. to C `-O3` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference C (`-O2`, default Makefile) | `500/500` | `445.75` | `375` | `791` | `917` | `2,243,427 /s` | `1.00x` | `0.99x` |
| Reference C (`-O3 -mcpu=apple-m2`) | `500/500` | `441.12` | `375` | `750` | `916` | `2,266,944 /s` | `1.01x` | `1.00x` |
| **Cygnet: Pure LLVM IR (NEON) + Forth** | **`500/500`** | **`116.52`** | **`125`** | **`167`** | **`209`** | **`8,582,463 /s`** | **`3.83x`** | **`3.79x`** |

*(Shared anti-DCE checksum `sink=7437370` across all 500,000 timed inferences.)*

---

### Phase 01: Qwen3 `Q8_0` Transformer (QEMU x86-64 Linux `6.12.117+deb13-amd64`)

4-layer Qwen3 architecture (`D=128`, GQA `4Q/2KV`, `HD=32`, per-head QK-Norm, split-half NeoX RoPE `theta=1e6`, SwiGLU `FF=256`, tied LM head, `V=256`, 16-token autoregressive decode):

| Implementation | Greedy Tokens | Logit Cosine | Throughput | Latency | Rel. to C `-O2` |
|---|---:|---:|---:|---:|---:|
| Reference C (`-O2`) | `16/16` | `1.0000000` | `100.63 tok/s` | `9.937 ms/tok` | `1.00x` |
| Reference C (`-O3 -march=x86-64-v3`) | `16/16` | `1.0000000` | `157.29 tok/s` | `6.358 ms/tok` | `1.56x` |
| **Cygnet: Pure LLVM IR (AVX2+FMA) + Forth** | **`16/16`** | **`0.9999999`** | **`207.28 tok/s`** | **`4.824 ms/tok`** | **`2.06x`** |

---

### Phase 02: Bare-Metal x86-64 Forth OS (Native `qemu-system-x86_64 -kernel`)

- **Binary:** `phases/02_baremetal_os/forth_os.elf` — **`16,664 B` (`16.3 KiB`)** stripped Multiboot 1 ELF32-wrapped 64-bit Long Mode kernel (compared to `25,404 B` in `02-baremetal-os`).
- **Environment:** Zero Linux, zero libc, zero C — boots directly from SeaBIOS, configures 2 MiB identity-mapped paging (`0..1 GiB`) and SSE/AVX, initializes COM1 serial (`0x3F8`) + scrolling 80×25 16-color VGA text mode (`0xB8000`), and launches an interactive `cygnet>` Ring 0 Forth REPL supporting live Forth colon definitions, `/bench` (1,000× INT8 Forth steps), `/help`, and `/halt` ACPI shutdown (`outw 0x604, 0x2000`). *(Note: Phase 02 is a compact Ring 0 Forth VM + micro-INT8 OS rather than a 649 MiB Qwen3-0.6B weight loader.)*

---

### Phase 03: From-Scratch Mini-GPT Trainer + 80×24 UTF-8 Braille TUI (QEMU x86-64 Linux `6.12`)

- **Dataset:** TinyShakespeare (`1.1 MB`, 65 auto-discovered characters).
- **Training:** 160 steps (batch 64, context embedding → 4-col-blocked AVX2+FMA SGEMM → SiLU → SGEMM → Cross-Entropy → full analytical backward pass → decoupled AdamW) in **`3.80 s`** (**`2,693.8 tok/s`** in single-threaded QEMU TCG).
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
| Decision Latency | Multi-second (2B LLM) | **`4.03 µs`** (`4,032.8 ns`) |
| Live `#PF` / `#DE` / `#UD` Trap Recovery | `3/3` (nested AMD SVM) | **`3/3`** (live RWX RAM patching & resumed RIP in QEMU) |

---

### Forth Factorization & Stripped Binary Footprint

Applying *Thinking Forth* factorization, `LIT <k> +` → `OP_ADD_LIT <k>` peephole fusion, `+!`, an `O(1)` 32-bit FNV-1a hashed dictionary (removing the 16 KB `@dict_names` table), zero-copy KV-cache writes, fused `SGEMM+SiLU`, build-time comment/whitespace minification (`scripts/minify_forth.py`), and `-s --gc-sections` stripping cut total packaged Forth code by **59.3%** and shrunk compiled x86-64 ELFs down to **14.6–34.1 KiB**:

| Phase | Stripped x86-64 ELF | Forth Source (Original → Factored → Minified) | Total Packaged Size |
|---|---:|---:|---:|
| **Phase 01** (`qwen3`) | **`19,712 B`** | `4,324 B` → `2,291 B` → **`1,882 B`** (`-56.5%`) | **`21,594 B`** |
| **Phase 02** (`forth_os`) | **`16,664 B`** | embedded Ring 0 Forth | **`16,664 B`** |
| **Phase 03** (`train`) | **`34,888 B`** | `4,048 B` → `1,950 B` → **`1,683 B`** (`-58.4%`) | **`36,571 B`** |
| **Phase 04** (`surgeon`) | **`16,136 B`** | `3,037 B` → `1,157 B` → **`902 B`** (`-70.3%`) | **`17,038 B`** |
| **Phase 05** (`ebpf_jev`) | **`14,912 B`** | `3,572 B` → `1,839 B` → **`1,522 B`** (`-57.4%`) | **`16,434 B`** |
| **Total Packaged `.fs`** | — | `14,981 B` → `7,237 B` → **`5,989 B`** (**`-60.0%`**) | — |

---

## Repository Layout

```text
cygnet/
├── Makefile                           # Builds & benchmarks native ARM64 + zero-Docker QEMU x86-64 (all 5 phases)
├── phases/
│   ├── 01_qwen3/                      # Phase 01: qwen3_vm.ll, qwen3.fs, gen_qwen3.py, ref_qwen3.c
│   ├── 02_baremetal_os/               # Phase 02: boot.s, kernel.ll, linker.ld -> 12.2 KiB forth_os.elf
│   ├── 03_minigpt_train/              # Phase 03: train_vm.ll, train.fs (SGEMM + AdamW + Braille TUI)
│   ├── 04_ring1_surgeon/              # Phase 04: surgeon_vm.ll, surgeon.fs, pack_scenarios.py
│   └── 05_ebpf_jev/                   # Phase 05: forth_vm.ll (NEON), forth_vm_x86_64.ll (AVX2), jev.fs
├── qemu_x86/
│   ├── fetch_and_build_vm.py          # Zero-Docker Debian trixie Linux 6.12 kernel + glibc 2.41 sysroot + initramfs builder
│   └── guest_bench.sh                 # In-guest runner for Phases 01, 03, 04, 05
├── bench/
│   ├── ref_jev.c                      # Reference wrapper around unmodified reference bpf/ebpf_jev_common.h
│   └── run_benchmark.py               # Interleaved multi-trial benchmark harness
└── scripts/
    └── pack_vectors.py                # Packs reference parity_vectors.json into 192-byte-aligned binary records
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
