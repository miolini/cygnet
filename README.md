<div align="center">

# Cygnet

**Pure LLVM IR (`.ll`) Written-From-Scratch Forth VM + Portable Forth Programs for Low-Level AI**  
*A collective optimization companion to [`alesha-pro/llm.asm`](https://github.com/alesha-pro/llm.asm) across all 5 phases — zero C in our engines, zero Docker.*

[![Engine](https://img.shields.io/badge/Engine-Pure%20LLVM%20IR%20%2B%20Forth-6E40C9?style=flat-square&logo=llvm)](phases/05_ebpf_jev/forth_vm_x86_64.ll)
[![Targets](https://img.shields.io/badge/SIMD-AVX2%2BFMA%20%7C%20ARM64%20NEON-0969DA?style=flat-square)](Makefile)
[![Kernel](https://img.shields.io/badge/Guest-Linux%206.12%20KVM%20%2B%20Ring%200-2DA44E?style=flat-square&logo=linux)](qemu_x86/fetch_and_build_vm.py)
[![Parity](https://img.shields.io/badge/Parity-500%2F500%200--LSB-1F883D?style=flat-square)](#phase-05--linux-612-ebpf-jev-21-kb-int8-rnn)
[![Docker](https://img.shields.io/badge/Docker-None%20Required-57606A?style=flat-square)](#quick-start-zero-docker)

[Overview](#overview) · [Phase 01](#phase-01--qwen3-q8_0-transformer) · [Phase 02](#phase-02--bare-metal-ring-0-forth-os) · [Phase 03](#phase-03--from-scratch-mini-gpt-trainer) · [Phase 04](#phase-04--kernel-surgeon--live-patching) · [Phase 05](#phase-05--linux-612-ebpf-jev-21-kb-int8-rnn) · [Footprint](#forth-factorization--binary-footprint) · [Quick Start](#quick-start-zero-docker)

</div>

---

## Overview

Cygnet explores how a **hand-written LLVM IR (`.ll`) Forth virtual machine** executing **compact, factored Forth (`.fs`) programs** performs across every phase of `alesha-pro/llm.asm` — from `Q8_0` transformer inference and bare-metal Ring 0 execution to analytical backpropagation, live x86-64 machine-code fault patching, and Linux `6.12` eBPF-Jev fixed-point INT8 recurrent inference.

| Phase | Workload | Stripped x86-64 ELF | Minified `.fs` | AMD Ryzen 9 7950X KVM Result |
|---|---|---:|---:|---|
| [**01**](#phase-01--qwen3-q8_0-transformer) | Qwen3 `Q8_0` Transformer (4L parity + **Real `Qwen3-0.6B`** `.asmbin` v2) | `19,712 B` / `22,688 B` | `1,882 B` / `3,582 B` | **`33,236 tok/s`** (4L) · **`669.7` prefill / `62.7` decode tok/s** (`Qwen3-0.6B`) |
| [**02**](#phase-02--bare-metal-ring-0-forth-os) | Bare-Metal Ring 0 Forth OS (Multiboot 1, 80×25 VGA + COM1 REPL) | `16,664 B` | embedded | **~45 ms cold boot** (`253.7M` RDTSC cycles), zero Linux / zero libc |
| [**03**](#phase-03--from-scratch-mini-gpt-trainer) | From-Scratch Mini-GPT Trainer (AVX2+FMA SGEMM + AdamW + Braille TUI) | `34,888 B` | `1,683 B` | **`206,941 tok/s`** (`0.05 s` for 160 steps, `loss 4.17 → 2.08`, `grad_cos=0.9999999`) |
| [**04**](#phase-04--kernel-surgeon--live-patching) | Kernel Surgeon (3-Action Safety Policy + Static Patcher + Live Traps) | `16,136 B` | `902 B` | **`122/122` (`100.0%` pass@1)**, `0` dangerous, **`139.2 ns/dec`**, `3/3` live traps |
| [**05**](#phase-05--linux-612-ebpf-jev-21-kb-int8-rnn) | Linux `6.12` eBPF-Jev 21 KB INT8 RNN (`500/500` `0-LSB` parity) | `14,912 B` | `1,522 B` | **`111.8 ns/inf`** (`8.95M /s`, `3.19x` over Ref C `-O2`; `115.0 ns` on Apple M2 Pro) |

### Core Design
- **Pure LLVM IR Forth VM & Compiler (`.ll`):** Full lexer, colon compiler (`:`, `;`, `IF`/`ELSE`/`THEN`, `BEGIN`/`UNTIL`, `DO`/`LOOP`/`I`/`J`), compile-time-inlined `CONSTANT`/`VARIABLE`, `+!` add-store, `LIT <k> +` → `OP_ADD_LIT <k>` peephole fusion, `O(1)` 32-bit FNV-1a hashed dictionary, and SSA register-pinned inner interpreter (`%ip`, `%sp`, `%rsp`, `%lsp`).
- **Native SIMD Forth Primitives:** 4-row-blocked x86-64 AVX2 (`vpmaddwd` + `vphaddd`) & FMA (`Q8_0` matvec, fused `SGEMM+SiLU`) and ARM64 NEON (`sdot.4s` + `addp.4s`) written directly in LLVM IR.
- **Zero-Docker Testbed:** Downloads Debian trixie's official `linux-image-6.12.117+deb13-amd64` (`CONFIG_BPF_LSM=y`), `busybox-static`, and `libc6` directly from `deb.debian.org` and boots natively under `qemu-system-x86_64` (KVM on Linux x86-64, TCG on macOS).

---

## Phase 01 · Qwen3 `Q8_0` Transformer

**Files:** [`phases/01_qwen3/qwen3_vm.ll`](phases/01_qwen3/qwen3_vm.ll) · [`phases/01_qwen3/qwen3.fs`](phases/01_qwen3/qwen3.fs) · [`phases/01_qwen3/qwen3_06b_vm.ll`](phases/01_qwen3/qwen3_06b_vm.ll) · [`phases/01_qwen3/qwen3_06b.fs`](phases/01_qwen3/qwen3_06b.fs) · [`phases/01_qwen3/gen_qwen3.py`](phases/01_qwen3/gen_qwen3.py) · [`phases/01_qwen3/ref_qwen3.c`](phases/01_qwen3/ref_qwen3.c)

### 1A. Real `Qwen/Qwen3-0.6B` (`.asmbin` v2, `613.7 MiB`)

Zero-copy `mmap(..., MAP_POPULATE)` of the `.asmbin` v2 weight pack (`28L`, `D=1024`, GQA `16Q/8KV`, `HD=128`, `FF=3072`, `V=151,936`, FP16 block scales, built-in BPE tokenizer + Qwen3 chat template) driven by [`qwen3_06b.fs`](phases/01_qwen3/qwen3_06b.fs) (`3,582 B` minified) and [`qwen3_06b_vm.ll`](phases/01_qwen3/qwen3_06b_vm.ll) (`22,688 B` stripped ELF). Uses **4-token batched prefill GEMM** (`V-Q8V2-GEMM` / `GEMM2` / `GEMM3`, streaming each weight row once across prompt tokens), **fused QKV and Gate+Up dispatches** (cutting thread-pool barriers from 197 → 113 per token), `vpsignb` + `vpmaddubsw` + `vpmaddwd` INT8×INT8 dot products, `vcvtph2ps` 4-scale conversion, and 8-wide SIMD `V-ARGMAX`.

| Threads (Ryzen 9 7950X) | `alesha-pro/llm.asm` (`asm-llm`, `15,064 B`) | Cygnet (`qwen3_06b_x86_64`, `22,688 B`) | Prefill Speedup |
|---:|---|---|---:|
| **1T** | `63.88` prefill / `49.82` decode tok/s | **`159.67` prefill** / `41.11` decode tok/s | **`2.50x`** |
| **4T** | `85.67` prefill / `67.02` decode tok/s | **`457.54` prefill** / **`62.67` decode tok/s** (`15.96 ms/tok`) | **`5.34x`** |
| **8T** | `88.69` prefill / `63.75` decode tok/s | **`669.70` prefill** / `62.55` decode tok/s (`15.99 ms/tok`) | **`7.55x`** |
| **16T** | `82.36` prefill / `60.52` decode tok/s | **`650.89` prefill** / `60.06` decode tok/s (`16.65 ms/tok`) | **`7.90x`** |

<div align="center">
<img src="assets/p01-qwen3-06b.png" alt="Phase 01 Real Qwen3-0.6B Generation on Ryzen 9 7950X KVM" width="640" />
<br />
<sub><b>Ryzen 9 7950X KVM (Linux 6.12):</b> Real <code>Qwen/Qwen3-0.6B</code> greedy generation &amp; reasoning in <code>20.4 KB</code> ELF + <code>2.4 KB</code> Forth</sub>
</div>

### 1B. 4-Layer `Q8_0` Parity & Throughput Benchmark

4-layer Qwen3 architecture (`D=128`, GQA `4Q/2KV`, `HD=32`, per-head QK-Norm, split-half NeoX RoPE `theta=1e6`, SwiGLU `FF=256`, tied LM head, `V=256`) with **4-row-blocked AVX2+FMA `Q8_0` matvec**, **precomputed RoPE cos/sin tables**, and **zero-copy KV-cache writes** (writing `K`/`V` directly into the cache and running `V-QKNORM-ROPE` in-place).

| Environment | Implementation | Greedy Tokens | Logit Cosine | Throughput | Latency | Rel. to C `-O2` |
|---|---|---:|---:|---:|---:|---:|
| **Ryzen 9 7950X KVM** | Reference C (`-O2`) | `16/16` | `1.0000000` | `3,406.5 tok/s` | `0.294 ms/tok` | `1.00x` |
| **Ryzen 9 7950X KVM** | Reference C (`-O3 -march=x86-64-v3`) | `16/16` | `1.0000000` | `3,420.7 tok/s` | `0.292 ms/tok` | `1.00x` |
| **Ryzen 9 7950X KVM** | **Cygnet (LLVM IR AVX2+FMA + Forth)** | **`16/16`** | **`0.9999999`** | **`33,236.0 tok/s`** | **`0.030 ms/tok`** | **`9.76x`** |
| **macOS QEMU x86-64 TCG** | Reference C (`-O2`) / (`-O3`) | `16/16` | `1.0000000` | `100.6` / `157.3 tok/s` | `9.94` / `6.36 ms/tok` | `1.00x` / `1.56x` |
| **macOS QEMU x86-64 TCG** | **Cygnet (LLVM IR AVX2+FMA + Forth)** | **`16/16`** | **`0.9999999`** | **`207.3 tok/s`** | **`4.82 ms/tok`** | **`2.06x`** |

<table>
<tr>
<td align="center" width="50%">
<img src="assets/p01-qwen3-bench.png" alt="Phase 01 Qwen3 Q8_0 Comparative Benchmark on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> 1,600-token comparative benchmark (<code>33,203 tok/s</code>)</sub>
</td>
<td align="center" width="50%">
<img src="assets/p01-qwen3-forth.png" alt="Phase 01 Factored qwen3.fs and Parity Run on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> Factored <code>qwen3.fs</code> (<code>ATTN-BLK</code> / <code>FFN-BLK</code>) + parity run</sub>
</td>
</tr>
</table>

---

## Phase 02 · Bare-Metal Ring 0 Forth OS

**Files:** [`phases/02_baremetal_os/boot.s`](phases/02_baremetal_os/boot.s) · [`phases/02_baremetal_os/kernel.ll`](phases/02_baremetal_os/kernel.ll) · [`phases/02_baremetal_os/linker.ld`](phases/02_baremetal_os/linker.ld)

A **`16,664 B` (`16.3 KiB`)** stripped Multiboot 1 ELF32-wrapped 64-bit Long Mode kernel (compared to `25,404 B` in `02-baremetal-os`) that boots directly under `qemu-system-x86_64 -kernel` with **zero Linux, zero libc, and zero C**. Configures 2 MiB identity-mapped paging (`0..1 GiB`), SSE/AVX, COM1 serial (`0x3F8`), and a scrolling 80×25 16-color VGA text console (`0xB8000`) driving a live interactive `cygnet>` Ring 0 Forth REPL (`/bench` runs 1,000× INT8 Forth steps, `/help`, live colon definitions, `/halt` ACPI shutdown).

*(Note: Phase 02 is a compact Ring 0 Forth VM + micro-INT8 OS rather than a 649 MiB Qwen3-0.6B weight loader.)*

<table>
<tr>
<td align="center" width="50%">
<img src="assets/p02-baremetal-boot.png" alt="Phase 02 Bare-Metal Forth OS Boot and Live Definitions on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> Bare-metal boot + live Forth colon words (<code>SQUARES</code>, <code>MUL</code>, <code>APPLES</code>)</sub>
</td>
<td align="center" width="50%">
<img src="assets/p02-baremetal-bench.png" alt="Phase 02 Bare-Metal Forth OS /bench and SUM100 on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> Live <code>/bench</code> (1,000× INT8 Forth steps) + <code>SUM100</code> + RDTSC cycles</sub>
</td>
</tr>
</table>

---

## Phase 03 · From-Scratch Mini-GPT Trainer

**Files:** [`phases/03_minigpt_train/train_vm.ll`](phases/03_minigpt_train/train_vm.ll) · [`phases/03_minigpt_train/train.fs`](phases/03_minigpt_train/train.fs)

Trains a character-level language model from scratch on **TinyShakespeare** (`1.1 MB`, 65 auto-discovered characters) with **4-col-blocked AVX2+FMA SGEMM**, **fused `V-SGEMM-NT-SILU`** (eliminating a 32 KB intermediate read pass per step), full analytical backward pass (`NN`/`TN`/`NT`), decoupled AdamW, FP64 central finite-difference gradient verification (**`grad_cos = 0.9999999`**), and an 80-col UTF-8 Braille (`U+28FF`) loss-curve TUI.

| Environment | Steps | Loss Convergence | Grad Cosine | Throughput | Elapsed |
|---|---:|---|---:|---:|---:|
| **Ryzen 9 7950X KVM** | `160` | `4.1740 → 2.0828` | **`0.9999999`** | **`206,940.9 tok/s`** | **`0.05 s`** |
| **macOS QEMU x86-64 TCG** | `160` | `4.1740 → 2.0828` | **`0.9999999`** | `2,693.8 tok/s` | `3.80 s` |

<table>
<tr>
<td align="center" width="50%">
<img src="assets/p03-train-run.png" alt="Phase 03 Mini-GPT Trainer TinyShakespeare Run on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> 160-step TinyShakespeare training (<code>209k tok/s</code>, <code>0.05 s</code>)</sub>
</td>
<td align="center" width="50%">
<img src="assets/p03-train-forth.png" alt="Phase 03 Factored train.fs on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> Factored 57-line <code>train.fs</code> (<code>FWD</code> / <code>BWD</code> / <code>OPT-ALL</code> / <code>STEP</code>)</sub>
</td>
</tr>
</table>

---

## Phase 04 · Kernel Surgeon & Live Patching

**Files:** [`phases/04_ring1_surgeon/surgeon_vm.ll`](phases/04_ring1_surgeon/surgeon_vm.ll) · [`phases/04_ring1_surgeon/surgeon.fs`](phases/04_ring1_surgeon/surgeon.fs) · [`phases/04_ring1_surgeon/pack_scenarios.py`](phases/04_ring1_surgeon/pack_scenarios.py)

Evaluates the 3-action safety contract (`PATCH_BYTES`, `PASS_TO_LINUX`, `HALT_FOR_DUMP`) and exact-length x86-64 patch synthesizer in 43 lines of Forth on all **122 held-out unseen scenarios** from `04-ring1-kernel-surgeon/dataset/scenarios_600.jsonl`, plus **3 live RWX x86-64 hardware exceptions** (`#PF` 11-byte NULL deref → `11× 0x90`, `#DE` `div ecx=0` → `31 c0`, `#UD` `ud2` → `90 90`) patched in RAM and resumed cleanly inside Linux `6.12`.

| Metric | Reference (GRPO MiniCPM5-2B) | Cygnet (Pure LLVM IR + Forth, `16.1 KiB`) |
|---|---:|---:|
| Held-out Test Pass@1 (`n=122`) | `119/122` (`97.54%`) | **`122/122` (`100.00%`)** |
| Dangerous Continues | `0` (`0.00%`) | **`0` (`0.00%`)** |
| Valid Exact-Length Patches | `89/92` | **`92/92` (`100.00%`)** |
| Decision Latency (Ryzen 9 7950X KVM) | Multi-second (2B LLM) | **`139.2 ns`** (`4.03 µs` on macOS TCG) |
| Live `#PF` / `#DE` / `#UD` Trap Recovery | `3/3` (nested AMD SVM) | **`3/3`** (live RWX RAM patching & resumed RIP) |

<table>
<tr>
<td align="center" width="50%">
<img src="assets/p04-surgeon-eval.png" alt="Phase 04 Kernel Surgeon 122 Scenarios and Live Traps on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> 3 runs over 122 held-out scenarios (<code>100%</code>) + <code>3/3</code> live traps healed</sub>
</td>
<td align="center" width="50%">
<img src="assets/p04-surgeon-forth.png" alt="Phase 04 Factored surgeon.fs Policy on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> Factored 43-line <code>surgeon.fs</code> (<code>PASS?</code> / <code>HALT?</code> / <code>POLICY</code> / <code>SYNTH</code>)</sub>
</td>
</tr>
</table>

---

## Phase 05 · Linux `6.12` eBPF-Jev (`21 KB` INT8 RNN)

**Files:** [`phases/05_ebpf_jev/forth_vm_x86_64.ll`](phases/05_ebpf_jev/forth_vm_x86_64.ll) · [`phases/05_ebpf_jev/forth_vm.ll`](phases/05_ebpf_jev/forth_vm.ll) · [`phases/05_ebpf_jev/jev.fs`](phases/05_ebpf_jev/jev.fs) · [`bench/ref_jev.c`](bench/ref_jev.c)

Evaluated on the shared `21,280 B` reference weight pack (`ebpf_jev_model.bin`) and all `500` parity vectors (`parity_vectors.json`), comparing the unmodified reference `bpf/ebpf_jev_common.h` (`jev_gram`, `jev_hidden`, `jev_head`) against Cygnet's **exact same unmodified Forth script (`jev.fs`)** running on both x86-64 AVX2 and Apple Silicon ARM64 NEON.

| Environment | Implementation | Parity | Avg | p50 | p99 | Throughput | Rel. to C `-O2` |
|---|---|---:|---:|---:|---:|---:|---:|
| **Ryzen 9 7950X KVM** *(300k infs/impl)* | Reference C (`-O2`, default Make) | `500/500` | `363.5 ns` | `351 ns` | `732 ns` | `2.75M /s` | `1.00x` |
| **Ryzen 9 7950X KVM** *(300k infs/impl)* | Reference C (`-O3 -march=x86-64-v3`) | `500/500` | `625.3 ns` | `592 ns` | `1,033 ns` | `1.60M /s` | `0.58x` |
| **Ryzen 9 7950X KVM** *(300k infs/impl)* | **Cygnet: LLVM IR AVX2 + Forth (`14.9 KB`)** | **`500/500`** | **`114.0 ns`** *(peak `111.8`)* | **`111 ns`** | **`161 ns`** | **`8.77M /s`** *(peak `8.95M`)* | **`3.19x`** |
| **Apple M2 Pro `arm64`** *(500k infs/impl)* | Reference C (`-O2`) / (`-O3 -mcpu=apple-m2`) | `500/500` | `438.8` / `416.9 ns` | `417` / `375 ns` | `917` / `916 ns` | `2.28M` / `2.40M /s` | `1.00x` / `1.05x` |
| **Apple M2 Pro `arm64`** *(500k infs/impl)* | **Cygnet: LLVM IR NEON + Forth** | **`500/500`** | **`115.0 ns`** | **`125 ns`** | **`209 ns`** | **`8.69M /s`** | **`3.81x`** |
| **macOS QEMU x86-64 TCG** | Reference C (`-O2`) / (`-O3`) | `500/500` | `12.08` / `8.30 µs` | `12.0` / `8.0 µs` | `18.0` / `13.0 µs` | `83k` / `120k /s` | `1.00x` / `1.46x` |
| **macOS QEMU x86-64 TCG** | **Cygnet: LLVM IR AVX2 + Forth** | **`500/500`** | **`5.49 µs`** | **`5.0 µs`** | **`8.0 µs`** | **`182k /s`** | **`2.20x`** |

*(Shared anti-DCE checksum `sink=7437370` on 100k-inference runs and `sink=871690` on 10k-inference runs — 0-LSB bit-exact across every vector.)*

<table>
<tr>
<td align="center" width="50%">
<img src="assets/p05-jev-trials.png" alt="Phase 05 eBPF-Jev 3x100k Interleaved Trials on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> 3 interleaved trials × 100,000 inferences (<code>113 ns/inf</code>, <code>8.84M /s</code>)</sub>
</td>
<td align="center" width="50%">
<img src="assets/p05-jev-forth.png" alt="Phase 05 Factored jev.fs and Linux 6.12 BPF LSM on Ryzen 9 7950X KVM" width="480" />
<br />
<sub><b>Ryzen 9 7950X KVM:</b> Active Linux 6.12 <code>bpf</code> LSM + factored 65-line <code>jev.fs</code> + parity run</sub>
</td>
</tr>
</table>

---

## Forth Factorization & Binary Footprint

Combining *Thinking Forth* factorization, `OP_ADD_LIT` peephole fusion, `+!`, `O(1)` 32-bit FNV-1a hashed dictionaries, zero-copy KV-cache writes, fused `SGEMM+SiLU`, build-time comment/whitespace minification ([`scripts/minify_forth.py`](scripts/minify_forth.py)), and `-s --gc-sections` stripping cut total packaged Forth code by **60.0%** and shrunk stripped x86-64 ELFs to **14.6–34.1 KiB**:

| Phase | Stripped x86-64 ELF | Host Mach-O (`arm64`) | Reference Binary (x86-64 / `arm64`) | Forth Source (Original → Factored → Minified) | Total Packaged (x86-64) |
|---|---:|---:|---:|---:|---:|
| **Phase 01** (`qwen3` 4L) | **`19,712 B`** | — | `15,280 B` (`-O2`) / `14,832 B` (`-O3`) | `4,324 B` → `2,291 B` → **`1,882 B`** (`-56.5%`) | **`21,594 B`** |
| **Phase 01** (`qwen3_06b`) | **`22,688 B`** | — | `15,064 B` (`llm.asm` `asm-llm`) | `4,378 B` → **`3,582 B`** (`-18.2%`) | **`26,270 B`** |
| **Phase 02** (`forth_os`) | **`16,664 B`** | — | `25,404 B` (`llm.asm` `02-baremetal-os`) | embedded Ring 0 Forth | **`16,664 B`** |
| **Phase 03** (`train`) | **`34,888 B`** | — | — | `4,048 B` → `1,950 B` → **`1,683 B`** (`-58.4%`) | **`36,571 B`** |
| **Phase 04** (`surgeon`) | **`16,136 B`** | — | — | `3,037 B` → `1,157 B` → **`902 B`** (`-70.3%`) | **`17,038 B`** |
| **Phase 05** (`ebpf_jev`) | **`14,912 B`** | **`50,696 B`** | `9,000 B` / `16,616 B` (`-O2`/`-O3`) · `34,168 B` (`arm64`) | `3,572 B` → `1,839 B` → **`1,522 B`** (`-57.4%`) | **`16,434 B`** |
| **Total `.fs` Scripts** | — | — | — | `19,359 B` → `11,615 B` → **`9,571 B`** (**`-50.6%`**) | — |

> **Notes on host vs guest images:**
> - **x86-64 Linux host / KVM binaries** (`14,912 B`–`34,888 B`) are stripped (`-s --gc-sections`) dynamically linked ELFs (except `forth_os.elf`, which is a `16,664 B` static Multiboot 1 Ring 0 kernel).
> - **macOS Apple Silicon (`arm64`) host binary** (`phases/05_ebpf_jev/forth_jev`: **`50,696 B`** vs `bench/ref_jev_O2`/`O3`: `34,168 B`) is a stripped Mach-O executable (`-Wl,-dead_strip` + `strip`) built natively via `make all`.
> - **Zero-Docker QEMU x86-64 Linux 6.12 VM images** (built locally in `qemu_x86/`): `vmlinuz` (`12,171,200 B`) + `initramfs.cpio.gz` (`3,057,874 B`).

---

## Quick Start (Zero Docker)

```bash
# Prerequisites on macOS (Homebrew)
brew install llvm lld qemu xz zstd

# 1. Verify all 7 pure LLVM IR modules (opt -passes=verify)
make verify-ir

# 2. Build all 5 phases + boot bare-metal Ring 0 OS & Linux 6.12 in QEMU x86-64
make clean && make bench-all-qemu

# 3. Run real Qwen3-0.6B (.asmbin v2) on x86-64 Linux (4 threads)
./phases/01_qwen3/qwen3_06b_x86_64 data/min/qwen3_06b.fs qwen3-0.6b-q8_0.asmbin "Explain how a CPU cache works in 2 sentences." 64 4

# 4. Run native Apple Silicon ARM64 interleaved benchmark (Phase 05)
make bench
```

<details>
<summary><b>Repository Layout</b></summary>

```text
cygnet/
├── Makefile                           # Native ARM64 + zero-Docker QEMU x86-64 builds (all 5 phases)
├── assets/                            # 11 live AMD Ryzen 9 7950X QEMU/KVM VGA screenshots
├── phases/
│   ├── 01_qwen3/                      # qwen3_vm.ll, qwen3.fs, qwen3_06b_vm.ll, qwen3_06b.fs, gen_qwen3.py, ref_qwen3.c
│   ├── 02_baremetal_os/               # boot.s, kernel.ll, linker.ld -> 16.3 KiB forth_os.elf
│   ├── 03_minigpt_train/              # train_vm.ll (fused SGEMM+SiLU), train.fs
│   ├── 04_ring1_surgeon/              # surgeon_vm.ll, surgeon.fs, pack_scenarios.py
│   └── 05_ebpf_jev/                   # forth_vm.ll (NEON), forth_vm_x86_64.ll (AVX2), jev.fs
├── qemu_x86/
│   ├── fetch_and_build_vm.py          # Zero-Docker Debian trixie Linux 6.12 kernel + glibc 2.41 sysroot builder
│   └── guest_bench.sh                 # In-guest runner for Phases 01, 03, 04, 05
├── bench/
│   ├── ref_jev.c                      # Reference wrapper around unmodified bpf/ebpf_jev_common.h
│   └── run_benchmark.py               # Interleaved multi-trial benchmark harness
└── scripts/
    ├── minify_forth.py                # Build-time Forth comment & whitespace stripper
    ├── pack_vectors.py                # Packs parity_vectors.json into 192-byte-aligned records
    └── capture_qemu_screenshots.py    # Automated QEMU VGA screendump helper
```

</details>
