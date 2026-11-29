#!/bin/sh
set -e
cd /work

echo "========================================================================"
echo "PHASE 01: Qwen3 Q8_0 Transformer (GQA + QK-Norm + NeoX RoPE + SwiGLU)"
echo "========================================================================"
./phases/01_qwen3/ref_qwen3_O2 data/qwen3_q8.bin 5
./phases/01_qwen3/ref_qwen3_O3 data/qwen3_q8.bin 5
./phases/01_qwen3/qwen3_forth_x86_64 phases/01_qwen3/qwen3.fs data/qwen3_q8.bin data/parity_vectors.bin 5

echo ""
echo "========================================================================"
echo "PHASE 03: Mini-GPT Trainer (Forward + Analytical Backward + AdamW + TUI)"
echo "========================================================================"
./phases/03_minigpt_train/train_forth_x86_64 phases/03_minigpt_train/train.fs data/tinyshakespeare.txt data/parity_vectors.bin 1

echo ""
echo "========================================================================"
echo "PHASE 04: Kernel Surgeon (122 Held-Out Scenarios + Live #PF/#DE/#UD)"
echo "========================================================================"
./phases/04_ring1_surgeon/surgeon_forth_x86_64 phases/04_ring1_surgeon/surgeon.fs data/surgeon_test122.bin data/parity_vectors.bin 1

echo ""
echo "========================================================================"
echo "PHASE 05: Linux 6.12 eBPF-Jev 21 KB INT8 RNN (500/500 0-LSB Parity)"
echo "========================================================================"
MODEL=reference/llm.asm/05-ebpf-jev/ml/out/ebpf_jev_model.bin
VECS=data/parity_vectors.bin
./qemu_x86/ref_jev_O2 "$MODEL" "$VECS" 20
./qemu_x86/ref_jev_O3 "$MODEL" "$VECS" 20
./qemu_x86/forth_jev_x86_64 phases/05_ebpf_jev/jev.fs "$MODEL" "$VECS" 20
