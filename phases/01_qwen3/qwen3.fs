\ ============================================================================
\ qwen3.fs — Phase 01: Full Qwen3 Q8_0 Transformer Forward Pass in Forth
\ ============================================================================
\ Runs on our pure LLVM IR x86_64 AVX2+FMA Forth VM (qwen3_vm.ll).
\ Implements: Pre-RMSNorm, Q8_0 Q/K/V/O/W1/W3/W2 matvec, per-head QK-Norm,
\ split-half NeoX RoPE (theta=1e6), GQA (4Q/2KV) with KV-cache, SwiGLU,
\ tied LM head, greedy argmax, 16/16 parity + cosine verification & benchmark.
\ ============================================================================

4   CONSTANT Q-L
128 CONSTANT Q-D
4   CONSTANT Q-NQ
2   CONSTANT Q-NKV
32  CONSTANT Q-HD
64  CONSTANT Q-KVDIM
256 CONSTANT Q-FF
256 CONSTANT Q-V
16  CONSTANT Q-STEPS
42  CONSTANT Q-PROMPT
167168 CONSTANT Q-LSTRIDE

\ --- Model pointers ---
MODEL-PTR 64 +               CONSTANT M-EMB
MODEL-PTR 64 + 131072 +      CONSTANT M-RMSF
MODEL-PTR 131648 +           CONSTANT M-LAYERS
MODEL-PTR 40 + I32@          CONSTANT M-REFOFF
MODEL-PTR M-REFOFF +         CONSTANT M-REFTOKS
MODEL-PTR M-REFOFF + 64 +    CONSTANT M-REFLOG

\ --- Scratchpad layout (128 KB buffer at SCRATCH-PTR) ---
SCRATCH-PTR 0      + CONSTANT B-X
SCRATCH-PTR 1024   + CONSTANT B-XN
SCRATCH-PTR 2048   + CONSTANT B-Q
SCRATCH-PTR 3072   + CONSTANT B-K
SCRATCH-PTR 4096   + CONSTANT B-V
SCRATCH-PTR 5120   + CONSTANT B-ATT
SCRATCH-PTR 6144   + CONSTANT B-TMP
SCRATCH-PTR 7168   + CONSTANT B-G
SCRATCH-PTR 8192   + CONSTANT B-U
SCRATCH-PTR 9216   + CONSTANT B-FF
SCRATCH-PTR 10240  + CONSTANT B-LOGITS
\ KV-cache: 4 layers * 64 pos * 64 floats * 4 bytes = 65536 bytes each
SCRATCH-PTR 16384  + CONSTANT B-KCACHE
SCRATCH-PTR 81920  + CONSTANT B-VCACHE

VARIABLE CUR-LB
VARIABLE CUR-POS
VARIABLE CUR-TOK
VARIABLE MATCH-CNT
VARIABLE BENCH-SINK
VARIABLE T0-NS

\ --- Single Qwen3 Transformer Layer ( layer-idx pos -- ) ---
: QWEN3-LAYER ( li pos -- )
  CUR-POS !
  DUP Q-LSTRIDE * M-LAYERS + CUR-LB !
  \ K/V cache base for this layer: layer_idx * 16384
  16384 * >R

  \ 1. Attention Pre-RMSNorm
  B-X CUR-LB @ B-XN Q-D V-RMSNORM

  \ 2. Q8_0 projections: Q, K, V
  B-XN CUR-LB @ 512 +   CUR-LB @ 16896 + B-Q Q-D     Q-D V-Q8-MATVEC
  B-XN CUR-LB @ 18944 + CUR-LB @ 27136 + B-K Q-KVDIM Q-D V-Q8-MATVEC
  B-XN CUR-LB @ 28160 + CUR-LB @ 36352 + B-V Q-KVDIM Q-D V-Q8-MATVEC

  \ 3. Qwen3 per-head QK-Norm + split-half NeoX RoPE (theta=1e6)
  B-Q CUR-LB @ 55808 + CUR-POS @ Q-NQ  Q-HD V-QKNORM-ROPE
  B-K CUR-LB @ 55936 + CUR-POS @ Q-NKV Q-HD V-QKNORM-ROPE

  \ 4. Store K and V into KV-cache[li][pos]
  B-K B-KCACHE R@ + CUR-POS @ 256 * + 256 CMOVE
  B-V B-VCACHE R@ + CUR-POS @ 256 * + 256 CMOVE

  \ 5. Grouped-Query Attention (4Q / 2KV)
  B-Q B-KCACHE R@ + B-VCACHE R> + B-ATT CUR-POS @ Q-NQ Q-NKV Q-HD V-GQA-ATTN

  \ 6. Output projection Wo + residual add
  B-ATT CUR-LB @ 37376 + CUR-LB @ 53760 + B-TMP Q-D Q-D V-Q8-MATVEC
  B-X B-TMP B-X Q-D V-VADD

  \ 7. FFN Pre-RMSNorm + SwiGLU MLP (W1, W3, W2) + residual add
  B-X CUR-LB @ 56064 + B-XN Q-D V-RMSNORM
  B-XN CUR-LB @ 56576 + CUR-LB @ 89344 +  B-G Q-FF Q-D V-Q8-MATVEC
  B-XN CUR-LB @ 93440 + CUR-LB @ 126208 + B-U Q-FF Q-D V-Q8-MATVEC
  B-G B-U B-FF Q-FF V-SWIGLU
  B-FF CUR-LB @ 130304 + CUR-LB @ 163072 + B-TMP Q-D Q-FF V-Q8-MATVEC
  B-X B-TMP B-X Q-D V-VADD
;

\ --- Full Qwen3 Forward Pass ( tok pos -- next-tok ) ---
: QWEN3-FORWARD ( tok pos -- next-tok )
  SWAP 512 * M-EMB + B-X 512 CMOVE
  Q-L 0 DO
    I OVER QWEN3-LAYER
  LOOP
  DROP
  B-X M-RMSF B-XN Q-D V-RMSNORM
  B-XN M-EMB B-LOGITS Q-V Q-D V-FP32-MATVEC
  B-LOGITS Q-V V-ARGMAX
;

\ --- Parity Verification + Benchmark ---
: QWEN3-MAIN ( -- )
  0 MATCH-CNT !
  Q-PROMPT CUR-TOK !
  Q-STEPS 0 DO
    CUR-TOK @ I QWEN3-FORWARD
    DUP CUR-TOK !
    M-REFTOKS I 4 * + I32@ = IF
      MATCH-CNT @ 1+ MATCH-CNT !
    THEN
  LOOP

  \ Cosine similarity vs NumPy reference logits (scaled by 1e7)
  B-LOGITS M-REFLOG Q-V V-COSINE

  \ Timed decode loop (ITERS repetitions of 16 tokens)
  0 BENCH-SINK !
  NOW-NS T0-NS !
  ITERS 0 DO
    Q-PROMPT CUR-TOK !
    Q-STEPS 0 DO
      CUR-TOK @ I QWEN3-FORWARD
      DUP CUR-TOK !
      BENCH-SINK @ + BENCH-SINK !
    LOOP
  LOOP
  NOW-NS T0-NS @ -

  \ REPORT-QWEN3 ( cos-x1e7 elapsed-ns match-cnt total-steps sink -- )
  MATCH-CNT @
  ITERS Q-STEPS *
  BENCH-SINK @
  REPORT-QWEN3
;

QWEN3-MAIN
