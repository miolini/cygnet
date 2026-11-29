\ ============================================================================
\ jev.fs — eBPF-Jev 21 KB Fixed-Point INT8 Recurrent Neural Network in Forth
\ ============================================================================
\ Runs on our pure LLVM IR (forth_vm.ll) Forth interpreter.
\ Implements:
\   - Exact SPEC_CONTRACT.md v1 binary weight layout & recurrent forward pass
\   - Multi-head decision gate (JEV-DECIDE)
\   - 500/500 bit-exact (0-LSB) parity verifier (VERIFY-ALL)
\   - Warmup + per-inference latency sampling + tight batch benchmark (BENCH-MAIN)
\ ============================================================================

\ --- Bind model weight pack pointers & shifts as Forth constants ---
MODEL-PTR 16    + CONSTANT M-EMB
MODEL-PTR 16400 + CONSTANT M-W1
MODEL-PTR 20496 + CONSTANT M-B1
MODEL-PTR 20752 + CONSTANT M-W2
MODEL-PTR 21008 + CONSTANT M-B2
MODEL-PTR 21024 + CONSTANT M-LUT
MODEL-PTR 8  + C@ CONSTANT M-SHIFT1
MODEL-PTR 9  + C@ CONSTANT M-SHIFT2
MODEL-PTR 10 + C@ CONSTANT M-THRESH
MODEL-PTR 11 + C@ CONSTANT M-MAXUNC
MODEL-PTR 12 + C@ CONSTANT M-EMBSH

\ --- Bind scratchpad pointers ---
SCRATCH-PTR 0   + CONSTANT S-IN
SCRATCH-PTR 16  + CONSTANT S-EMB
SCRATCH-PTR 32  + CONSTANT S-H
SCRATCH-PTR 64  + CONSTANT S-HIDDEN
SCRATCH-PTR 128 + CONSTANT S-SCORES

192 CONSTANT VEC-STRIDE

\ --- Core recurrent inference pass (SPEC_CONTRACT.md Section 2) ---
: JEV-INFER ( vec-ptr -- )
  DUP 68 + S-IN 16 CMOVE
  DUP 100 + S-H 32 CMOVE
  M-EMB M-EMBSH S-EMB V-GRAM-POOL
  S-IN M-W1 M-B1 M-SHIFT1 S-HIDDEN V-LAYER1-64
  S-HIDDEN M-W2 M-B2 M-SHIFT2 M-LUT S-SCORES V-LAYER2-4
;

\ --- Calibrated multi-head deny gate: ( -- deny? ) ---
\ Returns 1 if exfil_risk >= thresh_deny AND uncertainty <= max_uncertainty
: JEV-DECIDE ( -- action )
  S-SCORES C@ M-THRESH < 0=
  S-SCORES 3 + C@ M-MAXUNC > 0=
  AND
  IF 1 ELSE 0 THEN
;

\ --- Bit-exact (0-LSB) parity check on a single vector ---
: VERIFY-ONE ( vec-ptr -- ok )
  DUP JEV-INFER
  DUP 68 + S-IN 32 MEMCMP 0=
  OVER 132 + S-HIDDEN 32 MEMCMP 0= AND
  SWAP 168 + S-SCORES 4 MEMCMP 0= AND
  IF 1 ELSE 0 THEN
;

\ --- Verify all 500 vectors ---
VARIABLE PARITY-OK
: VERIFY-ALL ( -- count )
  0 PARITY-OK !
  VEC-COUNT 0 DO
    VECS-PTR I VEC-STRIDE * + VERIFY-ONE
    PARITY-OK @ + PARITY-OK !
  LOOP
  PARITY-OK @
;

\ --- Anti-DCE checksum matching ref_jev.c ---
VARIABLE BENCH-SINK
VARIABLE SAMPLE-IDX
VARIABLE T-START
VARIABLE T-BATCH-NS

: ACCUM-SINK ( -- )
  S-SCORES C@ S-HIDDEN I8@ XOR
  BENCH-SINK @ + BENCH-SINK !
;

\ --- Warmup (10 passes over all 500 vectors = 5,000 inferences) ---
: WARMUP ( -- )
  10 0 DO
    VEC-COUNT 0 DO
      VECS-PTR I VEC-STRIDE * + JEV-INFER
      S-SCORES C@ BENCH-SINK @ + BENCH-SINK !
    LOOP
  LOOP
;

\ --- Per-inference latency sampling ---
: SAMPLE-LOOP ( -- )
  0 SAMPLE-IDX !
  ITERS 0 DO
    VEC-COUNT 0 DO
      NOW-NS
      VECS-PTR I VEC-STRIDE * + JEV-INFER
      NOW-NS SWAP -
      SAMPLES-PTR SAMPLE-IDX @ 3 LSHIFT + !
      SAMPLE-IDX @ 1+ SAMPLE-IDX !
      ACCUM-SINK
    LOOP
  LOOP
;

\ --- Tight batch timing (zero per-call clock overhead) ---
: BATCH-LOOP ( -- elapsed-ns )
  NOW-NS T-START !
  ITERS 0 DO
    VEC-COUNT 0 DO
      VECS-PTR I VEC-STRIDE * + JEV-INFER
      ACCUM-SINK
    LOOP
  LOOP
  NOW-NS T-START @ -
;

\ --- Main benchmark entrypoint ---
: BENCH-MAIN ( -- )
  0 BENCH-SINK !
  VERIFY-ALL
  WARMUP
  SAMPLE-LOOP
  BATCH-LOOP T-BATCH-NS !
  \ REPORT-BENCH ( parity-ok total-vecs total-infs batch-ns sink -- )
  VEC-COUNT
  ITERS VEC-COUNT *
  T-BATCH-NS @
  BENCH-SINK @
  REPORT-BENCH
;

BENCH-MAIN
