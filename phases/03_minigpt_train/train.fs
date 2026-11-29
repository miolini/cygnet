\ ============================================================================
\ train.fs — Phase 03: From-Scratch Mini-GPT Training + Braille TUI in Forth
\ ============================================================================
\ Runs on our pure LLVM IR x86_64 AVX2+FMA Forth VM (train_vm.ll).
\ Orchestrates:
\   - Vocabulary discovery & deterministic weight initialization
\   - Forward pass: Context Emb -> SGEMM W1 -> SiLU -> SGEMM W2 -> Cross-Entropy
\   - Full analytical backward pass: dW2, dA1, dZ1 (SiLU'), dW1, dX, dEMB
\   - Decoupled AdamW optimizer updates on EMB, W1, W2
\   - Numerical vs analytical gradient cosine verification
\   - UTF-8 Braille loss-curve TUI + Shakespeare text sampling
\ ============================================================================

65  CONSTANT T-V
32  CONSTANT T-E
128 CONSTANT T-DIN
128 CONSTANT T-H
64  CONSTANT T-B
160 CONSTANT T-STEPS

\ Memory layout inside 4 MiB SCRATCH-PTR workspace:
\ Params (FP32):
SCRATCH-PTR 0       + CONSTANT P-EMB      \ 65 * 32 * 4 = 8,320 B
SCRATCH-PTR 16384   + CONSTANT P-W1       \ 128 * 128 * 4 = 65,536 B
SCRATCH-PTR 98304   + CONSTANT P-W2       \ 65 * 128 * 4 = 33,280 B
\ Grads (FP32):
SCRATCH-PTR 163840  + CONSTANT G-EMB
SCRATCH-PTR 180224  + CONSTANT G-W1
SCRATCH-PTR 262144  + CONSTANT G-W2
\ AdamW 1st/2nd moments:
SCRATCH-PTR 327680  + CONSTANT M-EMB
SCRATCH-PTR 344064  + CONSTANT V-EMB
SCRATCH-PTR 360448  + CONSTANT M-W1
SCRATCH-PTR 442368  + CONSTANT V-W1
SCRATCH-PTR 524288  + CONSTANT M-W2
SCRATCH-PTR 573440  + CONSTANT V-W2
\ Activations & activation grads:
SCRATCH-PTR 655360  + CONSTANT A-X        \ B * 128 * 4 = 32,768 B
SCRATCH-PTR 704512  + CONSTANT A-Z1       \ B * 128 * 4
SCRATCH-PTR 753664  + CONSTANT A-H1       \ B * 128 * 4
SCRATCH-PTR 802816  + CONSTANT A-LOGITS   \ B * 65 * 4 = 16,640 B
SCRATCH-PTR 835584  + CONSTANT A-DLOGITS  \ B * 65 * 4
SCRATCH-PTR 868352  + CONSTANT A-DH1      \ B * 128 * 4
SCRATCH-PTR 917504  + CONSTANT A-DZ1      \ B * 128 * 4
SCRATCH-PTR 966656  + CONSTANT A-DX       \ B * 128 * 4
\ Loss history (T-STEPS * 4 B) and batch token indices:
SCRATCH-PTR 1048576 + CONSTANT HIST-LOSS
SCRATCH-PTR 1100000 + CONSTANT B-IDX      \ B * 4 B

VARIABLE CUR-STEP
VARIABLE LOSS-START
VARIABLE LOSS-END
VARIABLE GRAD-COS
VARIABLE T0-TRAIN

\ --- One full Forward + Analytical Backward + AdamW step in Forth ---
: TRAIN-STEP ( step-idx -- loss-x1e6 )
  DUP CUR-STEP !
  \ Prepare batch token offsets from TinyShakespeare corpus
  DUP T-B * 4 + B-IDX T-B V-MAKE-BATCH

  \ 1. Forward pass
  P-EMB B-IDX A-X T-B T-E V-CTX-EMB-FWD
  A-X P-W1 A-Z1 T-B T-H T-DIN V-SGEMM-NT
  A-Z1 A-H1 T-B T-H * V-SILU-FWD
  A-H1 P-W2 A-LOGITS T-B T-V T-H V-SGEMM-NT
  A-LOGITS B-IDX A-DLOGITS T-B T-V V-CE-LOSS-BWD

  \ 2. Analytical Backward pass
  A-DLOGITS A-H1 G-W2 T-V T-H T-B V-SGEMM-TN
  A-DLOGITS P-W2 A-DH1 T-B T-H T-V V-SGEMM-NN
  A-Z1 A-DH1 A-DZ1 T-B T-H * V-SILU-BWD
  A-DZ1 A-X G-W1 T-H T-DIN T-B V-SGEMM-TN
  A-DZ1 P-W1 A-DX T-B T-DIN T-H V-SGEMM-NN
  G-EMB 8320 ZERO
  A-DX B-IDX G-EMB T-B T-E V-CTX-EMB-BWD

  \ 3. Decoupled AdamW updates (lr=0.008, wd=0.01)
  P-EMB G-EMB M-EMB V-EMB 2080  8000 10000 CUR-STEP @ 1+ V-ADAMW
  P-W1  G-W1  M-W1  V-W1  16384 8000 10000 CUR-STEP @ 1+ V-ADAMW
  P-W2  G-W2  M-W2  V-W2  8320  8000 10000 CUR-STEP @ 1+ V-ADAMW
;

: TRAIN-MAIN ( -- )
  \ Init vocabulary from MODEL-PTR (tinyshakespeare.txt) and weights
  P-EMB P-W1 P-W2 V-TRAIN-INIT

  \ Verify analytical gradients vs finite differences before training
  P-EMB P-W1 P-W2 A-X A-Z1 A-H1 A-LOGITS A-DLOGITS G-W2 B-IDX V-GRAD-CHECK
  GRAD-COS !

  \ Timed training run
  NOW-NS T0-TRAIN !
  T-STEPS 0 DO
    I TRAIN-STEP
    DUP HIST-LOSS I 4 * + I32!
    I 0 = IF DUP LOSS-START ! THEN
    LOSS-END !
  LOOP
  NOW-NS T0-TRAIN @ -

  \ Report metrics + render UTF-8 Braille loss curve + sample Shakespeare
  \ REPORT-TRAIN ( elapsed-ns loss-start loss-end grad-cos hist-ptr steps p-emb p-w1 p-w2 -- )
  LOSS-START @
  LOSS-END @
  GRAD-COS @
  HIST-LOSS
  T-STEPS
  P-EMB P-W1 P-W2
  REPORT-TRAIN
;

TRAIN-MAIN
