; ============================================================================
; forth_vm.ll — Pure LLVM IR Written-From-Scratch Forth Interpreter + NEON SIMD
; ============================================================================
; Zero C code. Compiles directly via:
;   opt -O3 forth_vm.ll -o forth_vm.bc
;   llc -mcpu=apple-m2 -O3 -filetype=obj forth_vm.bc -o forth_vm.o
;   clang forth_vm.o -o forth_jev
;
; Implements:
;   1. Complete Forth lexer, number parser, dictionary, colon compiler (: ;),
;      control flow (IF/ELSE/THEN, BEGIN/UNTIL, DO/LOOP/I), CONSTANT, VARIABLE.
;   2. Register-pinned threaded bytecode VM inner interpreter.
;   3. Standard Forth stack, arithmetic, bitwise, memory, and timing words.
;   4. ARM64 NEON sdot/addp SIMD vector primitives for fixed-point INT8 Jev:
;        V-GRAM-POOL, V-LAYER1-64, V-LAYER2-4, V-DOT64.
; ============================================================================

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; --- External POSIX / libc declarations ---
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fseek(ptr, i64, i32)
declare i64 @ftell(ptr)
declare i32 @fclose(ptr)
declare ptr @malloc(i64)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare i32 @putchar(i32)
declare i32 @atoi(ptr)
declare i32 @clock_gettime(i32, ptr)
declare i32 @memcmp(ptr, ptr, i64)
declare ptr @memcpy(ptr, ptr, i64)
declare ptr @memset(ptr, i32, i64)
declare void @qsort(ptr, i64, i64, ptr)
declare void @exit(i32)
declare float @sqrtf(float)
declare float @expf(float)
declare float @logf(float)
declare double @exp(double)
declare double @log(double)
declare double @pow(double, double)
declare double @sqrt(double)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.vector.reduce.fadd.v8f32(float, <8 x float>)

; --- LLVM & AArch64 NEON intrinsics ---
declare <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16>, <16 x i16>)
declare <8 x i32> @llvm.x86.avx2.phadd.d(<8 x i32>, <8 x i32>)
declare i32 @llvm.vector.reduce.add.v8i32(<8 x i32>)
declare <4 x i32> @llvm.smax.v4i32(<4 x i32>, <4 x i32>)
declare <4 x i32> @llvm.smin.v4i32(<4 x i32>, <4 x i32>)
declare <16 x i32> @llvm.smax.v16i32(<16 x i32>, <16 x i32>)
declare <16 x i32> @llvm.smin.v16i32(<16 x i32>, <16 x i32>)

; --- Global VM state ---
@dstack      = internal global [256 x i64] zeroinitializer, align 16
@rstack      = internal global [256 x i64] zeroinitializer, align 16
@lstack      = internal global [128 x i64] zeroinitializer, align 16
@code        = internal global [4096 x i64] zeroinitializer, align 16
@here        = internal global i64 0, align 8
@dstack_sp   = internal global i64 0, align 8

@dict_hash   = internal global [256 x i32] zeroinitializer, align 16
@dict_ops    = internal global [256 x i64] zeroinitializer, align 16
@dict_kind   = internal global [256 x i8] zeroinitializer, align 16
@dict_count  = internal global i64 0, align 8

@cstack      = internal global [256 x i64] zeroinitializer, align 16
@csp         = internal global i64 0, align 8
@compiling   = internal global i64 0, align 8

@user_mem    = internal global [4096 x i8] zeroinitializer, align 16
@user_here   = internal global i64 0, align 8

@tok_buf     = internal global [64 x i8] zeroinitializer, align 16

; --- Runtime bindings exposed to Forth ---
@g_model_ptr   = internal global i64 0, align 8
@g_vecs_ptr    = internal global i64 0, align 8
@g_vec_count   = internal global i64 0, align 8
@g_iters       = internal global i64 200, align 8
@g_scratch_ptr = internal global i64 0, align 8
@g_samples_ptr = internal global i64 0, align 8

; --- String constants ---
@str_rb      = private unnamed_addr constant [3 x i8] c"rb\00"
@str_fmt_i64 = private unnamed_addr constant [6 x i8] c"%lld \00"
@str_err_unk = private unnamed_addr constant [22 x i8] c"FORTH: unknown: '%s'\0A\00"
@str_err_use = private unnamed_addr constant [58 x i8] c"usage: forth_jev SCRIPT.fs MODEL.bin VECTORS.bin [ITERS]\0A\00"
@str_err_io  = private unnamed_addr constant [26 x i8] c"FORTH: failed to open %s\0A\00"
@str_bench   = private unnamed_addr constant [135 x i8] c"LLVM_FORTH parity=%lld/%lld total_inferences=%lld batch_avg_ns=%.2f p50_ns=%llu p95_ns=%llu p99_ns=%llu throughput_ips=%.0f sink=%llu\0A\00"

; Primitive word names
@wn_dup       = private unnamed_addr constant [4 x i8] c"DUP\00"
@wn_drop      = private unnamed_addr constant [5 x i8] c"DROP\00"
@wn_swap      = private unnamed_addr constant [5 x i8] c"SWAP\00"
@wn_over      = private unnamed_addr constant [5 x i8] c"OVER\00"
@wn_rot       = private unnamed_addr constant [4 x i8] c"ROT\00"
@wn_nip       = private unnamed_addr constant [4 x i8] c"NIP\00"
@wn_2dup      = private unnamed_addr constant [5 x i8] c"2DUP\00"
@wn_2drop     = private unnamed_addr constant [6 x i8] c"2DROP\00"
@wn_tor       = private unnamed_addr constant [3 x i8] c">R\00"
@wn_rfrom     = private unnamed_addr constant [3 x i8] c"R>\00"
@wn_rfetch    = private unnamed_addr constant [3 x i8] c"R@\00"
@wn_add       = private unnamed_addr constant [2 x i8] c"+\00"
@wn_sub       = private unnamed_addr constant [2 x i8] c"-\00"
@wn_mul       = private unnamed_addr constant [2 x i8] c"*\00"
@wn_div       = private unnamed_addr constant [2 x i8] c"/\00"
@wn_mod       = private unnamed_addr constant [4 x i8] c"MOD\00"
@wn_1plus     = private unnamed_addr constant [3 x i8] c"1+\00"
@wn_1minus    = private unnamed_addr constant [3 x i8] c"1-\00"
@wn_and       = private unnamed_addr constant [4 x i8] c"AND\00"
@wn_or        = private unnamed_addr constant [3 x i8] c"OR\00"
@wn_xor       = private unnamed_addr constant [4 x i8] c"XOR\00"
@wn_lshift    = private unnamed_addr constant [7 x i8] c"LSHIFT\00"
@wn_rshift    = private unnamed_addr constant [7 x i8] c"RSHIFT\00"
@wn_arshift   = private unnamed_addr constant [8 x i8] c"ARSHIFT\00"
@wn_min       = private unnamed_addr constant [4 x i8] c"MIN\00"
@wn_max       = private unnamed_addr constant [4 x i8] c"MAX\00"
@wn_negate    = private unnamed_addr constant [7 x i8] c"NEGATE\00"
@wn_eq        = private unnamed_addr constant [2 x i8] c"=\00"
@wn_ne        = private unnamed_addr constant [3 x i8] c"<>\00"
@wn_lt        = private unnamed_addr constant [2 x i8] c"<\00"
@wn_gt        = private unnamed_addr constant [2 x i8] c">\00"
@wn_zeq       = private unnamed_addr constant [3 x i8] c"0=\00"
@wn_zlt       = private unnamed_addr constant [3 x i8] c"0<\00"
@wn_zgt       = private unnamed_addr constant [3 x i8] c"0>\00"
@wn_fetch     = private unnamed_addr constant [2 x i8] c"@\00"
@wn_store     = private unnamed_addr constant [2 x i8] c"!\00"
@wn_pstore    = private unnamed_addr constant [3 x i8] c"+!\00"
@wn_cfetch    = private unnamed_addr constant [3 x i8] c"C@\00"
@wn_cstore    = private unnamed_addr constant [3 x i8] c"C!\00"
@wn_i8fetch   = private unnamed_addr constant [4 x i8] c"I8@\00"
@wn_i32fetch  = private unnamed_addr constant [5 x i8] c"I32@\00"
@wn_i32store  = private unnamed_addr constant [5 x i8] c"I32!\00"
@wn_cmove     = private unnamed_addr constant [6 x i8] c"CMOVE\00"
@wn_zero      = private unnamed_addr constant [5 x i8] c"ZERO\00"
@wn_memcmp    = private unnamed_addr constant [7 x i8] c"MEMCMP\00"
@wn_i         = private unnamed_addr constant [2 x i8] c"I\00"
@wn_j         = private unnamed_addr constant [2 x i8] c"J\00"
@wn_exit      = private unnamed_addr constant [5 x i8] c"EXIT\00"
@wn_dot       = private unnamed_addr constant [2 x i8] c".\00"
@wn_emit      = private unnamed_addr constant [5 x i8] c"EMIT\00"
@wn_cr        = private unnamed_addr constant [3 x i8] c"CR\00"
@wn_nowns     = private unnamed_addr constant [7 x i8] c"NOW-NS\00"
@wn_modelptr  = private unnamed_addr constant [10 x i8] c"MODEL-PTR\00"
@wn_vecsptr   = private unnamed_addr constant [9 x i8] c"VECS-PTR\00"
@wn_veccount  = private unnamed_addr constant [10 x i8] c"VEC-COUNT\00"
@wn_iters     = private unnamed_addr constant [6 x i8] c"ITERS\00"
@wn_scratch   = private unnamed_addr constant [12 x i8] c"SCRATCH-PTR\00"
@wn_samples   = private unnamed_addr constant [12 x i8] c"SAMPLES-PTR\00"
@wn_vgram     = private unnamed_addr constant [12 x i8] c"V-GRAM-POOL\00"
@wn_vlayer1   = private unnamed_addr constant [12 x i8] c"V-LAYER1-64\00"
@wn_vlayer2   = private unnamed_addr constant [11 x i8] c"V-LAYER2-4\00"
@wn_vdot64    = private unnamed_addr constant [8 x i8] c"V-DOT64\00"
@wn_report    = private unnamed_addr constant [13 x i8] c"REPORT-BENCH\00"
@g_corpus_len  = internal global i64 0, align 8
@g_vocab_size  = internal global i64 65, align 8
@g_c2i         = internal global [256 x i8] zeroinitializer, align 16
@g_i2c         = internal global [256 x i8] zeroinitializer, align 16
@g_tokens      = internal global ptr null, align 8
@str_tr_hdr    = private unnamed_addr constant [92 x i8] c"PHASE03_LLVM_FORTH steps=%lld loss=%.4f->%.4f grad_cos=%.7f tok_per_sec=%.1f elapsed=%.2fs\0A\00"
@str_tr_top    = private unnamed_addr constant [85 x i8] c"+-- Phase 03 Pure LLVM IR + Forth Mini-GPT Braille Loss Curve --------------------+\0A\00"
@str_tr_bot    = private unnamed_addr constant [85 x i8] c"+---------------------------------------------------------------------------------+\0A\00"
@str_tr_smp    = private unnamed_addr constant [29 x i8] c"Sample (from trained Forth):\00"
@wn_tr_init    = private unnamed_addr constant [13 x i8] c"V-TRAIN-INIT\00"
@wn_mk_batch   = private unnamed_addr constant [13 x i8] c"V-MAKE-BATCH\00"
@wn_embfwd     = private unnamed_addr constant [14 x i8] c"V-CTX-EMB-FWD\00"
@wn_embbwd     = private unnamed_addr constant [14 x i8] c"V-CTX-EMB-BWD\00"
@wn_sgemm_nt   = private unnamed_addr constant [11 x i8] c"V-SGEMM-NT\00"
@wn_sgemm_nts  = private unnamed_addr constant [16 x i8] c"V-SGEMM-NT-SILU\00"
@wn_sgemm_tn   = private unnamed_addr constant [11 x i8] c"V-SGEMM-TN\00"
@wn_sgemm_nn   = private unnamed_addr constant [11 x i8] c"V-SGEMM-NN\00"
@wn_silufwd    = private unnamed_addr constant [11 x i8] c"V-SILU-FWD\00"
@wn_silubwd    = private unnamed_addr constant [11 x i8] c"V-SILU-BWD\00"
@wn_cebwd      = private unnamed_addr constant [14 x i8] c"V-CE-LOSS-BWD\00"
@wn_adamw      = private unnamed_addr constant [8 x i8] c"V-ADAMW\00"
@wn_gchk       = private unnamed_addr constant [13 x i8] c"V-GRAD-CHECK\00"
@wn_reptr      = private unnamed_addr constant [13 x i8] c"REPORT-TRAIN\00"

; Special syntax tokens
@kw_colon     = private unnamed_addr constant [2 x i8] c":\00"
@kw_semi      = private unnamed_addr constant [2 x i8] c";\00"
@kw_if        = private unnamed_addr constant [3 x i8] c"IF\00"
@kw_else      = private unnamed_addr constant [5 x i8] c"ELSE\00"
@kw_then      = private unnamed_addr constant [5 x i8] c"THEN\00"
@kw_begin     = private unnamed_addr constant [6 x i8] c"BEGIN\00"
@kw_until     = private unnamed_addr constant [6 x i8] c"UNTIL\00"
@kw_do        = private unnamed_addr constant [3 x i8] c"DO\00"
@kw_loop      = private unnamed_addr constant [5 x i8] c"LOOP\00"
@kw_const     = private unnamed_addr constant [9 x i8] c"CONSTANT\00"
@kw_var       = private unnamed_addr constant [9 x i8] c"VARIABLE\00"

; ============================================================================
; SECTION 1: ARM64 NEON SIMD Kernels (Pure LLVM IR)
; ============================================================================

; V-GRAM-POOL: FNV-1a 3-gram hashing + 16-wide NEON vector pooling + clamp_i8
define internal void @simd_gram_pool(ptr noalias readonly %name, ptr noalias readonly %emb, i32 %emb_shift, ptr noalias writeonly %out16) alwaysinline {
entry:
  %c0 = load i8, ptr %name, align 1
  %z0 = icmp eq i8 %c0, 0
  br i1 %z0, label %empty, label %chk1

chk1:
  %p1 = getelementptr inbounds i8, ptr %name, i64 1
  %c1 = load i8, ptr %p1, align 1
  %z1 = icmp eq i8 %c1, 0
  br i1 %z1, label %empty, label %chk2

chk2:
  %p2 = getelementptr inbounds i8, ptr %name, i64 2
  %c2 = load i8, ptr %p2, align 1
  %z2 = icmp eq i8 %c2, 0
  br i1 %z2, label %empty, label %loop.pre

empty:
  store <16 x i8> zeroinitializer, ptr %out16, align 1
  ret void

loop.pre:
  br label %loop

loop:
  %idx = phi i64 [ 0, %loop.pre ], [ %idx.next, %load_next ]
  %b0  = phi i8 [ %c0, %loop.pre ], [ %b1, %load_next ]
  %b1  = phi i8 [ %c1, %loop.pre ], [ %b2, %load_next ]
  %b2  = phi i8 [ %c2, %loop.pre ], [ %b3, %load_next ]
  %acc = phi <16 x i32> [ zeroinitializer, %loop.pre ], [ %acc.next, %load_next ]
  br label %loop.body

loop.body:
  ; FNV-1a 32-bit over 3 bytes (b0, b1, b2)
  %u0 = zext i8 %b0 to i32
  %u1 = zext i8 %b1 to i32
  %u2 = zext i8 %b2 to i32
  %h0 = xor i32 2166136261, %u0
  %h1 = mul i32 %h0, 16777619
  %h2 = xor i32 %h1, %u1
  %h3 = mul i32 %h2, 16777619
  %h4 = xor i32 %h3, %u2
  %h5 = mul i32 %h4, 16777619
  %slot = and i32 %h5, 1023
  %slot64 = zext i32 %slot to i64
  %off = shl nuw nsw i64 %slot64, 4
  %ep = getelementptr inbounds i8, ptr %emb, i64 %off
  %ev8 = load <16 x i8>, ptr %ep, align 16
  %ev32 = sext <16 x i8> %ev8 to <16 x i32>
  %acc.next = add <16 x i32> %acc, %ev32

  %idx.next = add nuw nsw i64 %idx, 1
  %done_len = icmp eq i64 %idx.next, 62
  br i1 %done_len, label %finish, label %load_next

load_next:
  %next_p = getelementptr inbounds i8, ptr %name, i64 %idx.next
  %next_p2 = getelementptr inbounds i8, ptr %next_p, i64 2
  %b3 = load i8, ptr %next_p2, align 1
  %is_end = icmp eq i8 %b3, 0
  br i1 %is_end, label %finish, label %loop

finish:
  %sh_masked = and i32 %emb_shift, 31
  %sh_ins = insertelement <16 x i32> poison, i32 %sh_masked, i64 0
  %sh_vec = shufflevector <16 x i32> %sh_ins, <16 x i32> poison, <16 x i32> zeroinitializer
  %shifted = ashr <16 x i32> %acc.next, %sh_vec
  %lo = call <16 x i32> @llvm.smax.v16i32(<16 x i32> %shifted, <16 x i32> <i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128, i32 -128>)
  %clamped = call <16 x i32> @llvm.smin.v16i32(<16 x i32> %lo, <16 x i32> <i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127, i32 127>)
  %outv = trunc <16 x i32> %clamped to <16 x i8>
  store <16 x i8> %outv, ptr %out16, align 1
  ret void
}

; V-LAYER1-64: 64->64 INT8 GEMV using 4-row-blocked x86_64 AVX2 vpmaddwd + vphaddd
define internal void @simd_layer1_64(ptr noalias readonly %in64, ptr noalias readonly %w1, ptr noalias readonly %b1, i32 %shift1, ptr noalias writeonly %out64) alwaysinline {
entry:
  %in0_8 = load <16 x i8>, ptr %in64, align 16
  %ip1 = getelementptr inbounds i8, ptr %in64, i64 16
  %in1_8 = load <16 x i8>, ptr %ip1, align 16
  %ip2 = getelementptr inbounds i8, ptr %in64, i64 32
  %in2_8 = load <16 x i8>, ptr %ip2, align 16
  %ip3 = getelementptr inbounds i8, ptr %in64, i64 48
  %in3_8 = load <16 x i8>, ptr %ip3, align 16
  %in0 = sext <16 x i8> %in0_8 to <16 x i16>
  %in1 = sext <16 x i8> %in1_8 to <16 x i16>
  %in2 = sext <16 x i8> %in2_8 to <16 x i16>
  %in3 = sext <16 x i8> %in3_8 to <16 x i16>

  %sh_m = and i32 %shift1, 31
  %sh_i = insertelement <4 x i32> poison, i32 %sh_m, i64 0
  %sh_v = shufflevector <4 x i32> %sh_i, <4 x i32> poison, <4 x i32> zeroinitializer
  br label %row_loop

row_loop:
  %row = phi i64 [ 0, %entry ], [ %row.next, %row_loop ]
  %woff = shl nuw nsw i64 %row, 6

  %r0p0 = getelementptr inbounds i8, ptr %w1, i64 %woff
  %w00_8 = load <16 x i8>, ptr %r0p0, align 16
  %w00 = sext <16 x i8> %w00_8 to <16 x i16>
  %m00 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w00)
  %r0p1 = getelementptr inbounds i8, ptr %r0p0, i64 16
  %w01_8 = load <16 x i8>, ptr %r0p1, align 16
  %w01 = sext <16 x i8> %w01_8 to <16 x i16>
  %m01 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w01)
  %r0p2 = getelementptr inbounds i8, ptr %r0p0, i64 32
  %w02_8 = load <16 x i8>, ptr %r0p2, align 16
  %w02 = sext <16 x i8> %w02_8 to <16 x i16>
  %m02 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w02)
  %r0p3 = getelementptr inbounds i8, ptr %r0p0, i64 48
  %w03_8 = load <16 x i8>, ptr %r0p3, align 16
  %w03 = sext <16 x i8> %w03_8 to <16 x i16>
  %m03 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w03)
  %s0a = add <8 x i32> %m00, %m01
  %s0b = add <8 x i32> %m02, %m03
  %a03 = add <8 x i32> %s0a, %s0b
  %r1p0 = getelementptr inbounds i8, ptr %r0p0, i64 64
  %w10_8 = load <16 x i8>, ptr %r1p0, align 16
  %w10 = sext <16 x i8> %w10_8 to <16 x i16>
  %m10 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w10)
  %r1p1 = getelementptr inbounds i8, ptr %r1p0, i64 16
  %w11_8 = load <16 x i8>, ptr %r1p1, align 16
  %w11 = sext <16 x i8> %w11_8 to <16 x i16>
  %m11 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w11)
  %r1p2 = getelementptr inbounds i8, ptr %r1p0, i64 32
  %w12_8 = load <16 x i8>, ptr %r1p2, align 16
  %w12 = sext <16 x i8> %w12_8 to <16 x i16>
  %m12 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w12)
  %r1p3 = getelementptr inbounds i8, ptr %r1p0, i64 48
  %w13_8 = load <16 x i8>, ptr %r1p3, align 16
  %w13 = sext <16 x i8> %w13_8 to <16 x i16>
  %m13 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w13)
  %s1a = add <8 x i32> %m10, %m11
  %s1b = add <8 x i32> %m12, %m13
  %a13 = add <8 x i32> %s1a, %s1b
  %r2p0 = getelementptr inbounds i8, ptr %r0p0, i64 128
  %w20_8 = load <16 x i8>, ptr %r2p0, align 16
  %w20 = sext <16 x i8> %w20_8 to <16 x i16>
  %m20 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w20)
  %r2p1 = getelementptr inbounds i8, ptr %r2p0, i64 16
  %w21_8 = load <16 x i8>, ptr %r2p1, align 16
  %w21 = sext <16 x i8> %w21_8 to <16 x i16>
  %m21 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w21)
  %r2p2 = getelementptr inbounds i8, ptr %r2p0, i64 32
  %w22_8 = load <16 x i8>, ptr %r2p2, align 16
  %w22 = sext <16 x i8> %w22_8 to <16 x i16>
  %m22 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w22)
  %r2p3 = getelementptr inbounds i8, ptr %r2p0, i64 48
  %w23_8 = load <16 x i8>, ptr %r2p3, align 16
  %w23 = sext <16 x i8> %w23_8 to <16 x i16>
  %m23 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w23)
  %s2a = add <8 x i32> %m20, %m21
  %s2b = add <8 x i32> %m22, %m23
  %a23 = add <8 x i32> %s2a, %s2b
  %r3p0 = getelementptr inbounds i8, ptr %r0p0, i64 192
  %w30_8 = load <16 x i8>, ptr %r3p0, align 16
  %w30 = sext <16 x i8> %w30_8 to <16 x i16>
  %m30 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w30)
  %r3p1 = getelementptr inbounds i8, ptr %r3p0, i64 16
  %w31_8 = load <16 x i8>, ptr %r3p1, align 16
  %w31 = sext <16 x i8> %w31_8 to <16 x i16>
  %m31 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w31)
  %r3p2 = getelementptr inbounds i8, ptr %r3p0, i64 32
  %w32_8 = load <16 x i8>, ptr %r3p2, align 16
  %w32 = sext <16 x i8> %w32_8 to <16 x i16>
  %m32 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w32)
  %r3p3 = getelementptr inbounds i8, ptr %r3p0, i64 48
  %w33_8 = load <16 x i8>, ptr %r3p3, align 16
  %w33 = sext <16 x i8> %w33_8 to <16 x i16>
  %m33 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w33)
  %s3a = add <8 x i32> %m30, %m31
  %s3b = add <8 x i32> %m32, %m33
  %a33 = add <8 x i32> %s3a, %s3b

  ; Horizontal reduction of 4 <8 x i32> rows -> <4 x i32>
  %p01 = call <8 x i32> @llvm.x86.avx2.phadd.d(<8 x i32> %a03, <8 x i32> %a13)
  %p23 = call <8 x i32> @llvm.x86.avx2.phadd.d(<8 x i32> %a23, <8 x i32> %a33)
  %q = call <8 x i32> @llvm.x86.avx2.phadd.d(<8 x i32> %p01, <8 x i32> %p23)
  %qlo = shufflevector <8 x i32> %q, <8 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %qhi = shufflevector <8 x i32> %q, <8 x i32> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %dots = add <4 x i32> %qlo, %qhi

  %bp = getelementptr inbounds i32, ptr %b1, i64 %row
  %bias = load <4 x i32>, ptr %bp, align 16
  %sum = add <4 x i32> %dots, %bias
  %pos = icmp sgt <4 x i32> %sum, zeroinitializer
  %shr = ashr <4 x i32> %sum, %sh_v
  %relu = select <4 x i1> %pos, <4 x i32> %shr, <4 x i32> zeroinitializer
  %clamped = call <4 x i32> @llvm.smin.v4i32(<4 x i32> %relu, <4 x i32> <i32 127, i32 127, i32 127, i32 127>)
  %out4 = trunc <4 x i32> %clamped to <4 x i8>
  %op = getelementptr inbounds i8, ptr %out64, i64 %row
  store <4 x i8> %out4, ptr %op, align 4

  %row.next = add nuw nsw i64 %row, 4
  %done = icmp eq i64 %row.next, 64
  br i1 %done, label %exit, label %row_loop

exit:
  ret void
}

; V-LAYER2-4: 64->4 INT8 GEMV using 4-head parallel x86_64 AVX2 vpmaddwd + vphaddd + sigmoid LUT
define internal void @simd_layer2_4(ptr noalias readonly %h1, ptr noalias readonly %w2, ptr noalias readonly %b2, i32 %shift2, ptr noalias readonly %lut, ptr noalias writeonly %out4) alwaysinline {
entry:
  %in0_8 = load <16 x i8>, ptr %h1, align 16
  %ip1 = getelementptr inbounds i8, ptr %h1, i64 16
  %in1_8 = load <16 x i8>, ptr %ip1, align 16
  %ip2 = getelementptr inbounds i8, ptr %h1, i64 32
  %in2_8 = load <16 x i8>, ptr %ip2, align 16
  %ip3 = getelementptr inbounds i8, ptr %h1, i64 48
  %in3_8 = load <16 x i8>, ptr %ip3, align 16
  %in0 = sext <16 x i8> %in0_8 to <16 x i16>
  %in1 = sext <16 x i8> %in1_8 to <16 x i16>
  %in2 = sext <16 x i8> %in2_8 to <16 x i16>
  %in3 = sext <16 x i8> %in3_8 to <16 x i16>

  %w00_8 = load <16 x i8>, ptr %w2, align 16
  %w00 = sext <16 x i8> %w00_8 to <16 x i16>
  %m00 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w00)
  %r0p1 = getelementptr inbounds i8, ptr %w2, i64 16
  %w01_8 = load <16 x i8>, ptr %r0p1, align 16
  %w01 = sext <16 x i8> %w01_8 to <16 x i16>
  %m01 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w01)
  %r0p2 = getelementptr inbounds i8, ptr %w2, i64 32
  %w02_8 = load <16 x i8>, ptr %r0p2, align 16
  %w02 = sext <16 x i8> %w02_8 to <16 x i16>
  %m02 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w02)
  %r0p3 = getelementptr inbounds i8, ptr %w2, i64 48
  %w03_8 = load <16 x i8>, ptr %r0p3, align 16
  %w03 = sext <16 x i8> %w03_8 to <16 x i16>
  %m03 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w03)
  %s0a = add <8 x i32> %m00, %m01
  %s0b = add <8 x i32> %m02, %m03
  %a03 = add <8 x i32> %s0a, %s0b
  %r1p0 = getelementptr inbounds i8, ptr %w2, i64 64
  %w10_8 = load <16 x i8>, ptr %r1p0, align 16
  %w10 = sext <16 x i8> %w10_8 to <16 x i16>
  %m10 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w10)
  %r1p1 = getelementptr inbounds i8, ptr %r1p0, i64 16
  %w11_8 = load <16 x i8>, ptr %r1p1, align 16
  %w11 = sext <16 x i8> %w11_8 to <16 x i16>
  %m11 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w11)
  %r1p2 = getelementptr inbounds i8, ptr %r1p0, i64 32
  %w12_8 = load <16 x i8>, ptr %r1p2, align 16
  %w12 = sext <16 x i8> %w12_8 to <16 x i16>
  %m12 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w12)
  %r1p3 = getelementptr inbounds i8, ptr %r1p0, i64 48
  %w13_8 = load <16 x i8>, ptr %r1p3, align 16
  %w13 = sext <16 x i8> %w13_8 to <16 x i16>
  %m13 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w13)
  %s1a = add <8 x i32> %m10, %m11
  %s1b = add <8 x i32> %m12, %m13
  %a13 = add <8 x i32> %s1a, %s1b
  %r2p0 = getelementptr inbounds i8, ptr %w2, i64 128
  %w20_8 = load <16 x i8>, ptr %r2p0, align 16
  %w20 = sext <16 x i8> %w20_8 to <16 x i16>
  %m20 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w20)
  %r2p1 = getelementptr inbounds i8, ptr %r2p0, i64 16
  %w21_8 = load <16 x i8>, ptr %r2p1, align 16
  %w21 = sext <16 x i8> %w21_8 to <16 x i16>
  %m21 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w21)
  %r2p2 = getelementptr inbounds i8, ptr %r2p0, i64 32
  %w22_8 = load <16 x i8>, ptr %r2p2, align 16
  %w22 = sext <16 x i8> %w22_8 to <16 x i16>
  %m22 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w22)
  %r2p3 = getelementptr inbounds i8, ptr %r2p0, i64 48
  %w23_8 = load <16 x i8>, ptr %r2p3, align 16
  %w23 = sext <16 x i8> %w23_8 to <16 x i16>
  %m23 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w23)
  %s2a = add <8 x i32> %m20, %m21
  %s2b = add <8 x i32> %m22, %m23
  %a23 = add <8 x i32> %s2a, %s2b
  %r3p0 = getelementptr inbounds i8, ptr %w2, i64 192
  %w30_8 = load <16 x i8>, ptr %r3p0, align 16
  %w30 = sext <16 x i8> %w30_8 to <16 x i16>
  %m30 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in0, <16 x i16> %w30)
  %r3p1 = getelementptr inbounds i8, ptr %r3p0, i64 16
  %w31_8 = load <16 x i8>, ptr %r3p1, align 16
  %w31 = sext <16 x i8> %w31_8 to <16 x i16>
  %m31 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in1, <16 x i16> %w31)
  %r3p2 = getelementptr inbounds i8, ptr %r3p0, i64 32
  %w32_8 = load <16 x i8>, ptr %r3p2, align 16
  %w32 = sext <16 x i8> %w32_8 to <16 x i16>
  %m32 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in2, <16 x i16> %w32)
  %r3p3 = getelementptr inbounds i8, ptr %r3p0, i64 48
  %w33_8 = load <16 x i8>, ptr %r3p3, align 16
  %w33 = sext <16 x i8> %w33_8 to <16 x i16>
  %m33 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %in3, <16 x i16> %w33)
  %s3a = add <8 x i32> %m30, %m31
  %s3b = add <8 x i32> %m32, %m33
  %a33 = add <8 x i32> %s3a, %s3b

  %p01 = call <8 x i32> @llvm.x86.avx2.phadd.d(<8 x i32> %a03, <8 x i32> %a13)
  %p23 = call <8 x i32> @llvm.x86.avx2.phadd.d(<8 x i32> %a23, <8 x i32> %a33)
  %q = call <8 x i32> @llvm.x86.avx2.phadd.d(<8 x i32> %p01, <8 x i32> %p23)
  %qlo = shufflevector <8 x i32> %q, <8 x i32> poison, <4 x i32> <i32 0, i32 1, i32 2, i32 3>
  %qhi = shufflevector <8 x i32> %q, <8 x i32> poison, <4 x i32> <i32 4, i32 5, i32 6, i32 7>
  %dots = add <4 x i32> %qlo, %qhi

  %bias = load <4 x i32>, ptr %b2, align 16
  %sum = add <4 x i32> %dots, %bias
  %sh_m = and i32 %shift2, 31
  %sh_i = insertelement <4 x i32> poison, i32 %sh_m, i64 0
  %sh_v = shufflevector <4 x i32> %sh_i, <4 x i32> poison, <4 x i32> zeroinitializer
  %shr = ashr <4 x i32> %sum, %sh_v
  %lo = call <4 x i32> @llvm.smax.v4i32(<4 x i32> %shr, <4 x i32> <i32 -128, i32 -128, i32 -128, i32 -128>)
  %clamped = call <4 x i32> @llvm.smin.v4i32(<4 x i32> %lo, <4 x i32> <i32 127, i32 127, i32 127, i32 127>)
  %idxv = add <4 x i32> %clamped, <i32 128, i32 128, i32 128, i32 128>

  %i0 = extractelement <4 x i32> %idxv, i64 0
  %i1 = extractelement <4 x i32> %idxv, i64 1
  %i2 = extractelement <4 x i32> %idxv, i64 2
  %i3 = extractelement <4 x i32> %idxv, i64 3

  %l0p = getelementptr inbounds i8, ptr %lut, i32 %i0
  %l1p = getelementptr inbounds i8, ptr %lut, i32 %i1
  %l2p = getelementptr inbounds i8, ptr %lut, i32 %i2
  %l3p = getelementptr inbounds i8, ptr %lut, i32 %i3

  %s0 = load i8, ptr %l0p, align 1
  %s1 = load i8, ptr %l1p, align 1
  %s2 = load i8, ptr %l2p, align 1
  %s3 = load i8, ptr %l3p, align 1

  %o1 = getelementptr inbounds i8, ptr %out4, i64 1
  %o2 = getelementptr inbounds i8, ptr %out4, i64 2
  %o3 = getelementptr inbounds i8, ptr %out4, i64 3
  store i8 %s0, ptr %out4, align 1
  store i8 %s1, ptr %o1, align 1
  store i8 %s2, ptr %o2, align 1
  store i8 %s3, ptr %o3, align 1
  ret void
}

; V-DOT64: Single 64-element INT8 AVX2 vpmaddwd dot product
define internal i32 @simd_dot64(ptr noalias readonly %a, ptr noalias readonly %b) alwaysinline {
  %a0 = sext <16 x i8> zeroinitializer to <16 x i16>
  %pa1 = getelementptr inbounds i8, ptr %a, i64 16
  %pb1 = getelementptr inbounds i8, ptr %b, i64 16
  %pa2 = getelementptr inbounds i8, ptr %a, i64 32
  %pb2 = getelementptr inbounds i8, ptr %b, i64 32
  %pa3 = getelementptr inbounds i8, ptr %a, i64 48
  %pb3 = getelementptr inbounds i8, ptr %b, i64 48
  %va0 = load <16 x i8>, ptr %a, align 1
  %vb0 = load <16 x i8>, ptr %b, align 1
  %va1 = load <16 x i8>, ptr %pa1, align 1
  %vb1 = load <16 x i8>, ptr %pb1, align 1
  %va2 = load <16 x i8>, ptr %pa2, align 1
  %vb2 = load <16 x i8>, ptr %pb2, align 1
  %va3 = load <16 x i8>, ptr %pa3, align 1
  %vb3 = load <16 x i8>, ptr %pb3, align 1
  %sa0 = sext <16 x i8> %va0 to <16 x i16>
  %sb0 = sext <16 x i8> %vb0 to <16 x i16>
  %sa1 = sext <16 x i8> %va1 to <16 x i16>
  %sb1 = sext <16 x i8> %vb1 to <16 x i16>
  %sa2 = sext <16 x i8> %va2 to <16 x i16>
  %sb2 = sext <16 x i8> %vb2 to <16 x i16>
  %sa3 = sext <16 x i8> %va3 to <16 x i16>
  %sb3 = sext <16 x i8> %vb3 to <16 x i16>
  %m0 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %sa0, <16 x i16> %sb0)
  %m1 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %sa1, <16 x i16> %sb1)
  %m2 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %sa2, <16 x i16> %sb2)
  %m3 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %sa3, <16 x i16> %sb3)
  %s01 = add <8 x i32> %m0, %m1
  %s23 = add <8 x i32> %m2, %m3
  %sall = add <8 x i32> %s01, %s23
  %res = call i32 @llvm.vector.reduce.add.v8i32(<8 x i32> %sall)
  ret i32 %res
}


; --- Phase 03 Mini-GPT Training AVX2+FMA Kernels ---

; V-TRAIN-INIT: Discover vocab from TinyShakespeare corpus, tokenize, init weights
define internal void @kern_train_init(ptr %emb, ptr %w1, ptr %w2) {
entry:
  %m_addr = load i64, ptr @g_model_ptr, align 8
  %txt = inttoptr i64 %m_addr to ptr
  %len = load i64, ptr @g_corpus_len, align 8
  %seen = alloca [256 x i8], align 16
  %ig0 = call ptr @memset(ptr %seen, i32 0, i64 256)
  br label %scan

scan:
  %i = phi i64 [ 0, %entry ], [ %in, %scan ]
  %p = getelementptr inbounds i8, ptr %txt, i64 %i
  %c = load i8, ptr %p, align 1
  %cu = zext i8 %c to i64
  %sp = getelementptr inbounds [256 x i8], ptr %seen, i64 0, i64 %cu
  store i8 1, ptr %sp, align 1
  %in = add nuw nsw i64 %i, 1
  %d1 = icmp eq i64 %in, %len
  br i1 %d1, label %build_v, label %scan

build_v:
  br label %vloop

vloop:
  %ch = phi i64 [ 0, %build_v ], [ %chn, %vnext ]
  %vc = phi i64 [ 0, %build_v ], [ %vcn, %vnext ]
  %sp2 = getelementptr inbounds [256 x i8], ptr %seen, i64 0, i64 %ch
  %sv = load i8, ptr %sp2, align 1
  %has = icmp ne i8 %sv, 0
  br i1 %has, label %vadd, label %vnext

vadd:
  %vc8 = trunc i64 %vc to i8
  %ch8 = trunc i64 %ch to i8
  %c2p = getelementptr inbounds [256 x i8], ptr @g_c2i, i64 0, i64 %ch
  %i2p = getelementptr inbounds [256 x i8], ptr @g_i2c, i64 0, i64 %vc
  store i8 %vc8, ptr %c2p, align 1
  store i8 %ch8, ptr %i2p, align 1
  %vc1 = add nuw nsw i64 %vc, 1
  br label %vnext

vnext:
  %vcn = phi i64 [ %vc1, %vadd ], [ %vc, %vloop ]
  %chn = add nuw nsw i64 %ch, 1
  %vd = icmp eq i64 %chn, 256
  br i1 %vd, label %tok_alloc, label %vloop

tok_alloc:
  store i64 %vcn, ptr @g_vocab_size, align 8
  %tbuf = call ptr @malloc(i64 %len)
  store ptr %tbuf, ptr @g_tokens, align 8
  br label %tloop

tloop:
  %ti = phi i64 [ 0, %tok_alloc ], [ %tin, %tloop ]
  %tp = getelementptr inbounds i8, ptr %txt, i64 %ti
  %tc = load i8, ptr %tp, align 1
  %tcu = zext i8 %tc to i64
  %mp = getelementptr inbounds [256 x i8], ptr @g_c2i, i64 0, i64 %tcu
  %tid = load i8, ptr %mp, align 1
  %dp = getelementptr inbounds i8, ptr %tbuf, i64 %ti
  store i8 %tid, ptr %dp, align 1
  %tin = add nuw nsw i64 %ti, 1
  %td = icmp eq i64 %tin, %len
  br i1 %td, label %init_w, label %tloop

init_w:
  ; Deterministic xorshift64 weight init (scale ~ 0.08)
  call void @fill_rand_f32(ptr %emb, i64 2080, i64 1337, float 0x3FB99999A0000000)
  call void @fill_rand_f32(ptr %w1,  i64 16384, i64 4242, float 0x3FB47AE140000000)
  call void @fill_rand_f32(ptr %w2,  i64 8320,  i64 9001, float 0x3FB47AE140000000)
  ret void
}

define internal void @fill_rand_f32(ptr %dst, i64 %n, i64 %seed, float %scale) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %in, %lp ]
  %s = phi i64 [ %seed, %entry ], [ %s3, %lp ]
  %x1 = shl i64 %s, 13
  %s1 = xor i64 %s, %x1
  %x2 = lshr i64 %s1, 7
  %s2 = xor i64 %s1, %x2
  %x3 = shl i64 %s2, 17
  %s3 = xor i64 %s2, %x3
  %m = and i64 %s3, 65535
  %mf = sitofp i64 %m to float
  %u = fdiv float %mf, 32768.0
  %c = fsub float %u, 1.0
  %v = fmul float %c, %scale
  %p = getelementptr inbounds float, ptr %dst, i64 %i
  store float %v, ptr %p, align 4
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %n
  br i1 %d, label %dn, label %lp
dn:
  ret void
}

; V-MAKE-BATCH ( start-pos idx-ptr B -- )
define internal void @kern_make_batch(i64 %start, ptr %idxp, i64 %B) {
entry:
  %clen = load i64, ptr @g_corpus_len, align 8
  %lim = sub i64 %clen, 16
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %in, %lp ]
  %raw = add i64 %start, %i
  %pos = urem i64 %raw, %lim
  %p4 = add i64 %pos, 4
  %p32 = trunc i64 %p4 to i32
  %dp = getelementptr inbounds i32, ptr %idxp, i64 %i
  store i32 %p32, ptr %dp, align 4
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %B
  br i1 %d, label %dn, label %lp
dn:
  ret void
}

; V-CTX-EMB-FWD ( emb idxp X B E -- ) gathers 4 context tokens per batch item
define internal void @kern_ctx_emb_fwd(ptr readonly %emb, ptr readonly %idxp, ptr writeonly %X, i64 %B, i64 %E) {
entry:
  %toks = load ptr, ptr @g_tokens, align 8
  %din = shl i64 %E, 2
  br label %bloop
bloop:
  %b = phi i64 [ 0, %entry ], [ %bn, %bend ]
  %ip = getelementptr inbounds i32, ptr %idxp, i64 %b
  %pos32 = load i32, ptr %ip, align 4
  %pos = zext i32 %pos32 to i64
  %xbase = mul i64 %b, %din
  br label %cloop
cloop:
  %c = phi i64 [ 0, %bloop ], [ %cn, %cloop ]
  %off = sub i64 4, %c
  %tp = sub i64 %pos, %off
  %tkp = getelementptr inbounds i8, ptr %toks, i64 %tp
  %tk8 = load i8, ptr %tkp, align 1
  %tk = zext i8 %tk8 to i64
  %eo = mul i64 %tk, %E
  %src = getelementptr inbounds float, ptr %emb, i64 %eo
  %co = mul i64 %c, %E
  %xo = add i64 %xbase, %co
  %dst = getelementptr inbounds float, ptr %X, i64 %xo
  %bytes = shl i64 %E, 2
  %ig = call ptr @memcpy(ptr %dst, ptr %src, i64 %bytes)
  %cn = add nuw nsw i64 %c, 1
  %cd = icmp eq i64 %cn, 4
  br i1 %cd, label %bend, label %cloop
bend:
  %bn = add nuw nsw i64 %b, 1
  %bd = icmp eq i64 %bn, %B
  br i1 %bd, label %dn, label %bloop
dn:
  ret void
}

; V-CTX-EMB-BWD ( dX idxp dEMB B E -- )
define internal void @kern_ctx_emb_bwd(ptr readonly %dX, ptr readonly %idxp, ptr %dEMB, i64 %B, i64 %E) {
entry:
  %toks = load ptr, ptr @g_tokens, align 8
  %din = shl i64 %E, 2
  br label %bloop
bloop:
  %b = phi i64 [ 0, %entry ], [ %bn, %bend ]
  %ip = getelementptr inbounds i32, ptr %idxp, i64 %b
  %pos32 = load i32, ptr %ip, align 4
  %pos = zext i32 %pos32 to i64
  %xbase = mul i64 %b, %din
  br label %cloop
cloop:
  %c = phi i64 [ 0, %bloop ], [ %cn, %cend ]
  %off = sub i64 4, %c
  %tp = sub i64 %pos, %off
  %tkp = getelementptr inbounds i8, ptr %toks, i64 %tp
  %tk8 = load i8, ptr %tkp, align 1
  %tk = zext i8 %tk8 to i64
  %eo = mul i64 %tk, %E
  %dst = getelementptr inbounds float, ptr %dEMB, i64 %eo
  %co = mul i64 %c, %E
  %xo = add i64 %xbase, %co
  %src = getelementptr inbounds float, ptr %dX, i64 %xo
  br label %eloop
eloop:
  %e = phi i64 [ 0, %cloop ], [ %en, %eloop ]
  %sp = getelementptr inbounds float, ptr %src, i64 %e
  %dp = getelementptr inbounds float, ptr %dst, i64 %e
  %sv = load <8 x float>, ptr %sp, align 4
  %dv = load <8 x float>, ptr %dp, align 4
  %nv = fadd <8 x float> %dv, %sv
  store <8 x float> %nv, ptr %dp, align 4
  %en = add nuw nsw i64 %e, 8
  %ed = icmp eq i64 %en, %E
  br i1 %ed, label %cend, label %eloop
cend:
  %cn = add nuw nsw i64 %c, 1
  %cd = icmp eq i64 %cn, 4
  br i1 %cd, label %bend, label %cloop
bend:
  %bn = add nuw nsw i64 %b, 1
  %bd = icmp eq i64 %bn, %B
  br i1 %bd, label %dn, label %bloop
dn:
  ret void
}

; V-SGEMM-NT: 4-col-blocked AVX2+FMA C[M, N] = A[M, K] @ B[N, K]^T (K multiple of 8)
define internal void @kern_sgemm_nt(ptr noalias readonly %A, ptr noalias readonly %B, ptr noalias writeonly %C, i64 %M, i64 %N, i64 %K) {
entry:
  br label %mloop
mloop:
  %m = phi i64 [ 0, %entry ], [ %mn, %mend ]
  %ao = mul i64 %m, %K
  %co = mul i64 %m, %N
  br label %nloop
nloop:
  %n = phi i64 [ 0, %mloop ], [ %nn, %nnext ]
  %n_done = icmp sge i64 %n, %N
  br i1 %n_done, label %mend, label %chk4
chk4:
  %n4 = add nuw nsw i64 %n, 4
  %has4 = icmp sle i64 %n4, %N
  br i1 %has4, label %k4_pre, label %k1_pre
k4_pre:
  %bo0 = mul i64 %n, %K
  %bo1 = add i64 %bo0, %K
  %bo2 = add i64 %bo1, %K
  %bo3 = add i64 %bo2, %K
  br label %k4loop
k4loop:
  %k = phi i64 [ 0, %k4_pre ], [ %kn, %k4loop ]
  %c0 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c0n, %k4loop ]
  %c1 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c1n, %k4loop ]
  %c2 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c2n, %k4loop ]
  %c3 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c3n, %k4loop ]
  %ak = add i64 %ao, %k
  %ap = getelementptr inbounds float, ptr %A, i64 %ak
  %av = load <8 x float>, ptr %ap, align 4
  %bk0 = add i64 %bo0, %k
  %bk1 = add i64 %bo1, %k
  %bk2 = add i64 %bo2, %k
  %bk3 = add i64 %bo3, %k
  %bp0 = getelementptr inbounds float, ptr %B, i64 %bk0
  %bp1 = getelementptr inbounds float, ptr %B, i64 %bk1
  %bp2 = getelementptr inbounds float, ptr %B, i64 %bk2
  %bp3 = getelementptr inbounds float, ptr %B, i64 %bk3
  %bv0 = load <8 x float>, ptr %bp0, align 4
  %bv1 = load <8 x float>, ptr %bp1, align 4
  %bv2 = load <8 x float>, ptr %bp2, align 4
  %bv3 = load <8 x float>, ptr %bp3, align 4
  %c0n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv0, <8 x float> %c0)
  %c1n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv1, <8 x float> %c1)
  %c2n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv2, <8 x float> %c2)
  %c3n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv3, <8 x float> %c3)
  %kn = add nuw nsw i64 %k, 8
  %kd = icmp eq i64 %kn, %K
  br i1 %kd, label %k4store, label %k4loop
k4store:
  %s0 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c0n)
  %s1 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c1n)
  %s2 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c2n)
  %s3 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c3n)
  %ci0 = add i64 %co, %n
  %cp0 = getelementptr inbounds float, ptr %C, i64 %ci0
  %cp1 = getelementptr inbounds float, ptr %cp0, i64 1
  %cp2 = getelementptr inbounds float, ptr %cp0, i64 2
  %cp3 = getelementptr inbounds float, ptr %cp0, i64 3
  store float %s0, ptr %cp0, align 4
  store float %s1, ptr %cp1, align 4
  store float %s2, ptr %cp2, align 4
  store float %s3, ptr %cp3, align 4
  br label %nnext
k1_pre:
  %bo_s = mul i64 %n, %K
  br label %k1loop
k1loop:
  %ks = phi i64 [ 0, %k1_pre ], [ %ksn, %k1loop ]
  %cs = phi <8 x float> [ zeroinitializer, %k1_pre ], [ %csn, %k1loop ]
  %aks = add i64 %ao, %ks
  %bks = add i64 %bo_s, %ks
  %aps = getelementptr inbounds float, ptr %A, i64 %aks
  %bps = getelementptr inbounds float, ptr %B, i64 %bks
  %avs = load <8 x float>, ptr %aps, align 4
  %bvs = load <8 x float>, ptr %bps, align 4
  %csn = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %avs, <8 x float> %bvs, <8 x float> %cs)
  %ksn = add nuw nsw i64 %ks, 8
  %ksd = icmp eq i64 %ksn, %K
  br i1 %ksd, label %k1store, label %k1loop
k1store:
  %ss = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %csn)
  %cis = add i64 %co, %n
  %cps = getelementptr inbounds float, ptr %C, i64 %cis
  store float %ss, ptr %cps, align 4
  %n1 = add nuw nsw i64 %n, 1
  br label %nnext
nnext:
  %nn = phi i64 [ %n4, %k4store ], [ %n1, %k1store ]
  br label %nloop
mend:
  %mn = add nuw nsw i64 %m, 1
  %md = icmp eq i64 %mn, %M
  br i1 %md, label %dn, label %mloop
dn:
  ret void
}


; V-SGEMM-NT-SILU: Fused 4-col-blocked AVX2+FMA C_z = A @ B^T and C_h = silu(C_z) in one register epilogue!
define internal void @kern_sgemm_nt_silu(ptr noalias readonly %A, ptr noalias readonly %B, ptr noalias writeonly %Cz, ptr noalias writeonly %Ch, i64 %M, i64 %N, i64 %K) {
entry:
  br label %mloop
mloop:
  %m = phi i64 [ 0, %entry ], [ %mn, %mend ]
  %ao = mul i64 %m, %K
  %co = mul i64 %m, %N
  br label %nloop
nloop:
  %n = phi i64 [ 0, %mloop ], [ %n4, %k4store ]
  %n_done = icmp sge i64 %n, %N
  br i1 %n_done, label %mend, label %k4_pre
k4_pre:
  %bo0 = mul i64 %n, %K
  %bo1 = add i64 %bo0, %K
  %bo2 = add i64 %bo1, %K
  %bo3 = add i64 %bo2, %K
  br label %k4loop
k4loop:
  %k = phi i64 [ 0, %k4_pre ], [ %kn, %k4loop ]
  %c0 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c0n, %k4loop ]
  %c1 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c1n, %k4loop ]
  %c2 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c2n, %k4loop ]
  %c3 = phi <8 x float> [ zeroinitializer, %k4_pre ], [ %c3n, %k4loop ]
  %ak = add i64 %ao, %k
  %ap = getelementptr inbounds float, ptr %A, i64 %ak
  %av = load <8 x float>, ptr %ap, align 4
  %bk0 = add i64 %bo0, %k
  %bk1 = add i64 %bo1, %k
  %bk2 = add i64 %bo2, %k
  %bk3 = add i64 %bo3, %k
  %bp0 = getelementptr inbounds float, ptr %B, i64 %bk0
  %bp1 = getelementptr inbounds float, ptr %B, i64 %bk1
  %bp2 = getelementptr inbounds float, ptr %B, i64 %bk2
  %bp3 = getelementptr inbounds float, ptr %B, i64 %bk3
  %bv0 = load <8 x float>, ptr %bp0, align 4
  %bv1 = load <8 x float>, ptr %bp1, align 4
  %bv2 = load <8 x float>, ptr %bp2, align 4
  %bv3 = load <8 x float>, ptr %bp3, align 4
  %c0n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv0, <8 x float> %c0)
  %c1n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv1, <8 x float> %c1)
  %c2n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv2, <8 x float> %c2)
  %c3n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %av, <8 x float> %bv3, <8 x float> %c3)
  %kn = add nuw nsw i64 %k, 8
  %kd = icmp eq i64 %kn, %K
  br i1 %kd, label %k4store, label %k4loop
k4store:
  %s0 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c0n)
  %s1 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c1n)
  %s2 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c2n)
  %s3 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %c3n)
  %ci0 = add i64 %co, %n
  %zp0 = getelementptr inbounds float, ptr %Cz, i64 %ci0
  %zp1 = getelementptr inbounds float, ptr %zp0, i64 1
  %zp2 = getelementptr inbounds float, ptr %zp0, i64 2
  %zp3 = getelementptr inbounds float, ptr %zp0, i64 3
  store float %s0, ptr %zp0, align 4
  store float %s1, ptr %zp1, align 4
  store float %s2, ptr %zp2, align 4
  store float %s3, ptr %zp3, align 4
  ; Fused SiLU while s0..s3 are hot in registers!
  %ns0 = fneg float %s0
  %e0 = call float @expf(float %ns0)
  %d0 = fadd float 1.0, %e0
  %h0 = fdiv float %s0, %d0
  %ns1 = fneg float %s1
  %e1 = call float @expf(float %ns1)
  %d1 = fadd float 1.0, %e1
  %h1 = fdiv float %s1, %d1
  %ns2 = fneg float %s2
  %e2 = call float @expf(float %ns2)
  %d2 = fadd float 1.0, %e2
  %h2 = fdiv float %s2, %d2
  %ns3 = fneg float %s3
  %e3 = call float @expf(float %ns3)
  %d3 = fadd float 1.0, %e3
  %h3 = fdiv float %s3, %d3
  %hp0 = getelementptr inbounds float, ptr %Ch, i64 %ci0
  %hp1 = getelementptr inbounds float, ptr %hp0, i64 1
  %hp2 = getelementptr inbounds float, ptr %hp0, i64 2
  %hp3 = getelementptr inbounds float, ptr %hp0, i64 3
  store float %h0, ptr %hp0, align 4
  store float %h1, ptr %hp1, align 4
  store float %h2, ptr %hp2, align 4
  store float %h3, ptr %hp3, align 4
  %n4 = add nuw nsw i64 %n, 4
  br label %nloop
mend:
  %mn = add nuw nsw i64 %m, 1
  %md = icmp eq i64 %mn, %M
  br i1 %md, label %dn, label %mloop
dn:
  ret void
}

; V-SGEMM-TN: C[M, N] = A[K, M]^T @ B[K, N]  (AVX2+FMA, N multiple of 8)
define internal void @kern_sgemm_tn(ptr noalias readonly %A, ptr noalias readonly %B, ptr noalias writeonly %C, i64 %M, i64 %N, i64 %K) {
entry:
  %sz = mul i64 %M, %N
  %szb = shl i64 %sz, 2
  %ig = call ptr @memset(ptr %C, i32 0, i64 %szb)
  br label %kloop
kloop:
  %k = phi i64 [ 0, %entry ], [ %kn, %kend ]
  %ao = mul i64 %k, %M
  %bo = mul i64 %k, %N
  br label %mloop
mloop:
  %m = phi i64 [ 0, %kloop ], [ %mn, %mend ]
  %am = add i64 %ao, %m
  %ap = getelementptr inbounds float, ptr %A, i64 %am
  %av = load float, ptr %ap, align 4
  %ai = insertelement <8 x float> poison, float %av, i64 0
  %avv = shufflevector <8 x float> %ai, <8 x float> poison, <8 x i32> zeroinitializer
  %co = mul i64 %m, %N
  br label %nloop
nloop:
  %n = phi i64 [ 0, %mloop ], [ %nn, %nloop ]
  %bn = add i64 %bo, %n
  %cn = add i64 %co, %n
  %bp = getelementptr inbounds float, ptr %B, i64 %bn
  %cp = getelementptr inbounds float, ptr %C, i64 %cn
  %bv = load <8 x float>, ptr %bp, align 4
  %cv = load <8 x float>, ptr %cp, align 4
  %cvn = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %avv, <8 x float> %bv, <8 x float> %cv)
  store <8 x float> %cvn, ptr %cp, align 4
  %nn = add nuw nsw i64 %n, 8
  %nd = icmp eq i64 %nn, %N
  br i1 %nd, label %mend, label %nloop
mend:
  %mn = add nuw nsw i64 %m, 1
  %md = icmp eq i64 %mn, %M
  br i1 %md, label %kend, label %mloop
kend:
  %kn = add nuw nsw i64 %k, 1
  %kd = icmp eq i64 %kn, %K
  br i1 %kd, label %dn, label %kloop
dn:
  ret void
}

; V-SGEMM-NN: C[M, N] = A[M, K] @ B[K, N]  (AVX2+FMA, N multiple of 8)
define internal void @kern_sgemm_nn(ptr noalias readonly %A, ptr noalias readonly %B, ptr noalias writeonly %C, i64 %M, i64 %N, i64 %K) {
entry:
  %sz = mul i64 %M, %N
  %szb = shl i64 %sz, 2
  %ig = call ptr @memset(ptr %C, i32 0, i64 %szb)
  br label %mloop
mloop:
  %m = phi i64 [ 0, %entry ], [ %mn, %mend ]
  %ao = mul i64 %m, %K
  %co = mul i64 %m, %N
  br label %kloop
kloop:
  %k = phi i64 [ 0, %mloop ], [ %kn, %kend ]
  %ak = add i64 %ao, %k
  %ap = getelementptr inbounds float, ptr %A, i64 %ak
  %av = load float, ptr %ap, align 4
  %ai = insertelement <8 x float> poison, float %av, i64 0
  %avv = shufflevector <8 x float> %ai, <8 x float> poison, <8 x i32> zeroinitializer
  %bo = mul i64 %k, %N
  br label %nloop
nloop:
  %n = phi i64 [ 0, %kloop ], [ %nn, %nloop ]
  %bn = add i64 %bo, %n
  %cn = add i64 %co, %n
  %bp = getelementptr inbounds float, ptr %B, i64 %bn
  %cp = getelementptr inbounds float, ptr %C, i64 %cn
  %bv = load <8 x float>, ptr %bp, align 4
  %cv = load <8 x float>, ptr %cp, align 4
  %cvn = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %avv, <8 x float> %bv, <8 x float> %cv)
  store <8 x float> %cvn, ptr %cp, align 4
  %nn = add nuw nsw i64 %n, 8
  %nd = icmp eq i64 %nn, %N
  br i1 %nd, label %kend, label %nloop
kend:
  %kn = add nuw nsw i64 %k, 1
  %kd = icmp eq i64 %kn, %K
  br i1 %kd, label %mend, label %kloop
mend:
  %mn = add nuw nsw i64 %m, 1
  %md = icmp eq i64 %mn, %M
  br i1 %md, label %dn, label %mloop
dn:
  ret void
}

; V-SILU-FWD ( z out n -- )
define internal void @kern_silu_fwd(ptr readonly %z, ptr writeonly %out, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %in, %lp ]
  %zp = getelementptr inbounds float, ptr %z, i64 %i
  %op = getelementptr inbounds float, ptr %out, i64 %i
  %zv = load float, ptr %zp, align 4
  %nz = fneg float %zv
  %ex = call float @expf(float %nz)
  %dn = fadd float 1.0, %ex
  %sig = fdiv float 1.0, %dn
  %res = fmul float %zv, %sig
  store float %res, ptr %op, align 4
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %n
  br i1 %d, label %ret_l, label %lp
ret_l:
  ret void
}

; V-SILU-BWD ( z dout dz n -- )  silu'(z) = sig * (1 + z * (1 - sig))
define internal void @kern_silu_bwd(ptr readonly %z, ptr readonly %dout, ptr writeonly %dz, i64 %n) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %in, %lp ]
  %zp = getelementptr inbounds float, ptr %z, i64 %i
  %dp = getelementptr inbounds float, ptr %dout, i64 %i
  %op = getelementptr inbounds float, ptr %dz, i64 %i
  %zv = load float, ptr %zp, align 4
  %dv = load float, ptr %dp, align 4
  %nz = fneg float %zv
  %ex = call float @expf(float %nz)
  %dn = fadd float 1.0, %ex
  %sig = fdiv float 1.0, %dn
  %oms = fsub float 1.0, %sig
  %zoms = fmul float %zv, %oms
  %p1 = fadd float 1.0, %zoms
  %der = fmul float %sig, %p1
  %res = fmul float %dv, %der
  store float %res, ptr %op, align 4
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %n
  br i1 %d, label %ret_l, label %lp
ret_l:
  ret void
}

; V-CE-LOSS-BWD ( logits idxp dlogits B V -- loss_x1e6 )
define internal i64 @kern_ce_loss_bwd(ptr readonly %logits, ptr readonly %idxp, ptr writeonly %dlogits, i64 %B, i64 %V) {
entry:
  %toks = load ptr, ptr @g_tokens, align 8
  %Bf = sitofp i64 %B to float
  %invB = fdiv float 1.0, %Bf
  br label %bloop
bloop:
  %b = phi i64 [ 0, %entry ], [ %bn, %bend ]
  %loss_sum = phi float [ 0.0, %entry ], [ %loss_n, %bend ]
  %ip = getelementptr inbounds i32, ptr %idxp, i64 %b
  %pos32 = load i32, ptr %ip, align 4
  %pos = zext i32 %pos32 to i64
  %tkp = getelementptr inbounds i8, ptr %toks, i64 %pos
  %tk8 = load i8, ptr %tkp, align 1
  %tgt = zext i8 %tk8 to i64
  %off = mul i64 %b, %V
  %row = getelementptr inbounds float, ptr %logits, i64 %off
  %drow = getelementptr inbounds float, ptr %dlogits, i64 %off
  ; Find max
  br label %mloop
mloop:
  %v1 = phi i64 [ 0, %bloop ], [ %v1n, %mloop ]
  %mx = phi float [ 0xC7EFFFFFE0000000, %bloop ], [ %mxn, %mloop ]
  %rp = getelementptr inbounds float, ptr %row, i64 %v1
  %rv = load float, ptr %rp, align 4
  %gt = fcmp ogt float %rv, %mx
  %mxn = select i1 %gt, float %rv, float %mx
  %v1n = add nuw nsw i64 %v1, 1
  %d1 = icmp eq i64 %v1n, %V
  br i1 %d1, label %eloop, label %mloop
eloop:
  %v2 = phi i64 [ 0, %mloop ], [ %v2n, %eloop ]
  %sm = phi float [ 0.0, %mloop ], [ %smn, %eloop ]
  %rp2 = getelementptr inbounds float, ptr %row, i64 %v2
  %dp2 = getelementptr inbounds float, ptr %drow, i64 %v2
  %rv2 = load float, ptr %rp2, align 4
  %sub = fsub float %rv2, %mxn
  %ex = call float @expf(float %sub)
  store float %ex, ptr %dp2, align 4
  %smn = fadd float %sm, %ex
  %v2n = add nuw nsw i64 %v2, 1
  %d2 = icmp eq i64 %v2n, %V
  br i1 %d2, label %ploop_pre, label %eloop
ploop_pre:
  %inv_sm = fdiv float 1.0, %smn
  %tp_ex = getelementptr inbounds float, ptr %drow, i64 %tgt
  %ex_t = load float, ptr %tp_ex, align 4
  %pt = fmul float %ex_t, %inv_sm
  %ptc = fadd float %pt, 0x3E45798EE0000000 ; 1e-8
  %lg = call float @logf(float %ptc)
  %nl = fneg float %lg
  %loss_n = fadd float %loss_sum, %nl
  br label %ploop
ploop:
  %v3 = phi i64 [ 0, %ploop_pre ], [ %v3n, %ploop ]
  %dp3 = getelementptr inbounds float, ptr %drow, i64 %v3
  %ev3 = load float, ptr %dp3, align 4
  %pr = fmul float %ev3, %inv_sm
  %ist = icmp eq i64 %v3, %tgt
  %sub1 = fsub float %pr, 1.0
  %diff = select i1 %ist, float %sub1, float %pr
  %grad = fmul float %diff, %invB
  store float %grad, ptr %dp3, align 4
  %v3n = add nuw nsw i64 %v3, 1
  %d3 = icmp eq i64 %v3n, %V
  br i1 %d3, label %bend, label %ploop
bend:
  %bn = add nuw nsw i64 %b, 1
  %bd = icmp eq i64 %bn, %B
  br i1 %bd, label %done, label %bloop
done:
  %avg = fmul float %loss_n, %invB
  %sc = fmul float %avg, 1000000.0
  %res = fptosi float %sc to i64
  ret i64 %res
}

; V-ADAMW ( param grad m v n lr_x1e6 wd_x1e6 step -- )
define internal void @kern_adamw(ptr %p, ptr readonly %g, ptr %m, ptr %v, i64 %n, i64 %lr_i, i64 %wd_i, i64 %step) {
entry:
  %lrf = sitofp i64 %lr_i to float
  %lr = fdiv float %lrf, 1000000.0
  %wdf = sitofp i64 %wd_i to float
  %wd = fdiv float %wdf, 1000000.0
  %st_d = sitofp i64 %step to double
  %b1t = call double @pow(double 9.000000e-01, double %st_d)
  %b2t = call double @pow(double 9.990000e-01, double %st_d)
  %c1d = fsub double 1.0, %b1t
  %c2d = fsub double 1.0, %b2t
  %c1 = fptrunc double %c1d to float
  %c2 = fptrunc double %c2d to float
  %inv_c1 = fdiv float 1.0, %c1
  %inv_c2 = fdiv float 1.0, %c2
  %lrwd = fmul float %lr, %wd
  %dec = fsub float 1.0, %lrwd
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %in, %lp ]
  %pp = getelementptr inbounds float, ptr %p, i64 %i
  %gp = getelementptr inbounds float, ptr %g, i64 %i
  %mp = getelementptr inbounds float, ptr %m, i64 %i
  %vp = getelementptr inbounds float, ptr %v, i64 %i
  %pv = load float, ptr %pp, align 4
  %gv = load float, ptr %gp, align 4
  %mv = load float, ptr %mp, align 4
  %vv = load float, ptr %vp, align 4
  ; m = 0.9*m + 0.1*g
  %m1 = fmul float %mv, 0x3FECCCCCC0000000
  %m2 = fmul float %gv, 0x3FB99999A0000000
  %mn = fadd float %m1, %m2
  store float %mn, ptr %mp, align 4
  ; v = 0.999*v + 0.001*g*g
  %gg = fmul float %gv, %gv
  %v1 = fmul float %vv, 0x3FEFF7CEE0000000
  %v2 = fmul float %gg, 0x3F50624DE0000000
  %vn = fadd float %v1, %v2
  store float %vn, ptr %vp, align 4
  %mh = fmul float %mn, %inv_c1
  %vh = fmul float %vn, %inv_c2
  %sq = call float @sqrtf(float %vh)
  %den = fadd float %sq, 0x3E45798EE0000000
  %upd = fdiv float %mh, %den
  %step_u = fmul float %lr, %upd
  %pdec = fmul float %pv, %dec
  %pn = fsub float %pdec, %step_u
  store float %pn, ptr %pp, align 4
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %n
  br i1 %d, label %dn, label %lp
dn:
  ret void
}

; Helper: FP64 cross-entropy loss for exact central finite-difference gradient checking
define internal double @kern_ce_loss_f64(ptr readonly %logits, ptr readonly %idxp, i64 %B, i64 %V) {
entry:
  %toks = load ptr, ptr @g_tokens, align 8
  %Bd = sitofp i64 %B to double
  br label %bloop
bloop:
  %b = phi i64 [ 0, %entry ], [ %bn, %bend ]
  %lsum = phi double [ 0.0, %entry ], [ %lsum_n, %bend ]
  %ip = getelementptr inbounds i32, ptr %idxp, i64 %b
  %pos32 = load i32, ptr %ip, align 4
  %pos = zext i32 %pos32 to i64
  %tkp = getelementptr inbounds i8, ptr %toks, i64 %pos
  %tk8 = load i8, ptr %tkp, align 1
  %tgt = zext i8 %tk8 to i64
  %off = mul i64 %b, %V
  %row = getelementptr inbounds float, ptr %logits, i64 %off
  br label %mloop
mloop:
  %v1 = phi i64 [ 0, %bloop ], [ %v1n, %mloop ]
  %mx = phi double [ -1.000000e+30, %bloop ], [ %mxn, %mloop ]
  %rp = getelementptr inbounds float, ptr %row, i64 %v1
  %rvf = load float, ptr %rp, align 4
  %rv = fpext float %rvf to double
  %gt = fcmp ogt double %rv, %mx
  %mxn = select i1 %gt, double %rv, double %mx
  %v1n = add nuw nsw i64 %v1, 1
  %d1 = icmp eq i64 %v1n, %V
  br i1 %d1, label %eloop, label %mloop
eloop:
  %v2 = phi i64 [ 0, %mloop ], [ %v2n, %eloop ]
  %sm = phi double [ 0.0, %mloop ], [ %smn, %eloop ]
  %rp2 = getelementptr inbounds float, ptr %row, i64 %v2
  %rvf2 = load float, ptr %rp2, align 4
  %rv2 = fpext float %rvf2 to double
  %df = fsub double %rv2, %mxn
  %ex = call double @exp(double %df)
  %smn = fadd double %sm, %ex
  %v2n = add nuw nsw i64 %v2, 1
  %d2 = icmp eq i64 %v2n, %V
  br i1 %d2, label %bend, label %eloop
bend:
  %tp = getelementptr inbounds float, ptr %row, i64 %tgt
  %tvf = load float, ptr %tp, align 4
  %tv = fpext float %tvf to double
  %lse = call double @log(double %smn)
  %logz = fadd double %mxn, %lse
  %loss_i = fsub double %logz, %tv
  %lsum_n = fadd double %lsum, %loss_i
  %bn = add nuw nsw i64 %b, 1
  %bd = icmp eq i64 %bn, %B
  br i1 %bd, label %done, label %bloop
done:
  %avg = fdiv double %lsum_n, %Bd
  ret double %avg
}

; V-GRAD-CHECK: compares analytical dW2 vs central finite-difference numerical grad on 16 params -> cosine * 1e7
define internal i64 @kern_grad_check(ptr %emb, ptr %w1, ptr %w2, ptr %X, ptr %Z1, ptr %H1, ptr %LOG, ptr %DLOG, ptr %GW2, ptr %idxp) {
entry:
  call void @kern_make_batch(i64 0, ptr %idxp, i64 8)
  call void @kern_ctx_emb_fwd(ptr %emb, ptr %idxp, ptr %X, i64 8, i64 32)
  call void @kern_sgemm_nt(ptr %X, ptr %w1, ptr %Z1, i64 8, i64 128, i64 128)
  call void @kern_silu_fwd(ptr %Z1, ptr %H1, i64 1024)
  call void @kern_sgemm_nt(ptr %H1, ptr %w2, ptr %LOG, i64 8, i64 65, i64 128)
  %ig_l = call i64 @kern_ce_loss_bwd(ptr %LOG, ptr %idxp, ptr %DLOG, i64 8, i64 65)
  call void @kern_sgemm_tn(ptr %DLOG, ptr %H1, ptr %GW2, i64 65, i64 128, i64 8)
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %in, %lp ]
  %dot = phi double [ 0.0, %entry ], [ %dotn, %lp ]
  %na = phi double [ 0.0, %entry ], [ %nan, %lp ]
  %nb = phi double [ 0.0, %entry ], [ %nbn, %lp ]
  %idx = mul i64 %i, 37
  %wp = getelementptr inbounds float, ptr %w2, i64 %idx
  %orig = load float, ptr %wp, align 4
  %wp_p = fadd float %orig, 0x3F60624DE0000000 ; +2e-3
  store float %wp_p, ptr %wp, align 4
  call void @kern_sgemm_nt(ptr %H1, ptr %w2, ptr %LOG, i64 8, i64 65, i64 128)
  %lp_d = call double @kern_ce_loss_f64(ptr %LOG, ptr %idxp, i64 8, i64 65)
  %wp_m = fsub float %orig, 0x3F60624DE0000000 ; -2e-3
  store float %wp_m, ptr %wp, align 4
  call void @kern_sgemm_nt(ptr %H1, ptr %w2, ptr %LOG, i64 8, i64 65, i64 128)
  %lm_d = call double @kern_ce_loss_f64(ptr %LOG, ptr %idxp, i64 8, i64 65)
  store float %orig, ptr %wp, align 4
  %wp_pd = fpext float %wp_p to double
  %wp_md = fpext float %wp_m to double
  %h2 = fsub double %wp_pd, %wp_md
  %diff = fsub double %lp_d, %lm_d
  %numg = fdiv double %diff, %h2
  %agp = getelementptr inbounds float, ptr %GW2, i64 %idx
  %agf = load float, ptr %agp, align 4
  %agd = fpext float %agf to double
  %ab = fmul double %agd, %numg
  %aa = fmul double %agd, %agd
  %bb = fmul double %numg, %numg
  %dotn = fadd double %dot, %ab
  %nan = fadd double %na, %aa
  %nbn = fadd double %nb, %bb
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, 16
  br i1 %d, label %dn, label %lp
dn:
  %sa = call double @sqrt(double %nan)
  %sb = call double @sqrt(double %nbn)
  %den = fmul double %sa, %sb
  %cos = fdiv double %dotn, %den
  %sc = fmul double %cos, 1.000000e+07
  %res = fptosi double %sc to i64
  ret i64 %res
}

; REPORT-TRAIN: prints summary, UTF-8 Braille loss curve (80x6), and 80-char Shakespeare sample
define internal void @kern_report_train(i64 %ns, i64 %ls, i64 %le, i64 %gcos, ptr %hist, i64 %steps, ptr %emb, ptr %w1, ptr %w2) {
entry:
  %lsd = sitofp i64 %ls to double
  %lsf = fdiv double %lsd, 1.000000e+06
  %led = sitofp i64 %le to double
  %lef = fdiv double %led, 1.000000e+06
  %gcd = sitofp i64 %gcos to double
  %gcf = fdiv double %gcd, 1.000000e+07
  %nsd = sitofp i64 %ns to double
  %sec = fdiv double %nsd, 1.000000e+09
  %toks = mul i64 %steps, 64
  %tokd = sitofp i64 %toks to double
  %tps = fdiv double %tokd, %sec
  %ig1 = call i32 (ptr, ...) @printf(ptr @str_tr_hdr, i64 %steps, double %lsf, double %lef, double %gcf, double %tps, double %sec)

  ; Render 80-col x 6-row UTF-8 Braille loss curve
  %ig2 = call i32 (ptr, ...) @printf(ptr @str_tr_top)
  br label %rloop

rloop:
  %row = phi i64 [ 0, %entry ], [ %rown, %rend ]
  %ig3 = call i32 @putchar(i32 124) ; '|'
  %ig4 = call i32 @putchar(i32 32)
  br label %cloop

cloop:
  %col = phi i64 [ 0, %rloop ], [ %coln, %cloop ]
  ; Map col (0..78) -> step index (0..steps-1)
  %sidx = mul i64 %col, %steps
  %si = udiv i64 %sidx, 79
  %hp = getelementptr inbounds i32, ptr %hist, i64 %si
  %hv = load i32, ptr %hp, align 4
  ; Map loss [1.8 .. 4.3] -> row [5 .. 0]
  %hv64 = sext i32 %hv to i64
  %cl1 = sub i64 4300000, %hv64
  %cl2 = mul i64 %cl1, 6
  %lrow = sdiv i64 %cl2, 2500000
  %eq = icmp eq i64 %lrow, %row
  ; Emit UTF-8 Braille U+28FF (0xE2 0xA3 0xBF) or middle dot / space
  %b2 = select i1 %eq, i32 163, i32 160
  %b3 = select i1 %eq, i32 191, i32 128
  %ig5 = call i32 @putchar(i32 226)
  %ig6 = call i32 @putchar(i32 %b2)
  %ig7 = call i32 @putchar(i32 %b3)
  %coln = add nuw nsw i64 %col, 1
  %cd = icmp eq i64 %coln, 79
  br i1 %cd, label %rend, label %cloop

rend:
  %ig8 = call i32 @putchar(i32 32)
  %ig9 = call i32 @putchar(i32 124)
  %ig10 = call i32 @putchar(i32 10)
  %rown = add nuw nsw i64 %row, 1
  %rd = icmp eq i64 %rown, 6
  br i1 %rd, label %bot, label %rloop

bot:
  %ig11 = call i32 (ptr, ...) @printf(ptr @str_tr_bot)
  %ig12 = call i32 (ptr, ...) @printf(ptr @str_tr_smp)
  %ig13 = call i32 @putchar(i32 10)
  ; Generate 64 greedy characters starting from "ROME"
  %ctx = alloca [4 x i8], align 4
  %toks_g = load ptr, ptr @g_tokens, align 8
  %ig_cp = call ptr @memcpy(ptr %ctx, ptr %toks_g, i64 4)
  %xbuf = alloca [128 x float], align 16
  %zbuf = alloca [128 x float], align 16
  %hbuf = alloca [128 x float], align 16
  %lbuf = alloca [65 x float], align 16
  br label %gloop

gloop:
  %gi = phi i64 [ 0, %bot ], [ %gin, %gloop_end ]
  ; Gather 4 context embeddings
  br label %eclp
eclp:
  %ec = phi i64 [ 0, %gloop ], [ %ecn, %eclp ]
  %cp_g = getelementptr inbounds [4 x i8], ptr %ctx, i64 0, i64 %ec
  %tk_g = load i8, ptr %cp_g, align 1
  %tku = zext i8 %tk_g to i64
  %eo = mul i64 %tku, 32
  %src_e = getelementptr inbounds float, ptr %emb, i64 %eo
  %xo = mul i64 %ec, 32
  %dst_x = getelementptr inbounds float, ptr %xbuf, i64 %xo
  %ig_e = call ptr @memcpy(ptr %dst_x, ptr %src_e, i64 128)
  %ecn = add nuw nsw i64 %ec, 1
  %ecd = icmp eq i64 %ecn, 4
  br i1 %ecd, label %g_fwd, label %eclp

g_fwd:
  call void @kern_sgemm_nt(ptr %xbuf, ptr %w1, ptr %zbuf, i64 1, i64 128, i64 128)
  call void @kern_silu_fwd(ptr %zbuf, ptr %hbuf, i64 128)
  call void @kern_sgemm_nt(ptr %hbuf, ptr %w2, ptr %lbuf, i64 1, i64 65, i64 128)
  ; Argmax over 65 chars
  br label %amlp
amlp:
  %ai = phi i64 [ 0, %g_fwd ], [ %ain, %amlp ]
  %bi = phi i64 [ 0, %g_fwd ], [ %bin, %amlp ]
  %bv = phi float [ 0xC7EFFFFFE0000000, %g_fwd ], [ %bvn, %amlp ]
  %lp_a = getelementptr inbounds float, ptr %lbuf, i64 %ai
  %lv_a = load float, ptr %lp_a, align 4
  %gt_a = fcmp ogt float %lv_a, %bv
  %bin = select i1 %gt_a, i64 %ai, i64 %bi
  %bvn = select i1 %gt_a, float %lv_a, float %bv
  %ain = add nuw nsw i64 %ai, 1
  %ad = icmp eq i64 %ain, 65
  br i1 %ad, label %gloop_end, label %amlp

gloop_end:
  %chp = getelementptr inbounds [256 x i8], ptr @g_i2c, i64 0, i64 %bin
  %chv = load i8, ptr %chp, align 1
  %ch32 = zext i8 %chv to i32
  %ig_p = call i32 @putchar(i32 %ch32)
  ; Shift ctx left and append bin
  %c1p = getelementptr inbounds [4 x i8], ptr %ctx, i64 0, i64 1
  %c2p = getelementptr inbounds [4 x i8], ptr %ctx, i64 0, i64 2
  %c3p = getelementptr inbounds [4 x i8], ptr %ctx, i64 0, i64 3
  %v1c = load i8, ptr %c1p, align 1
  %v2c = load i8, ptr %c2p, align 1
  %v3c = load i8, ptr %c3p, align 1
  store i8 %v1c, ptr %ctx, align 1
  store i8 %v2c, ptr %c1p, align 1
  store i8 %v3c, ptr %c2p, align 1
  %bin8 = trunc i64 %bin to i8
  store i8 %bin8, ptr %c3p, align 1
  %gin = add nuw nsw i64 %gi, 1
  %gd = icmp eq i64 %gin, 64
  br i1 %gd, label %done_r, label %gloop

done_r:
  %ig_nl = call i32 @putchar(i32 10)
  ret void
}

; ============================================================================
; SECTION 2: Helpers (Timing, qsort comparator, String, Dictionary)
; ============================================================================

; CLOCK_MONOTONIC_RAW on macOS Darwin = 4
define internal i64 @get_now_ns() alwaysinline {
  %ts = alloca [2 x i64], align 8
  %rc = call i32 @clock_gettime(i32 4, ptr %ts)
  %sec = load i64, ptr %ts, align 8
  %nsp = getelementptr inbounds i64, ptr %ts, i64 1
  %nsec = load i64, ptr %nsp, align 8
  %sec_ns = mul i64 %sec, 1000000000
  %total = add i64 %sec_ns, %nsec
  ret i64 %total
}

define internal i32 @cmp_u64(ptr %a, ptr %b) {
  %x = load i64, ptr %a, align 8
  %y = load i64, ptr %b, align 8
  %gt = icmp ugt i64 %x, %y
  %lt = icmp ult i64 %x, %y
  %r1 = zext i1 %gt to i32
  %r2 = zext i1 %lt to i32
  %res = sub i32 %r1, %r2
  ret i32 %res
}

; Case-insensitive ASCII string equality (returns 1 if equal, 0 otherwise)
define internal i1 @streq_ci(ptr %a, ptr %b) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %i.next, %cont ]
  %pa = getelementptr inbounds i8, ptr %a, i64 %i
  %pb = getelementptr inbounds i8, ptr %b, i64 %i
  %ca = load i8, ptr %pa, align 1
  %cb = load i8, ptr %pb, align 1
  ; uppercase ca
  %a_lo = icmp uge i8 %ca, 97
  %a_hi = icmp ule i8 %ca, 122
  %a_is = and i1 %a_lo, %a_hi
  %ca_u = sub i8 %ca, 32
  %ua = select i1 %a_is, i8 %ca_u, i8 %ca
  ; uppercase cb
  %b_lo = icmp uge i8 %cb, 97
  %b_hi = icmp ule i8 %cb, 122
  %b_is = and i1 %b_lo, %b_hi
  %cb_u = sub i8 %cb, 32
  %ub = select i1 %b_is, i8 %cb_u, i8 %cb
  %eq = icmp eq i8 %ua, %ub
  br i1 %eq, label %check_end, label %ret_false

check_end:
  %is_nul = icmp eq i8 %ua, 0
  br i1 %is_nul, label %ret_true, label %cont

cont:
  %i.next = add nuw nsw i64 %i, 1
  br label %loop

ret_true:
  ret i1 true

ret_false:
  ret i1 false
}

; Case-insensitive 32-bit FNV-1a hash for O(1)-compare compact dictionary (replaces 16 KB @dict_names)
define internal i32 @fnv1a_ci(ptr %s) {
entry:
  br label %lp
lp:
  %i = phi i64 [ 0, %entry ], [ %in, %step ]
  %h = phi i32 [ -2128831035, %entry ], [ %hn, %step ]
  %p = getelementptr inbounds i8, ptr %s, i64 %i
  %c = load i8, ptr %p, align 1
  %z = icmp eq i8 %c, 0
  br i1 %z, label %dn, label %step
step:
  %lo = icmp uge i8 %c, 97
  %hi = icmp ule i8 %c, 122
  %is = and i1 %lo, %hi
  %cu = sub i8 %c, 32
  %u8 = select i1 %is, i8 %cu, i8 %c
  %u32 = zext i8 %u8 to i32
  %x = xor i32 %h, %u32
  %hn = mul i32 %x, 16777619
  %in = add nuw nsw i64 %i, 1
  br label %lp
dn:
  ret i32 %h
}

define internal void @dict_add_kind(ptr %name, i64 %op, i8 %kind) {
  %cnt = load i64, ptr @dict_count, align 8
  %h = call i32 @fnv1a_ci(ptr %name)
  %hp = getelementptr inbounds [256 x i32], ptr @dict_hash, i64 0, i64 %cnt
  store i32 %h, ptr %hp, align 4
  %opp = getelementptr inbounds [256 x i64], ptr @dict_ops, i64 0, i64 %cnt
  store i64 %op, ptr %opp, align 8
  %kp = getelementptr inbounds [256 x i8], ptr @dict_kind, i64 0, i64 %cnt
  store i8 %kind, ptr %kp, align 1
  %cnt.next = add nuw nsw i64 %cnt, 1
  store i64 %cnt.next, ptr @dict_count, align 8
  ret void
}

define internal void @dict_add(ptr %name, i64 %op) {
  call void @dict_add_kind(ptr %name, i64 %op, i8 0)
  ret void
}

define internal i64 @dict_find_idx(ptr %name) {
entry:
  %cnt = load i64, ptr @dict_count, align 8
  %empty = icmp eq i64 %cnt, 0
  br i1 %empty, label %not_found, label %pre
pre:
  %want = call i32 @fnv1a_ci(ptr %name)
  br label %loop
loop:
  %idx = phi i64 [ %cnt, %pre ], [ %i, %next ]
  %i = sub nsw i64 %idx, 1
  %hp = getelementptr inbounds [256 x i32], ptr @dict_hash, i64 0, i64 %i
  %h = load i32, ptr %hp, align 4
  %eq = icmp eq i32 %h, %want
  br i1 %eq, label %found, label %next
next:
  %done = icmp eq i64 %i, 0
  br i1 %done, label %not_found, label %loop
found:
  ret i64 %i
not_found:
  ret i64 -1
}

; Emit one cell into @code
define internal void @emit_cell(i64 %val) {
  %h = load i64, ptr @here, align 8
  %p = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %h
  store i64 %val, ptr %p, align 8
  %h1 = add nuw nsw i64 %h, 1
  store i64 %h1, ptr @here, align 8
  ret void
}

; Parse signed decimal integer from %tok into %out_val. Returns 1 if valid, 0 otherwise.
define internal i1 @parse_int(ptr %tok, ptr %out_val) {
entry:
  %c0 = load i8, ptr %tok, align 1
  %is_nul = icmp eq i8 %c0, 0
  br i1 %is_nul, label %fail, label %check_neg

check_neg:
  %is_minus = icmp eq i8 %c0, 45
  br i1 %is_minus, label %neg_start, label %pos_start

neg_start:
  %p1 = getelementptr inbounds i8, ptr %tok, i64 1
  %c1 = load i8, ptr %p1, align 1
  %z1 = icmp eq i8 %c1, 0
  br i1 %z1, label %fail, label %loop_pre

pos_start:
  br label %loop_pre

loop_pre:
  %start_i = phi i64 [ 1, %neg_start ], [ 0, %pos_start ]
  %neg     = phi i1 [ true, %neg_start ], [ false, %pos_start ]
  br label %loop

loop:
  %i = phi i64 [ %start_i, %loop_pre ], [ %i.next, %step ]
  %acc = phi i64 [ 0, %loop_pre ], [ %acc.next, %step ]
  %p = getelementptr inbounds i8, ptr %tok, i64 %i
  %ch = load i8, ptr %p, align 1
  %end = icmp eq i8 %ch, 0
  br i1 %end, label %done, label %digit

digit:
  %ge0 = icmp uge i8 %ch, 48
  %le9 = icmp ule i8 %ch, 57
  %ok = and i1 %ge0, %le9
  br i1 %ok, label %step, label %fail

step:
  %d = sub i8 %ch, 48
  %d64 = zext i8 %d to i64
  %acc10 = mul i64 %acc, 10
  %acc.next = add i64 %acc10, %d64
  %i.next = add nuw nsw i64 %i, 1
  br label %loop

done:
  %neg_val = sub i64 0, %acc
  %final = select i1 %neg, i64 %neg_val, i64 %acc
  store i64 %final, ptr %out_val, align 8
  ret i1 true

fail:
  ret i1 false
}

; ============================================================================
; SECTION 3: Forth Inner Interpreter (Threaded Bytecode VM)
; ============================================================================
; Opcodes:
;   0  = EXIT        1  = LIT        2  = BRANCH      3  = 0BRANCH
;   4  = DO          5  = LOOP       6  = I           7  = J
;  10  = DUP        11  = DROP      12  = SWAP       13  = OVER
;  14  = ROT        15  = NIP       16  = 2DUP       17  = 2DROP
;  18  = >R         19  = R>        20  = R@
;  21  = +          22  = -         23  = *          24  = /
;  25  = MOD        26  = 1+        27  = 1-         28  = AND
;  29  = OR         30  = XOR       31  = LSHIFT     32  = RSHIFT
;  33  = ARSHIFT    34  = MIN       35  = MAX        36  = NEGATE
;  37  = =          38  = <>        39  = <          40  = >
;  41  = 0=         42  = 0<        43  = 0>
;  44  = @          45  = !         46  = C@         47  = C!
;  48  = I8@        49  = I32@      50  = I32!       51  = CMOVE
;  52  = ZERO       53  = MEMCMP
;  54  = .          55  = EMIT      56  = CR         57  = NOW-NS
;  60  = MODEL-PTR  61  = VECS-PTR  62  = VEC-COUNT  63  = ITERS
;  64  = SCRATCH-PTR 65 = SAMPLES-PTR
;  70  = V-GRAM-POOL 71 = V-LAYER1-64 72 = V-LAYER2-4 73 = V-DOT64
;  74  = REPORT-BENCH
;  >= 1000: CALL colon word at address (op - 1000)

define internal void @vm_exec(i64 %start_op) {
entry:
  %sp_init = load i64, ptr @dstack_sp, align 8
  %is_colon = icmp sge i64 %start_op, 1000
  br i1 %is_colon, label %start_colon, label %start_prim

start_prim:
  ; Execute a single primitive by placing [start_op, 0(EXIT)] at temp slot 65530
  %tp0 = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 4090
  %tp1 = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 4091
  store i64 %start_op, ptr %tp0, align 8
  store i64 0, ptr %tp1, align 8
  br label %dispatch

start_colon:
  %start_ip = sub nsw i64 %start_op, 1000
  br label %dispatch

dispatch:
  %ip  = phi i64 [ 4090, %start_prim ], [ %start_ip, %start_colon ], [ %ip.next, %next_step ]
  %sp  = phi i64 [ %sp_init, %start_prim ], [ %sp_init, %start_colon ], [ %sp.next, %next_step ]
  %rsp = phi i64 [ 0, %start_prim ], [ 0, %start_colon ], [ %rsp.next, %next_step ]
  %lsp = phi i64 [ 0, %start_prim ], [ 0, %start_colon ], [ %lsp.next, %next_step ]

  %cp = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %ip
  %op = load i64, ptr %cp, align 8
  %ip1 = add nuw nsw i64 %ip, 1

  %is_call = icmp sge i64 %op, 1000
  br i1 %is_call, label %op_call, label %op_switch

op_call:
  %rp_call = getelementptr inbounds [256 x i64], ptr @rstack, i64 0, i64 %rsp
  store i64 %ip1, ptr %rp_call, align 8
  %rsp_call = add nuw nsw i64 %rsp, 1
  %target_ip = sub nsw i64 %op, 1000
  br label %next_step

op_switch:
  switch i64 %op, label %vm_halt [
    i64 0,  label %op_exit
    i64 1,  label %op_lit
    i64 2,  label %op_branch
    i64 3,  label %op_0branch
    i64 4,  label %op_do
    i64 5,  label %op_loop
    i64 6,  label %op_i
    i64 7,  label %op_j
    i64 8,  label %op_addlit
    i64 10, label %op_dup
    i64 11, label %op_drop
    i64 12, label %op_swap
    i64 13, label %op_over
    i64 14, label %op_rot
    i64 15, label %op_nip
    i64 16, label %op_2dup
    i64 17, label %op_2drop
    i64 18, label %op_tor
    i64 19, label %op_rfrom
    i64 20, label %op_rfetch
    i64 21, label %op_add
    i64 22, label %op_sub
    i64 23, label %op_mul
    i64 24, label %op_div
    i64 25, label %op_mod
    i64 26, label %op_1plus
    i64 27, label %op_1minus
    i64 28, label %op_and
    i64 29, label %op_or
    i64 30, label %op_xor
    i64 31, label %op_lshift
    i64 32, label %op_rshift
    i64 33, label %op_arshift
    i64 34, label %op_min
    i64 35, label %op_max
    i64 36, label %op_negate
    i64 37, label %op_eq
    i64 38, label %op_ne
    i64 39, label %op_lt
    i64 40, label %op_gt
    i64 41, label %op_zeq
    i64 42, label %op_zlt
    i64 43, label %op_zgt
    i64 44, label %op_fetch
    i64 45, label %op_store
    i64 46, label %op_cfetch
    i64 47, label %op_cstore
    i64 48, label %op_i8fetch
    i64 49, label %op_i32fetch
    i64 50, label %op_i32store
    i64 51, label %op_cmove
    i64 52, label %op_zero
    i64 53, label %op_memcmp
    i64 54, label %op_dot
    i64 55, label %op_emit
    i64 56, label %op_cr
    i64 57, label %op_nowns
    i64 58, label %op_pstore
    i64 60, label %op_modelptr
    i64 61, label %op_vecsptr
    i64 62, label %op_veccount
    i64 63, label %op_iters
    i64 64, label %op_scratch
    i64 65, label %op_samples
    i64 70, label %op_vgram
    i64 71, label %op_vlayer1
    i64 72, label %op_vlayer2
    i64 73, label %op_vdot64
    i64 74, label %op_report
    i64 90, label %op_tr_init
    i64 91, label %op_mk_batch
    i64 92, label %op_embfwd
    i64 93, label %op_embbwd
    i64 94, label %op_sgemm_nt
    i64 95, label %op_sgemm_tn
    i64 96, label %op_sgemm_nn
    i64 97, label %op_silufwd
    i64 98, label %op_silubwd
    i64 99, label %op_cebwd
    i64 100, label %op_adamw
    i64 101, label %op_gchk
    i64 102, label %op_reptr
    i64 103, label %op_sgemm_nts
  ]

op_addlit:
  %alp = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %ip1
  %alv = load i64, ptr %alp, align 8
  %al_sp1 = sub nsw i64 %sp, 1
  %al_dp = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %al_sp1
  %al_top = load i64, ptr %al_dp, align 8
  %al_sum = add i64 %al_top, %alv
  store i64 %al_sum, ptr %al_dp, align 8
  %ip_al = add nuw nsw i64 %ip1, 1
  br label %next_step

op_pstore:
  ; ( n addr -- ) *addr += n
  %ps1 = sub nsw i64 %sp, 1
  %ps2 = sub nsw i64 %sp, 2
  %pps1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ps1
  %pps2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ps2
  %ps_addr = load i64, ptr %pps1, align 8
  %ps_n    = load i64, ptr %pps2, align 8
  %p_ps = inttoptr i64 %ps_addr to ptr
  %ps_old = load i64, ptr %p_ps, align 1
  %ps_new = add i64 %ps_old, %ps_n
  store i64 %ps_new, ptr %p_ps, align 1
  br label %next_step

op_exit:
  %rsp_z = icmp eq i64 %rsp, 0
  br i1 %rsp_z, label %vm_halt, label %op_exit_pop

op_exit_pop:
  %rsp_ex = sub nsw i64 %rsp, 1
  %rp_ex = getelementptr inbounds [256 x i64], ptr @rstack, i64 0, i64 %rsp_ex
  %ip_ex = load i64, ptr %rp_ex, align 8
  br label %next_step

op_lit:
  %lp = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %ip1
  %lv = load i64, ptr %lp, align 8
  %dp_lit = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %lv, ptr %dp_lit, align 8
  %sp_lit = add nuw nsw i64 %sp, 1
  %ip_lit = add nuw nsw i64 %ip1, 1
  br label %next_step

op_branch:
  %bp = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %ip1
  %ip_br = load i64, ptr %bp, align 8
  br label %next_step

op_0branch:
  %sp_0b = sub nsw i64 %sp, 1
  %dp_0b = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_0b
  %cond = load i64, ptr %dp_0b, align 8
  %bp0 = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %ip1
  %btgt = load i64, ptr %bp0, align 8
  %ip2 = add nuw nsw i64 %ip1, 1
  %is_z = icmp eq i64 %cond, 0
  %ip_0b = select i1 %is_z, i64 %btgt, i64 %ip2
  br label %next_step

op_do:
  ; ( limit start -- ) push limit, start onto lstack
  %sp_do1 = sub nsw i64 %sp, 1
  %sp_do2 = sub nsw i64 %sp, 2
  %dp_do1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_do1
  %dp_do2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_do2
  %l_start = load i64, ptr %dp_do1, align 8
  %l_limit = load i64, ptr %dp_do2, align 8
  %ls_p0 = getelementptr inbounds [128 x i64], ptr @lstack, i64 0, i64 %lsp
  %lsp1 = add nuw nsw i64 %lsp, 1
  %ls_p1 = getelementptr inbounds [128 x i64], ptr @lstack, i64 0, i64 %lsp1
  store i64 %l_limit, ptr %ls_p0, align 8
  store i64 %l_start, ptr %ls_p1, align 8
  %lsp_do = add nuw nsw i64 %lsp, 2
  br label %next_step

op_loop:
  %lsp_idx = sub nsw i64 %lsp, 1
  %lsp_lim = sub nsw i64 %lsp, 2
  %p_lidx = getelementptr inbounds [128 x i64], ptr @lstack, i64 0, i64 %lsp_idx
  %p_llim = getelementptr inbounds [128 x i64], ptr @lstack, i64 0, i64 %lsp_lim
  %cur_i = load i64, ptr %p_lidx, align 8
  %cur_lim = load i64, ptr %p_llim, align 8
  %nxt_i = add nsw i64 %cur_i, 1
  %loop_tgt_p = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %ip1
  %loop_tgt = load i64, ptr %loop_tgt_p, align 8
  %loop_after = add nuw nsw i64 %ip1, 1
  %cont_loop = icmp slt i64 %nxt_i, %cur_lim
  store i64 %nxt_i, ptr %p_lidx, align 8
  %ip_lp = select i1 %cont_loop, i64 %loop_tgt, i64 %loop_after
  %lsp_lp = select i1 %cont_loop, i64 %lsp, i64 %lsp_lim
  br label %next_step

op_i:
  %lsp_i = sub nsw i64 %lsp, 1
  %pi = getelementptr inbounds [128 x i64], ptr @lstack, i64 0, i64 %lsp_i
  %vi = load i64, ptr %pi, align 8
  %dpi = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %vi, ptr %dpi, align 8
  %sp_i = add nuw nsw i64 %sp, 1
  br label %next_step

op_j:
  %lsp_j = sub nsw i64 %lsp, 3
  %pj = getelementptr inbounds [128 x i64], ptr @lstack, i64 0, i64 %lsp_j
  %vj = load i64, ptr %pj, align 8
  %dpj = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %vj, ptr %dpj, align 8
  %sp_j = add nuw nsw i64 %sp, 1
  br label %next_step

op_dup:
  %sp_m1 = sub nsw i64 %sp, 1
  %dp_t = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_m1
  %v_dup = load i64, ptr %dp_t, align 8
  %dp_n = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_dup, ptr %dp_n, align 8
  %sp_dup = add nuw nsw i64 %sp, 1
  br label %next_step

op_drop:
  %sp_drop = sub nsw i64 %sp, 1
  br label %next_step

op_swap:
  %sw1 = sub nsw i64 %sp, 1
  %sw2 = sub nsw i64 %sp, 2
  %psw1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sw1
  %psw2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sw2
  %vsw1 = load i64, ptr %psw1, align 8
  %vsw2 = load i64, ptr %psw2, align 8
  store i64 %vsw2, ptr %psw1, align 8
  store i64 %vsw1, ptr %psw2, align 8
  br label %next_step

op_over:
  %ov2 = sub nsw i64 %sp, 2
  %pov2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ov2
  %vov = load i64, ptr %pov2, align 8
  %povn = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %vov, ptr %povn, align 8
  %sp_over = add nuw nsw i64 %sp, 1
  br label %next_step

op_rot:
  %rt1 = sub nsw i64 %sp, 1
  %rt2 = sub nsw i64 %sp, 2
  %rt3 = sub nsw i64 %sp, 3
  %prt1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt1
  %prt2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt2
  %prt3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt3
  %vc = load i64, ptr %prt1, align 8
  %vb = load i64, ptr %prt2, align 8
  %va = load i64, ptr %prt3, align 8
  store i64 %vb, ptr %prt3, align 8
  store i64 %vc, ptr %prt2, align 8
  store i64 %va, ptr %prt1, align 8
  br label %next_step

op_nip:
  %np1 = sub nsw i64 %sp, 1
  %np2 = sub nsw i64 %sp, 2
  %pnp1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %np1
  %pnp2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %np2
  %vnp = load i64, ptr %pnp1, align 8
  store i64 %vnp, ptr %pnp2, align 8
  br label %next_step

op_2dup:
  %d21 = sub nsw i64 %sp, 1
  %d22 = sub nsw i64 %sp, 2
  %pd21 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %d21
  %pd22 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %d22
  %v2b = load i64, ptr %pd21, align 8
  %v2a = load i64, ptr %pd22, align 8
  %pd2n0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  %sp_2d1 = add nuw nsw i64 %sp, 1
  %pd2n1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_2d1
  store i64 %v2a, ptr %pd2n0, align 8
  store i64 %v2b, ptr %pd2n1, align 8
  %sp_2dup = add nuw nsw i64 %sp, 2
  br label %next_step

op_2drop:
  %sp_2drop = sub nsw i64 %sp, 2
  br label %next_step

op_tor:
  %sp_tor = sub nsw i64 %sp, 1
  %dp_tor = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_tor
  %v_tor = load i64, ptr %dp_tor, align 8
  %rp_tor = getelementptr inbounds [256 x i64], ptr @rstack, i64 0, i64 %rsp
  store i64 %v_tor, ptr %rp_tor, align 8
  %rsp_tor = add nuw nsw i64 %rsp, 1
  br label %next_step

op_rfrom:
  %rsp_rf = sub nsw i64 %rsp, 1
  %rp_rf = getelementptr inbounds [256 x i64], ptr @rstack, i64 0, i64 %rsp_rf
  %v_rf = load i64, ptr %rp_rf, align 8
  %dp_rf = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_rf, ptr %dp_rf, align 8
  %sp_rf = add nuw nsw i64 %sp, 1
  br label %next_step

op_rfetch:
  %rsp_rg = sub nsw i64 %rsp, 1
  %rp_rg = getelementptr inbounds [256 x i64], ptr @rstack, i64 0, i64 %rsp_rg
  %v_rg = load i64, ptr %rp_rg, align 8
  %dp_rg = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_rg, ptr %dp_rg, align 8
  %sp_rg = add nuw nsw i64 %sp, 1
  br label %next_step

op_add:
  %ad1 = sub nsw i64 %sp, 1
  %ad2 = sub nsw i64 %sp, 2
  %pad1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ad1
  %pad2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ad2
  %b_ad = load i64, ptr %pad1, align 8
  %a_ad = load i64, ptr %pad2, align 8
  %r_ad = add i64 %a_ad, %b_ad
  store i64 %r_ad, ptr %pad2, align 8
  br label %next_step

op_sub:
  %sb1 = sub nsw i64 %sp, 1
  %sb2 = sub nsw i64 %sp, 2
  %psb1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sb1
  %psb2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sb2
  %b_sb = load i64, ptr %psb1, align 8
  %a_sb = load i64, ptr %psb2, align 8
  %r_sb = sub i64 %a_sb, %b_sb
  store i64 %r_sb, ptr %psb2, align 8
  br label %next_step

op_mul:
  %ml1 = sub nsw i64 %sp, 1
  %ml2 = sub nsw i64 %sp, 2
  %pml1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ml1
  %pml2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ml2
  %b_ml = load i64, ptr %pml1, align 8
  %a_ml = load i64, ptr %pml2, align 8
  %r_ml = mul i64 %a_ml, %b_ml
  store i64 %r_ml, ptr %pml2, align 8
  br label %next_step

op_div:
  %dv1 = sub nsw i64 %sp, 1
  %dv2 = sub nsw i64 %sp, 2
  %pdv1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %dv1
  %pdv2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %dv2
  %b_dv = load i64, ptr %pdv1, align 8
  %a_dv = load i64, ptr %pdv2, align 8
  %r_dv = sdiv i64 %a_dv, %b_dv
  store i64 %r_dv, ptr %pdv2, align 8
  br label %next_step

op_mod:
  %md1 = sub nsw i64 %sp, 1
  %md2 = sub nsw i64 %sp, 2
  %pmd1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %md1
  %pmd2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %md2
  %b_md = load i64, ptr %pmd1, align 8
  %a_md = load i64, ptr %pmd2, align 8
  %r_md = srem i64 %a_md, %b_md
  store i64 %r_md, ptr %pmd2, align 8
  br label %next_step

op_1plus:
  %p1p = sub nsw i64 %sp, 1
  %dp1p = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %p1p
  %v1p = load i64, ptr %dp1p, align 8
  %r1p = add i64 %v1p, 1
  store i64 %r1p, ptr %dp1p, align 8
  br label %next_step

op_1minus:
  %p1m = sub nsw i64 %sp, 1
  %dp1m = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %p1m
  %v1m = load i64, ptr %dp1m, align 8
  %r1m = sub i64 %v1m, 1
  store i64 %r1m, ptr %dp1m, align 8
  br label %next_step

op_and:
  %an1 = sub nsw i64 %sp, 1
  %an2 = sub nsw i64 %sp, 2
  %pan1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %an1
  %pan2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %an2
  %b_an = load i64, ptr %pan1, align 8
  %a_an = load i64, ptr %pan2, align 8
  %r_an = and i64 %a_an, %b_an
  store i64 %r_an, ptr %pan2, align 8
  br label %next_step

op_or:
  %or1 = sub nsw i64 %sp, 1
  %or2 = sub nsw i64 %sp, 2
  %por1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %or1
  %por2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %or2
  %b_or = load i64, ptr %por1, align 8
  %a_or = load i64, ptr %por2, align 8
  %r_or = or i64 %a_or, %b_or
  store i64 %r_or, ptr %por2, align 8
  br label %next_step

op_xor:
  %xr1 = sub nsw i64 %sp, 1
  %xr2 = sub nsw i64 %sp, 2
  %pxr1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %xr1
  %pxr2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %xr2
  %b_xr = load i64, ptr %pxr1, align 8
  %a_xr = load i64, ptr %pxr2, align 8
  %r_xr = xor i64 %a_xr, %b_xr
  store i64 %r_xr, ptr %pxr2, align 8
  br label %next_step

op_lshift:
  %ls1 = sub nsw i64 %sp, 1
  %ls2 = sub nsw i64 %sp, 2
  %pls1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ls1
  %pls2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ls2
  %b_ls = load i64, ptr %pls1, align 8
  %a_ls = load i64, ptr %pls2, align 8
  %r_ls = shl i64 %a_ls, %b_ls
  store i64 %r_ls, ptr %pls2, align 8
  br label %next_step

op_rshift:
  %rs1 = sub nsw i64 %sp, 1
  %rs2 = sub nsw i64 %sp, 2
  %prs1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rs1
  %prs2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rs2
  %b_rs = load i64, ptr %prs1, align 8
  %a_rs = load i64, ptr %prs2, align 8
  %r_rs = lshr i64 %a_rs, %b_rs
  store i64 %r_rs, ptr %prs2, align 8
  br label %next_step

op_arshift:
  %ar1 = sub nsw i64 %sp, 1
  %ar2 = sub nsw i64 %sp, 2
  %par1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ar1
  %par2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ar2
  %b_ar = load i64, ptr %par1, align 8
  %a_ar = load i64, ptr %par2, align 8
  %r_ar = ashr i64 %a_ar, %b_ar
  store i64 %r_ar, ptr %par2, align 8
  br label %next_step

op_min:
  %mn1 = sub nsw i64 %sp, 1
  %mn2 = sub nsw i64 %sp, 2
  %pmn1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mn1
  %pmn2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mn2
  %b_mn = load i64, ptr %pmn1, align 8
  %a_mn = load i64, ptr %pmn2, align 8
  %c_mn = icmp slt i64 %a_mn, %b_mn
  %r_mn = select i1 %c_mn, i64 %a_mn, i64 %b_mn
  store i64 %r_mn, ptr %pmn2, align 8
  br label %next_step

op_max:
  %mx1 = sub nsw i64 %sp, 1
  %mx2 = sub nsw i64 %sp, 2
  %pmx1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mx1
  %pmx2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mx2
  %b_mx = load i64, ptr %pmx1, align 8
  %a_mx = load i64, ptr %pmx2, align 8
  %c_mx = icmp sgt i64 %a_mx, %b_mx
  %r_mx = select i1 %c_mx, i64 %a_mx, i64 %b_mx
  store i64 %r_mx, ptr %pmx2, align 8
  br label %next_step

op_negate:
  %ng1 = sub nsw i64 %sp, 1
  %png1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ng1
  %v_ng = load i64, ptr %png1, align 8
  %r_ng = sub i64 0, %v_ng
  store i64 %r_ng, ptr %png1, align 8
  br label %next_step

op_eq:
  %eq1 = sub nsw i64 %sp, 1
  %eq2 = sub nsw i64 %sp, 2
  %peq1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %eq1
  %peq2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %eq2
  %b_eq = load i64, ptr %peq1, align 8
  %a_eq = load i64, ptr %peq2, align 8
  %c_eq = icmp eq i64 %a_eq, %b_eq
  %r_eq = sext i1 %c_eq to i64
  store i64 %r_eq, ptr %peq2, align 8
  br label %next_step

op_ne:
  %ne1 = sub nsw i64 %sp, 1
  %ne2 = sub nsw i64 %sp, 2
  %pne1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ne1
  %pne2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ne2
  %b_ne = load i64, ptr %pne1, align 8
  %a_ne = load i64, ptr %pne2, align 8
  %c_ne = icmp ne i64 %a_ne, %b_ne
  %r_ne = sext i1 %c_ne to i64
  store i64 %r_ne, ptr %pne2, align 8
  br label %next_step

op_lt:
  %lt1 = sub nsw i64 %sp, 1
  %lt2 = sub nsw i64 %sp, 2
  %plt1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %lt1
  %plt2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %lt2
  %b_lt = load i64, ptr %plt1, align 8
  %a_lt = load i64, ptr %plt2, align 8
  %c_lt = icmp slt i64 %a_lt, %b_lt
  %r_lt = sext i1 %c_lt to i64
  store i64 %r_lt, ptr %plt2, align 8
  br label %next_step

op_gt:
  %gt1 = sub nsw i64 %sp, 1
  %gt2 = sub nsw i64 %sp, 2
  %pgt1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gt1
  %pgt2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gt2
  %b_gt = load i64, ptr %pgt1, align 8
  %a_gt = load i64, ptr %pgt2, align 8
  %c_gt = icmp sgt i64 %a_gt, %b_gt
  %r_gt = sext i1 %c_gt to i64
  store i64 %r_gt, ptr %pgt2, align 8
  br label %next_step

op_zeq:
  %ze1 = sub nsw i64 %sp, 1
  %pze1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ze1
  %v_ze = load i64, ptr %pze1, align 8
  %c_ze = icmp eq i64 %v_ze, 0
  %r_ze = sext i1 %c_ze to i64
  store i64 %r_ze, ptr %pze1, align 8
  br label %next_step

op_zlt:
  %zl1 = sub nsw i64 %sp, 1
  %pzl1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %zl1
  %v_zl = load i64, ptr %pzl1, align 8
  %c_zl = icmp slt i64 %v_zl, 0
  %r_zl = sext i1 %c_zl to i64
  store i64 %r_zl, ptr %pzl1, align 8
  br label %next_step

op_zgt:
  %zg1 = sub nsw i64 %sp, 1
  %pzg1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %zg1
  %v_zg = load i64, ptr %pzg1, align 8
  %c_zg = icmp sgt i64 %v_zg, 0
  %r_zg = sext i1 %c_zg to i64
  store i64 %r_zg, ptr %pzg1, align 8
  br label %next_step

op_fetch:
  %ft1 = sub nsw i64 %sp, 1
  %pft1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ft1
  %addr_ft = load i64, ptr %pft1, align 8
  %ptr_ft = inttoptr i64 %addr_ft to ptr
  %val_ft = load i64, ptr %ptr_ft, align 1
  store i64 %val_ft, ptr %pft1, align 8
  br label %next_step

op_store:
  %st1 = sub nsw i64 %sp, 1
  %st2 = sub nsw i64 %sp, 2
  %pst1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %st1
  %pst2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %st2
  %addr_st = load i64, ptr %pst1, align 8
  %val_st = load i64, ptr %pst2, align 8
  %ptr_st = inttoptr i64 %addr_st to ptr
  store i64 %val_st, ptr %ptr_st, align 1
  br label %next_step

op_cfetch:
  %cf1 = sub nsw i64 %sp, 1
  %pcf1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %cf1
  %addr_cf = load i64, ptr %pcf1, align 8
  %ptr_cf = inttoptr i64 %addr_cf to ptr
  %b_cf = load i8, ptr %ptr_cf, align 1
  %val_cf = zext i8 %b_cf to i64
  store i64 %val_cf, ptr %pcf1, align 8
  br label %next_step

op_cstore:
  %cs1 = sub nsw i64 %sp, 1
  %cs2 = sub nsw i64 %sp, 2
  %pcs1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %cs1
  %pcs2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %cs2
  %addr_cs = load i64, ptr %pcs1, align 8
  %val_cs = load i64, ptr %pcs2, align 8
  %b_cs = trunc i64 %val_cs to i8
  %ptr_cs = inttoptr i64 %addr_cs to ptr
  store i8 %b_cs, ptr %ptr_cs, align 1
  br label %next_step

op_i8fetch:
  %s81 = sub nsw i64 %sp, 1
  %ps81 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %s81
  %addr_s8 = load i64, ptr %ps81, align 8
  %ptr_s8 = inttoptr i64 %addr_s8 to ptr
  %b_s8 = load i8, ptr %ptr_s8, align 1
  %val_s8 = sext i8 %b_s8 to i64
  store i64 %val_s8, ptr %ps81, align 8
  br label %next_step

op_i32fetch:
  %s321 = sub nsw i64 %sp, 1
  %ps321 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %s321
  %addr_s32 = load i64, ptr %ps321, align 8
  %ptr_s32 = inttoptr i64 %addr_s32 to ptr
  %w_s32 = load i32, ptr %ptr_s32, align 1
  %val_s32 = sext i32 %w_s32 to i64
  store i64 %val_s32, ptr %ps321, align 8
  br label %next_step

op_i32store:
  %w321 = sub nsw i64 %sp, 1
  %w322 = sub nsw i64 %sp, 2
  %pw321 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %w321
  %pw322 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %w322
  %addr_w32 = load i64, ptr %pw321, align 8
  %val_w32 = load i64, ptr %pw322, align 8
  %t_w32 = trunc i64 %val_w32 to i32
  %ptr_w32 = inttoptr i64 %addr_w32 to ptr
  store i32 %t_w32, ptr %ptr_w32, align 1
  br label %next_step

op_cmove:
  ; ( src dst n -- ) with NEON fast paths for 16B and 32B
  %cm1 = sub nsw i64 %sp, 1
  %cm2 = sub nsw i64 %sp, 2
  %cm3 = sub nsw i64 %sp, 3
  %pcm1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %cm1
  %pcm2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %cm2
  %pcm3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %cm3
  %cm_n   = load i64, ptr %pcm1, align 8
  %cm_dst = load i64, ptr %pcm2, align 8
  %cm_src = load i64, ptr %pcm3, align 8
  %p_dst = inttoptr i64 %cm_dst to ptr
  %p_src = inttoptr i64 %cm_src to ptr
  %is16 = icmp eq i64 %cm_n, 16
  br i1 %is16, label %cm_16, label %cm_chk32

cm_16:
  %v16 = load <16 x i8>, ptr %p_src, align 1
  store <16 x i8> %v16, ptr %p_dst, align 1
  br label %op_cmove_done

cm_chk32:
  %is32 = icmp eq i64 %cm_n, 32
  br i1 %is32, label %cm_32, label %cm_gen

cm_32:
  %v32a = load <16 x i8>, ptr %p_src, align 1
  %ps32b = getelementptr inbounds i8, ptr %p_src, i64 16
  %v32b = load <16 x i8>, ptr %ps32b, align 1
  store <16 x i8> %v32a, ptr %p_dst, align 1
  %pd32b = getelementptr inbounds i8, ptr %p_dst, i64 16
  store <16 x i8> %v32b, ptr %pd32b, align 1
  br label %op_cmove_done

cm_gen:
  %ign_cm = call ptr @memcpy(ptr %p_dst, ptr %p_src, i64 %cm_n)
  br label %op_cmove_done

op_cmove_done:
  br label %next_step

op_zero:
  ; ( dst n -- )
  %zr1 = sub nsw i64 %sp, 1
  %zr2 = sub nsw i64 %sp, 2
  %pzr1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %zr1
  %pzr2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %zr2
  %zr_n   = load i64, ptr %pzr1, align 8
  %zr_dst = load i64, ptr %pzr2, align 8
  %pz_dst = inttoptr i64 %zr_dst to ptr
  %ign_zr = call ptr @memset(ptr %pz_dst, i32 0, i64 %zr_n)
  br label %next_step

op_memcmp:
  ; ( a b n -- cmp )
  %mc1 = sub nsw i64 %sp, 1
  %mc2 = sub nsw i64 %sp, 2
  %mc3 = sub nsw i64 %sp, 3
  %pmc1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mc1
  %pmc2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mc2
  %pmc3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mc3
  %mc_n = load i64, ptr %pmc1, align 8
  %mc_b = load i64, ptr %pmc2, align 8
  %mc_a = load i64, ptr %pmc3, align 8
  %pa_mc = inttoptr i64 %mc_a to ptr
  %pb_mc = inttoptr i64 %mc_b to ptr
  %rc_mc = call i32 @memcmp(ptr %pa_mc, ptr %pb_mc, i64 %mc_n)
  %rc_mc64 = sext i32 %rc_mc to i64
  store i64 %rc_mc64, ptr %pmc3, align 8
  br label %next_step

op_dot:
  %dt1 = sub nsw i64 %sp, 1
  %pdt1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %dt1
  %v_dt = load i64, ptr %pdt1, align 8
  %ign_dt = call i32 (ptr, ...) @printf(ptr @str_fmt_i64, i64 %v_dt)
  br label %next_step

op_emit:
  %em1 = sub nsw i64 %sp, 1
  %pem1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %em1
  %v_em = load i64, ptr %pem1, align 8
  %c_em = trunc i64 %v_em to i32
  %ign_em = call i32 @putchar(i32 %c_em)
  br label %next_step

op_cr:
  %ign_cr = call i32 @putchar(i32 10)
  br label %next_step

op_nowns:
  %t_ns = call i64 @get_now_ns()
  %dp_ns = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %t_ns, ptr %dp_ns, align 8
  %sp_ns = add nuw nsw i64 %sp, 1
  br label %next_step

op_modelptr:
  %v_mp = load i64, ptr @g_model_ptr, align 8
  %dp_mp = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_mp, ptr %dp_mp, align 8
  %sp_mp = add nuw nsw i64 %sp, 1
  br label %next_step

op_vecsptr:
  %v_vp = load i64, ptr @g_vecs_ptr, align 8
  %dp_vp = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_vp, ptr %dp_vp, align 8
  %sp_vp = add nuw nsw i64 %sp, 1
  br label %next_step

op_veccount:
  %v_vc = load i64, ptr @g_vec_count, align 8
  %dp_vc = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_vc, ptr %dp_vc, align 8
  %sp_vc = add nuw nsw i64 %sp, 1
  br label %next_step

op_iters:
  %v_it = load i64, ptr @g_iters, align 8
  %dp_it = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_it, ptr %dp_it, align 8
  %sp_it = add nuw nsw i64 %sp, 1
  br label %next_step

op_scratch:
  %v_sc = load i64, ptr @g_scratch_ptr, align 8
  %dp_sc = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_sc, ptr %dp_sc, align 8
  %sp_sc = add nuw nsw i64 %sp, 1
  br label %next_step

op_samples:
  %v_sm = load i64, ptr @g_samples_ptr, align 8
  %dp_sm = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_sm, ptr %dp_sm, align 8
  %sp_sm = add nuw nsw i64 %sp, 1
  br label %next_step

op_vgram:
  ; ( name-ptr emb-ptr emb-shift out16-ptr -- )
  %vg1 = sub nsw i64 %sp, 1
  %vg2 = sub nsw i64 %sp, 2
  %vg3 = sub nsw i64 %sp, 3
  %vg4 = sub nsw i64 %sp, 4
  %pvg1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %vg1
  %pvg2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %vg2
  %pvg3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %vg3
  %pvg4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %vg4
  %vg_out  = load i64, ptr %pvg1, align 8
  %vg_sh   = load i64, ptr %pvg2, align 8
  %vg_emb  = load i64, ptr %pvg3, align 8
  %vg_name = load i64, ptr %pvg4, align 8
  %p_vgn = inttoptr i64 %vg_name to ptr
  %p_vge = inttoptr i64 %vg_emb to ptr
  %p_vgo = inttoptr i64 %vg_out to ptr
  %sh_vg32 = trunc i64 %vg_sh to i32
  call void @simd_gram_pool(ptr %p_vgn, ptr %p_vge, i32 %sh_vg32, ptr %p_vgo)
  br label %next_step

op_vlayer1:
  ; ( in-ptr w1-ptr b1-ptr shift1 out64-ptr -- )
  %l11 = sub nsw i64 %sp, 1
  %l12 = sub nsw i64 %sp, 2
  %l13 = sub nsw i64 %sp, 3
  %l14 = sub nsw i64 %sp, 4
  %l15 = sub nsw i64 %sp, 5
  %pl11 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l11
  %pl12 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l12
  %pl13 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l13
  %pl14 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l14
  %pl15 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l15
  %l1_out = load i64, ptr %pl11, align 8
  %l1_sh  = load i64, ptr %pl12, align 8
  %l1_b1  = load i64, ptr %pl13, align 8
  %l1_w1  = load i64, ptr %pl14, align 8
  %l1_in  = load i64, ptr %pl15, align 8
  %p_l1in  = inttoptr i64 %l1_in to ptr
  %p_l1w1  = inttoptr i64 %l1_w1 to ptr
  %p_l1b1  = inttoptr i64 %l1_b1 to ptr
  %p_l1out = inttoptr i64 %l1_out to ptr
  %sh_l132 = trunc i64 %l1_sh to i32
  call void @simd_layer1_64(ptr %p_l1in, ptr %p_l1w1, ptr %p_l1b1, i32 %sh_l132, ptr %p_l1out)
  br label %next_step

op_vlayer2:
  ; ( h1-ptr w2-ptr b2-ptr shift2 lut-ptr out4-ptr -- )
  %l21 = sub nsw i64 %sp, 1
  %l22 = sub nsw i64 %sp, 2
  %l23 = sub nsw i64 %sp, 3
  %l24 = sub nsw i64 %sp, 4
  %l25 = sub nsw i64 %sp, 5
  %l26 = sub nsw i64 %sp, 6
  %pl21 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l21
  %pl22 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l22
  %pl23 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l23
  %pl24 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l24
  %pl25 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l25
  %pl26 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %l26
  %l2_out = load i64, ptr %pl21, align 8
  %l2_lut = load i64, ptr %pl22, align 8
  %l2_sh  = load i64, ptr %pl23, align 8
  %l2_b2  = load i64, ptr %pl24, align 8
  %l2_w2  = load i64, ptr %pl25, align 8
  %l2_h1  = load i64, ptr %pl26, align 8
  %p_l2h1  = inttoptr i64 %l2_h1 to ptr
  %p_l2w2  = inttoptr i64 %l2_w2 to ptr
  %p_l2b2  = inttoptr i64 %l2_b2 to ptr
  %p_l2lut = inttoptr i64 %l2_lut to ptr
  %p_l2out = inttoptr i64 %l2_out to ptr
  %sh_l232 = trunc i64 %l2_sh to i32
  call void @simd_layer2_4(ptr %p_l2h1, ptr %p_l2w2, ptr %p_l2b2, i32 %sh_l232, ptr %p_l2lut, ptr %p_l2out)
  br label %next_step

op_vdot64:
  ; ( a-ptr b-ptr -- acc )
  %vd1 = sub nsw i64 %sp, 1
  %vd2 = sub nsw i64 %sp, 2
  %pvd1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %vd1
  %pvd2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %vd2
  %vd_b = load i64, ptr %pvd1, align 8
  %vd_a = load i64, ptr %pvd2, align 8
  %p_vda = inttoptr i64 %vd_a to ptr
  %p_vdb = inttoptr i64 %vd_b to ptr
  %vd_r32 = call i32 @simd_dot64(ptr %p_vda, ptr %p_vdb)
  %vd_r64 = sext i32 %vd_r32 to i64
  store i64 %vd_r64, ptr %pvd2, align 8
  br label %next_step

op_report:
  ; ( parity-ok total-vecs total-infs batch-ns sink -- )
  %rp1 = sub nsw i64 %sp, 1
  %rp2 = sub nsw i64 %sp, 2
  %rp3 = sub nsw i64 %sp, 3
  %rp4 = sub nsw i64 %sp, 4
  %rp5 = sub nsw i64 %sp, 5
  %prp1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rp1
  %prp2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rp2
  %prp3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rp3
  %prp4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rp4
  %prp5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rp5
  %r_sink   = load i64, ptr %prp1, align 8
  %r_bns    = load i64, ptr %prp2, align 8
  %r_n      = load i64, ptr %prp3, align 8
  %r_tvecs  = load i64, ptr %prp4, align 8
  %r_pok    = load i64, ptr %prp5, align 8

  %sm_addr = load i64, ptr @g_samples_ptr, align 8
  %sm_ptr = inttoptr i64 %sm_addr to ptr
  call void @qsort(ptr %sm_ptr, i64 %r_n, i64 8, ptr @cmp_u64)

  %idx50 = lshr i64 %r_n, 1
  %n95 = mul i64 %r_n, 95
  %idx95 = udiv i64 %n95, 100
  %n99 = mul i64 %r_n, 99
  %idx99 = udiv i64 %n99, 100
  %pp50 = getelementptr inbounds i64, ptr %sm_ptr, i64 %idx50
  %pp95 = getelementptr inbounds i64, ptr %sm_ptr, i64 %idx95
  %pp99 = getelementptr inbounds i64, ptr %sm_ptr, i64 %idx99
  %v_p50 = load i64, ptr %pp50, align 8
  %v_p95 = load i64, ptr %pp95, align 8
  %v_p99 = load i64, ptr %pp99, align 8

  %bns_d = sitofp i64 %r_bns to double
  %rn_d  = sitofp i64 %r_n to double
  %avg_d = fdiv double %bns_d, %rn_d
  %tput  = fdiv double 1.000000e+09, %avg_d

  %ign_rep = call i32 (ptr, ...) @printf(ptr @str_bench, i64 %r_pok, i64 %r_tvecs, i64 %r_n, double %avg_d, i64 %v_p50, i64 %v_p95, i64 %v_p99, double %tput, i64 %r_sink)
  br label %next_step

op_tr_init:
  %ti_1 = sub nsw i64 %sp, 1
  %pti_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ti_1
  %vti_1 = load i64, ptr %pti_1, align 8
  %ti_2 = sub nsw i64 %sp, 2
  %pti_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ti_2
  %vti_2 = load i64, ptr %pti_2, align 8
  %ti_3 = sub nsw i64 %sp, 3
  %pti_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ti_3
  %vti_3 = load i64, ptr %pti_3, align 8
  %p_ti1 = inttoptr i64 %vti_3 to ptr
  %p_ti2 = inttoptr i64 %vti_2 to ptr
  %p_ti3 = inttoptr i64 %vti_1 to ptr
  call void @kern_train_init(ptr %p_ti1, ptr %p_ti2, ptr %p_ti3)
  br label %next_step

op_mk_batch:
  %mb_1 = sub nsw i64 %sp, 1
  %pmb_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mb_1
  %vmb_1 = load i64, ptr %pmb_1, align 8
  %mb_2 = sub nsw i64 %sp, 2
  %pmb_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mb_2
  %vmb_2 = load i64, ptr %pmb_2, align 8
  %mb_3 = sub nsw i64 %sp, 3
  %pmb_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %mb_3
  %vmb_3 = load i64, ptr %pmb_3, align 8
  %p_mb2 = inttoptr i64 %vmb_2 to ptr
  call void @kern_make_batch(i64 %vmb_3, ptr %p_mb2, i64 %vmb_1)
  br label %next_step

op_embfwd:
  %ef_1 = sub nsw i64 %sp, 1
  %pef_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ef_1
  %vef_1 = load i64, ptr %pef_1, align 8
  %ef_2 = sub nsw i64 %sp, 2
  %pef_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ef_2
  %vef_2 = load i64, ptr %pef_2, align 8
  %ef_3 = sub nsw i64 %sp, 3
  %pef_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ef_3
  %vef_3 = load i64, ptr %pef_3, align 8
  %ef_4 = sub nsw i64 %sp, 4
  %pef_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ef_4
  %vef_4 = load i64, ptr %pef_4, align 8
  %ef_5 = sub nsw i64 %sp, 5
  %pef_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ef_5
  %vef_5 = load i64, ptr %pef_5, align 8
  %p_ef5 = inttoptr i64 %vef_5 to ptr
  %p_ef4 = inttoptr i64 %vef_4 to ptr
  %p_ef3 = inttoptr i64 %vef_3 to ptr
  call void @kern_ctx_emb_fwd(ptr %p_ef5, ptr %p_ef4, ptr %p_ef3, i64 %vef_2, i64 %vef_1)
  br label %next_step

op_embbwd:
  %eb_1 = sub nsw i64 %sp, 1
  %peb_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %eb_1
  %veb_1 = load i64, ptr %peb_1, align 8
  %eb_2 = sub nsw i64 %sp, 2
  %peb_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %eb_2
  %veb_2 = load i64, ptr %peb_2, align 8
  %eb_3 = sub nsw i64 %sp, 3
  %peb_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %eb_3
  %veb_3 = load i64, ptr %peb_3, align 8
  %eb_4 = sub nsw i64 %sp, 4
  %peb_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %eb_4
  %veb_4 = load i64, ptr %peb_4, align 8
  %eb_5 = sub nsw i64 %sp, 5
  %peb_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %eb_5
  %veb_5 = load i64, ptr %peb_5, align 8
  %p_eb5 = inttoptr i64 %veb_5 to ptr
  %p_eb4 = inttoptr i64 %veb_4 to ptr
  %p_eb3 = inttoptr i64 %veb_3 to ptr
  call void @kern_ctx_emb_bwd(ptr %p_eb5, ptr %p_eb4, ptr %p_eb3, i64 %veb_2, i64 %veb_1)
  br label %next_step

op_sgemm_nt:
  %nt_1 = sub nsw i64 %sp, 1
  %pnt_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nt_1
  %vnt_1 = load i64, ptr %pnt_1, align 8
  %nt_2 = sub nsw i64 %sp, 2
  %pnt_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nt_2
  %vnt_2 = load i64, ptr %pnt_2, align 8
  %nt_3 = sub nsw i64 %sp, 3
  %pnt_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nt_3
  %vnt_3 = load i64, ptr %pnt_3, align 8
  %nt_4 = sub nsw i64 %sp, 4
  %pnt_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nt_4
  %vnt_4 = load i64, ptr %pnt_4, align 8
  %nt_5 = sub nsw i64 %sp, 5
  %pnt_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nt_5
  %vnt_5 = load i64, ptr %pnt_5, align 8
  %nt_6 = sub nsw i64 %sp, 6
  %pnt_6 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nt_6
  %vnt_6 = load i64, ptr %pnt_6, align 8
  %p_nt6 = inttoptr i64 %vnt_6 to ptr
  %p_nt5 = inttoptr i64 %vnt_5 to ptr
  %p_nt4 = inttoptr i64 %vnt_4 to ptr
  call void @kern_sgemm_nt(ptr %p_nt6, ptr %p_nt5, ptr %p_nt4, i64 %vnt_3, i64 %vnt_2, i64 %vnt_1)
  br label %next_step

op_sgemm_tn:
  %tn_1 = sub nsw i64 %sp, 1
  %ptn_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %tn_1
  %vtn_1 = load i64, ptr %ptn_1, align 8
  %tn_2 = sub nsw i64 %sp, 2
  %ptn_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %tn_2
  %vtn_2 = load i64, ptr %ptn_2, align 8
  %tn_3 = sub nsw i64 %sp, 3
  %ptn_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %tn_3
  %vtn_3 = load i64, ptr %ptn_3, align 8
  %tn_4 = sub nsw i64 %sp, 4
  %ptn_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %tn_4
  %vtn_4 = load i64, ptr %ptn_4, align 8
  %tn_5 = sub nsw i64 %sp, 5
  %ptn_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %tn_5
  %vtn_5 = load i64, ptr %ptn_5, align 8
  %tn_6 = sub nsw i64 %sp, 6
  %ptn_6 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %tn_6
  %vtn_6 = load i64, ptr %ptn_6, align 8
  %p_tn6 = inttoptr i64 %vtn_6 to ptr
  %p_tn5 = inttoptr i64 %vtn_5 to ptr
  %p_tn4 = inttoptr i64 %vtn_4 to ptr
  call void @kern_sgemm_tn(ptr %p_tn6, ptr %p_tn5, ptr %p_tn4, i64 %vtn_3, i64 %vtn_2, i64 %vtn_1)
  br label %next_step

op_sgemm_nn:
  %nn_1 = sub nsw i64 %sp, 1
  %pnn_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nn_1
  %vnn_1 = load i64, ptr %pnn_1, align 8
  %nn_2 = sub nsw i64 %sp, 2
  %pnn_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nn_2
  %vnn_2 = load i64, ptr %pnn_2, align 8
  %nn_3 = sub nsw i64 %sp, 3
  %pnn_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nn_3
  %vnn_3 = load i64, ptr %pnn_3, align 8
  %nn_4 = sub nsw i64 %sp, 4
  %pnn_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nn_4
  %vnn_4 = load i64, ptr %pnn_4, align 8
  %nn_5 = sub nsw i64 %sp, 5
  %pnn_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nn_5
  %vnn_5 = load i64, ptr %pnn_5, align 8
  %nn_6 = sub nsw i64 %sp, 6
  %pnn_6 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %nn_6
  %vnn_6 = load i64, ptr %pnn_6, align 8
  %p_nn6 = inttoptr i64 %vnn_6 to ptr
  %p_nn5 = inttoptr i64 %vnn_5 to ptr
  %p_nn4 = inttoptr i64 %vnn_4 to ptr
  call void @kern_sgemm_nn(ptr %p_nn6, ptr %p_nn5, ptr %p_nn4, i64 %vnn_3, i64 %vnn_2, i64 %vnn_1)
  br label %next_step

op_silufwd:
  %sf_1 = sub nsw i64 %sp, 1
  %psf_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sf_1
  %vsf_1 = load i64, ptr %psf_1, align 8
  %sf_2 = sub nsw i64 %sp, 2
  %psf_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sf_2
  %vsf_2 = load i64, ptr %psf_2, align 8
  %sf_3 = sub nsw i64 %sp, 3
  %psf_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sf_3
  %vsf_3 = load i64, ptr %psf_3, align 8
  %p_sf3 = inttoptr i64 %vsf_3 to ptr
  %p_sf2 = inttoptr i64 %vsf_2 to ptr
  call void @kern_silu_fwd(ptr %p_sf3, ptr %p_sf2, i64 %vsf_1)
  br label %next_step

op_silubwd:
  %sb_1 = sub nsw i64 %sp, 1
  %psb_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sb_1
  %vsb_1 = load i64, ptr %psb_1, align 8
  %sb_2 = sub nsw i64 %sp, 2
  %psb_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sb_2
  %vsb_2 = load i64, ptr %psb_2, align 8
  %sb_3 = sub nsw i64 %sp, 3
  %psb_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sb_3
  %vsb_3 = load i64, ptr %psb_3, align 8
  %sb_4 = sub nsw i64 %sp, 4
  %psb_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sb_4
  %vsb_4 = load i64, ptr %psb_4, align 8
  %p_sb4 = inttoptr i64 %vsb_4 to ptr
  %p_sb3 = inttoptr i64 %vsb_3 to ptr
  %p_sb2 = inttoptr i64 %vsb_2 to ptr
  call void @kern_silu_bwd(ptr %p_sb4, ptr %p_sb3, ptr %p_sb2, i64 %vsb_1)
  br label %next_step

op_cebwd:
  %ce_1 = sub nsw i64 %sp, 1
  %pce_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ce_1
  %vce_1 = load i64, ptr %pce_1, align 8
  %ce_2 = sub nsw i64 %sp, 2
  %pce_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ce_2
  %vce_2 = load i64, ptr %pce_2, align 8
  %ce_3 = sub nsw i64 %sp, 3
  %pce_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ce_3
  %vce_3 = load i64, ptr %pce_3, align 8
  %ce_4 = sub nsw i64 %sp, 4
  %pce_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ce_4
  %vce_4 = load i64, ptr %pce_4, align 8
  %ce_5 = sub nsw i64 %sp, 5
  %pce_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ce_5
  %vce_5 = load i64, ptr %pce_5, align 8
  %p_ce5 = inttoptr i64 %vce_5 to ptr
  %p_ce4 = inttoptr i64 %vce_4 to ptr
  %p_ce3 = inttoptr i64 %vce_3 to ptr
  %ce_res = call i64 @kern_ce_loss_bwd(ptr %p_ce5, ptr %p_ce4, ptr %p_ce3, i64 %vce_2, i64 %vce_1)
  store i64 %ce_res, ptr %pce_5, align 8
  br label %next_step

op_adamw:
  %aw_1 = sub nsw i64 %sp, 1
  %paw_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_1
  %vaw_1 = load i64, ptr %paw_1, align 8
  %aw_2 = sub nsw i64 %sp, 2
  %paw_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_2
  %vaw_2 = load i64, ptr %paw_2, align 8
  %aw_3 = sub nsw i64 %sp, 3
  %paw_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_3
  %vaw_3 = load i64, ptr %paw_3, align 8
  %aw_4 = sub nsw i64 %sp, 4
  %paw_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_4
  %vaw_4 = load i64, ptr %paw_4, align 8
  %aw_5 = sub nsw i64 %sp, 5
  %paw_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_5
  %vaw_5 = load i64, ptr %paw_5, align 8
  %aw_6 = sub nsw i64 %sp, 6
  %paw_6 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_6
  %vaw_6 = load i64, ptr %paw_6, align 8
  %aw_7 = sub nsw i64 %sp, 7
  %paw_7 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_7
  %vaw_7 = load i64, ptr %paw_7, align 8
  %aw_8 = sub nsw i64 %sp, 8
  %paw_8 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %aw_8
  %vaw_8 = load i64, ptr %paw_8, align 8
  %p_aw8 = inttoptr i64 %vaw_8 to ptr
  %p_aw7 = inttoptr i64 %vaw_7 to ptr
  %p_aw6 = inttoptr i64 %vaw_6 to ptr
  %p_aw5 = inttoptr i64 %vaw_5 to ptr
  call void @kern_adamw(ptr %p_aw8, ptr %p_aw7, ptr %p_aw6, ptr %p_aw5, i64 %vaw_4, i64 %vaw_3, i64 %vaw_2, i64 %vaw_1)
  br label %next_step

op_gchk:
  %gc_1 = sub nsw i64 %sp, 1
  %pgc_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_1
  %vgc_1 = load i64, ptr %pgc_1, align 8
  %gc_2 = sub nsw i64 %sp, 2
  %pgc_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_2
  %vgc_2 = load i64, ptr %pgc_2, align 8
  %gc_3 = sub nsw i64 %sp, 3
  %pgc_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_3
  %vgc_3 = load i64, ptr %pgc_3, align 8
  %gc_4 = sub nsw i64 %sp, 4
  %pgc_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_4
  %vgc_4 = load i64, ptr %pgc_4, align 8
  %gc_5 = sub nsw i64 %sp, 5
  %pgc_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_5
  %vgc_5 = load i64, ptr %pgc_5, align 8
  %gc_6 = sub nsw i64 %sp, 6
  %pgc_6 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_6
  %vgc_6 = load i64, ptr %pgc_6, align 8
  %gc_7 = sub nsw i64 %sp, 7
  %pgc_7 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_7
  %vgc_7 = load i64, ptr %pgc_7, align 8
  %gc_8 = sub nsw i64 %sp, 8
  %pgc_8 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_8
  %vgc_8 = load i64, ptr %pgc_8, align 8
  %gc_9 = sub nsw i64 %sp, 9
  %pgc_9 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_9
  %vgc_9 = load i64, ptr %pgc_9, align 8
  %gc_10 = sub nsw i64 %sp, 10
  %pgc_10 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %gc_10
  %vgc_10 = load i64, ptr %pgc_10, align 8
  %p_gc10 = inttoptr i64 %vgc_10 to ptr
  %p_gc9  = inttoptr i64 %vgc_9 to ptr
  %p_gc8  = inttoptr i64 %vgc_8 to ptr
  %p_gc7  = inttoptr i64 %vgc_7 to ptr
  %p_gc6  = inttoptr i64 %vgc_6 to ptr
  %p_gc5  = inttoptr i64 %vgc_5 to ptr
  %p_gc4  = inttoptr i64 %vgc_4 to ptr
  %p_gc3  = inttoptr i64 %vgc_3 to ptr
  %p_gc2  = inttoptr i64 %vgc_2 to ptr
  %p_gc1  = inttoptr i64 %vgc_1 to ptr
  %gc_res = call i64 @kern_grad_check(ptr %p_gc10, ptr %p_gc9, ptr %p_gc8, ptr %p_gc7, ptr %p_gc6, ptr %p_gc5, ptr %p_gc4, ptr %p_gc3, ptr %p_gc2, ptr %p_gc1)
  store i64 %gc_res, ptr %pgc_10, align 8
  br label %next_step

op_reptr:
  %rt_1 = sub nsw i64 %sp, 1
  %prt_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_1
  %vrt_1 = load i64, ptr %prt_1, align 8
  %rt_2 = sub nsw i64 %sp, 2
  %prt_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_2
  %vrt_2 = load i64, ptr %prt_2, align 8
  %rt_3 = sub nsw i64 %sp, 3
  %prt_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_3
  %vrt_3 = load i64, ptr %prt_3, align 8
  %rt_4 = sub nsw i64 %sp, 4
  %prt_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_4
  %vrt_4 = load i64, ptr %prt_4, align 8
  %rt_5 = sub nsw i64 %sp, 5
  %prt_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_5
  %vrt_5 = load i64, ptr %prt_5, align 8
  %rt_6 = sub nsw i64 %sp, 6
  %prt_6 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_6
  %vrt_6 = load i64, ptr %prt_6, align 8
  %rt_7 = sub nsw i64 %sp, 7
  %prt_7 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_7
  %vrt_7 = load i64, ptr %prt_7, align 8
  %rt_8 = sub nsw i64 %sp, 8
  %prt_8 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_8
  %vrt_8 = load i64, ptr %prt_8, align 8
  %rt_9 = sub nsw i64 %sp, 9
  %prt_9 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %rt_9
  %vrt_9 = load i64, ptr %prt_9, align 8
  %p_rt5 = inttoptr i64 %vrt_5 to ptr
  %p_rt3 = inttoptr i64 %vrt_3 to ptr
  %p_rt2 = inttoptr i64 %vrt_2 to ptr
  %p_rt1 = inttoptr i64 %vrt_1 to ptr
  call void @kern_report_train(i64 %vrt_9, i64 %vrt_8, i64 %vrt_7, i64 %vrt_6, ptr %p_rt5, i64 %vrt_4, ptr %p_rt3, ptr %p_rt2, ptr %p_rt1)
  br label %next_step

op_sgemm_nts:
  %ns_1 = sub nsw i64 %sp, 1
  %ns_2 = sub nsw i64 %sp, 2
  %ns_3 = sub nsw i64 %sp, 3
  %ns_4 = sub nsw i64 %sp, 4
  %ns_5 = sub nsw i64 %sp, 5
  %ns_6 = sub nsw i64 %sp, 6
  %ns_7 = sub nsw i64 %sp, 7
  %pns_1 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ns_1
  %pns_2 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ns_2
  %pns_3 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ns_3
  %pns_4 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ns_4
  %pns_5 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ns_5
  %pns_6 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ns_6
  %pns_7 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %ns_7
  %vns_1 = load i64, ptr %pns_1, align 8
  %vns_2 = load i64, ptr %pns_2, align 8
  %vns_3 = load i64, ptr %pns_3, align 8
  %vns_4 = load i64, ptr %pns_4, align 8
  %vns_5 = load i64, ptr %pns_5, align 8
  %vns_6 = load i64, ptr %pns_6, align 8
  %vns_7 = load i64, ptr %pns_7, align 8
  %p_ns7 = inttoptr i64 %vns_7 to ptr
  %p_ns6 = inttoptr i64 %vns_6 to ptr
  %p_ns5 = inttoptr i64 %vns_5 to ptr
  %p_ns4 = inttoptr i64 %vns_4 to ptr
  call void @kern_sgemm_nt_silu(ptr %p_ns7, ptr %p_ns6, ptr %p_ns5, ptr %p_ns4, i64 %vns_3, i64 %vns_2, i64 %vns_1)
  br label %next_step

next_step:
  %ip.next = phi i64 [ %target_ip, %op_call ], [ %ip_ex, %op_exit_pop ], [ %ip_lit, %op_lit ],
                     [ %ip_br, %op_branch ], [ %ip_0b, %op_0branch ], [ %ip1, %op_do ],
                     [ %ip_lp, %op_loop ], [ %ip1, %op_i ], [ %ip1, %op_j ], [ %ip_al, %op_addlit ],
                     [ %ip1, %op_dup ], [ %ip1, %op_drop ], [ %ip1, %op_swap ],
                     [ %ip1, %op_over ], [ %ip1, %op_rot ], [ %ip1, %op_nip ],
                     [ %ip1, %op_2dup ], [ %ip1, %op_2drop ], [ %ip1, %op_tor ],
                     [ %ip1, %op_rfrom ], [ %ip1, %op_rfetch ], [ %ip1, %op_add ],
                     [ %ip1, %op_sub ], [ %ip1, %op_mul ], [ %ip1, %op_div ],
                     [ %ip1, %op_mod ], [ %ip1, %op_1plus ], [ %ip1, %op_1minus ],
                     [ %ip1, %op_and ], [ %ip1, %op_or ], [ %ip1, %op_xor ],
                     [ %ip1, %op_lshift ], [ %ip1, %op_rshift ], [ %ip1, %op_arshift ],
                     [ %ip1, %op_min ], [ %ip1, %op_max ], [ %ip1, %op_negate ],
                     [ %ip1, %op_eq ], [ %ip1, %op_ne ], [ %ip1, %op_lt ],
                     [ %ip1, %op_gt ], [ %ip1, %op_zeq ], [ %ip1, %op_zlt ],
                     [ %ip1, %op_zgt ], [ %ip1, %op_fetch ], [ %ip1, %op_store ],
                     [ %ip1, %op_cfetch ], [ %ip1, %op_cstore ], [ %ip1, %op_i8fetch ],
                     [ %ip1, %op_i32fetch ], [ %ip1, %op_i32store ], [ %ip1, %op_cmove_done ],
                     [ %ip1, %op_zero ], [ %ip1, %op_memcmp ], [ %ip1, %op_dot ],
                     [ %ip1, %op_emit ], [ %ip1, %op_cr ], [ %ip1, %op_nowns ], [ %ip1, %op_pstore ],
                     [ %ip1, %op_modelptr ], [ %ip1, %op_vecsptr ], [ %ip1, %op_veccount ],
                     [ %ip1, %op_iters ], [ %ip1, %op_scratch ], [ %ip1, %op_samples ],
                     [ %ip1, %op_vgram ], [ %ip1, %op_vlayer1 ], [ %ip1, %op_vlayer2 ],
                     [ %ip1, %op_vdot64 ], [ %ip1, %op_report ], [ %ip1, %op_tr_init ], [ %ip1, %op_mk_batch ], [ %ip1, %op_embfwd ], [ %ip1, %op_embbwd ], [ %ip1, %op_sgemm_nt ], [ %ip1, %op_sgemm_tn ], [ %ip1, %op_sgemm_nn ], [ %ip1, %op_silufwd ], [ %ip1, %op_silubwd ], [ %ip1, %op_cebwd ], [ %ip1, %op_adamw ], [ %ip1, %op_gchk ], [ %ip1, %op_reptr ], [ %ip1, %op_sgemm_nts ]

  %sp.next = phi i64 [ %sp, %op_call ], [ %sp, %op_exit_pop ], [ %sp_lit, %op_lit ],
                     [ %sp, %op_branch ], [ %sp_0b, %op_0branch ], [ %sp_do2, %op_do ],
                     [ %sp, %op_loop ], [ %sp_i, %op_i ], [ %sp_j, %op_j ], [ %sp, %op_addlit ],
                     [ %sp_dup, %op_dup ], [ %sp_drop, %op_drop ], [ %sp, %op_swap ],
                     [ %sp_over, %op_over ], [ %sp, %op_rot ], [ %np1, %op_nip ],
                     [ %sp_2dup, %op_2dup ], [ %sp_2drop, %op_2drop ], [ %sp_tor, %op_tor ],
                     [ %sp_rf, %op_rfrom ], [ %sp_rg, %op_rfetch ], [ %ad1, %op_add ],
                     [ %sb1, %op_sub ], [ %ml1, %op_mul ], [ %dv1, %op_div ],
                     [ %md1, %op_mod ], [ %sp, %op_1plus ], [ %sp, %op_1minus ],
                     [ %an1, %op_and ], [ %or1, %op_or ], [ %xr1, %op_xor ],
                     [ %ls1, %op_lshift ], [ %rs1, %op_rshift ], [ %ar1, %op_arshift ],
                     [ %mn1, %op_min ], [ %mx1, %op_max ], [ %sp, %op_negate ],
                     [ %eq1, %op_eq ], [ %ne1, %op_ne ], [ %lt1, %op_lt ],
                     [ %gt1, %op_gt ], [ %sp, %op_zeq ], [ %sp, %op_zlt ],
                     [ %sp, %op_zgt ], [ %sp, %op_fetch ], [ %st2, %op_store ],
                     [ %sp, %op_cfetch ], [ %cs2, %op_cstore ], [ %sp, %op_i8fetch ],
                     [ %sp, %op_i32fetch ], [ %w322, %op_i32store ], [ %cm3, %op_cmove_done ],
                     [ %zr2, %op_zero ], [ %mc2, %op_memcmp ], [ %dt1, %op_dot ],
                     [ %em1, %op_emit ], [ %sp, %op_cr ], [ %sp_ns, %op_nowns ], [ %ps2, %op_pstore ],
                     [ %sp_mp, %op_modelptr ], [ %sp_vp, %op_vecsptr ], [ %sp_vc, %op_veccount ],
                     [ %sp_it, %op_iters ], [ %sp_sc, %op_scratch ], [ %sp_sm, %op_samples ],
                     [ %vg4, %op_vgram ], [ %l15, %op_vlayer1 ], [ %l26, %op_vlayer2 ],
                     [ %vd1, %op_vdot64 ], [ %rp5, %op_report ], [ %ti_3, %op_tr_init ], [ %mb_3, %op_mk_batch ], [ %ef_5, %op_embfwd ], [ %eb_5, %op_embbwd ], [ %nt_6, %op_sgemm_nt ], [ %tn_6, %op_sgemm_tn ], [ %nn_6, %op_sgemm_nn ], [ %sf_3, %op_silufwd ], [ %sb_4, %op_silubwd ], [ %ce_4, %op_cebwd ], [ %aw_8, %op_adamw ], [ %gc_9, %op_gchk ], [ %rt_9, %op_reptr ], [ %ns_7, %op_sgemm_nts ]

  %rsp.next = phi i64 [ %rsp_call, %op_call ], [ %rsp_ex, %op_exit_pop ], [ %rsp, %op_lit ],
                      [ %rsp, %op_branch ], [ %rsp, %op_0branch ], [ %rsp, %op_do ],
                      [ %rsp, %op_loop ], [ %rsp, %op_i ], [ %rsp, %op_j ], [ %rsp, %op_addlit ],
                      [ %rsp, %op_dup ], [ %rsp, %op_drop ], [ %rsp, %op_swap ],
                      [ %rsp, %op_over ], [ %rsp, %op_rot ], [ %rsp, %op_nip ],
                      [ %rsp, %op_2dup ], [ %rsp, %op_2drop ], [ %rsp_tor, %op_tor ],
                      [ %rsp_rf, %op_rfrom ], [ %rsp, %op_rfetch ], [ %rsp, %op_add ],
                      [ %rsp, %op_sub ], [ %rsp, %op_mul ], [ %rsp, %op_div ],
                      [ %rsp, %op_mod ], [ %rsp, %op_1plus ], [ %rsp, %op_1minus ],
                      [ %rsp, %op_and ], [ %rsp, %op_or ], [ %rsp, %op_xor ],
                      [ %rsp, %op_lshift ], [ %rsp, %op_rshift ], [ %rsp, %op_arshift ],
                      [ %rsp, %op_min ], [ %rsp, %op_max ], [ %rsp, %op_negate ],
                      [ %rsp, %op_eq ], [ %rsp, %op_ne ], [ %rsp, %op_lt ],
                      [ %rsp, %op_gt ], [ %rsp, %op_zeq ], [ %rsp, %op_zlt ],
                      [ %rsp, %op_zgt ], [ %rsp, %op_fetch ], [ %rsp, %op_store ],
                      [ %rsp, %op_cfetch ], [ %rsp, %op_cstore ], [ %rsp, %op_i8fetch ],
                      [ %rsp, %op_i32fetch ], [ %rsp, %op_i32store ], [ %rsp, %op_cmove_done ],
                      [ %rsp, %op_zero ], [ %rsp, %op_memcmp ], [ %rsp, %op_dot ],
                      [ %rsp, %op_emit ], [ %rsp, %op_cr ], [ %rsp, %op_nowns ], [ %rsp, %op_pstore ],
                      [ %rsp, %op_modelptr ], [ %rsp, %op_vecsptr ], [ %rsp, %op_veccount ],
                      [ %rsp, %op_iters ], [ %rsp, %op_scratch ], [ %rsp, %op_samples ],
                      [ %rsp, %op_vgram ], [ %rsp, %op_vlayer1 ], [ %rsp, %op_vlayer2 ],
                      [ %rsp, %op_vdot64 ], [ %rsp, %op_report ], [ %rsp, %op_tr_init ], [ %rsp, %op_mk_batch ], [ %rsp, %op_embfwd ], [ %rsp, %op_embbwd ], [ %rsp, %op_sgemm_nt ], [ %rsp, %op_sgemm_tn ], [ %rsp, %op_sgemm_nn ], [ %rsp, %op_silufwd ], [ %rsp, %op_silubwd ], [ %rsp, %op_cebwd ], [ %rsp, %op_adamw ], [ %rsp, %op_gchk ], [ %rsp, %op_reptr ], [ %rsp, %op_sgemm_nts ]

  %lsp.next = phi i64 [ %lsp, %op_call ], [ %lsp, %op_exit_pop ], [ %lsp, %op_lit ],
                      [ %lsp, %op_branch ], [ %lsp, %op_0branch ], [ %lsp_do, %op_do ],
                      [ %lsp_lp, %op_loop ], [ %lsp, %op_i ], [ %lsp, %op_j ], [ %lsp, %op_addlit ],
                      [ %lsp, %op_dup ], [ %lsp, %op_drop ], [ %lsp, %op_swap ],
                      [ %lsp, %op_over ], [ %lsp, %op_rot ], [ %lsp, %op_nip ],
                      [ %lsp, %op_2dup ], [ %lsp, %op_2drop ], [ %lsp, %op_tor ],
                      [ %lsp, %op_rfrom ], [ %lsp, %op_rfetch ], [ %lsp, %op_add ],
                      [ %lsp, %op_sub ], [ %lsp, %op_mul ], [ %lsp, %op_div ],
                      [ %lsp, %op_mod ], [ %lsp, %op_1plus ], [ %lsp, %op_1minus ],
                      [ %lsp, %op_and ], [ %lsp, %op_or ], [ %lsp, %op_xor ],
                      [ %lsp, %op_lshift ], [ %lsp, %op_rshift ], [ %lsp, %op_arshift ],
                      [ %lsp, %op_min ], [ %lsp, %op_max ], [ %lsp, %op_negate ],
                      [ %lsp, %op_eq ], [ %lsp, %op_ne ], [ %lsp, %op_lt ],
                      [ %lsp, %op_gt ], [ %lsp, %op_zeq ], [ %lsp, %op_zlt ],
                      [ %lsp, %op_zgt ], [ %lsp, %op_fetch ], [ %lsp, %op_store ],
                      [ %lsp, %op_cfetch ], [ %lsp, %op_cstore ], [ %lsp, %op_i8fetch ],
                      [ %lsp, %op_i32fetch ], [ %lsp, %op_i32store ], [ %lsp, %op_cmove_done ],
                      [ %lsp, %op_zero ], [ %lsp, %op_memcmp ], [ %lsp, %op_dot ],
                      [ %lsp, %op_emit ], [ %lsp, %op_cr ], [ %lsp, %op_nowns ], [ %lsp, %op_pstore ],
                      [ %lsp, %op_modelptr ], [ %lsp, %op_vecsptr ], [ %lsp, %op_veccount ],
                      [ %lsp, %op_iters ], [ %lsp, %op_scratch ], [ %lsp, %op_samples ],
                      [ %lsp, %op_vgram ], [ %lsp, %op_vlayer1 ], [ %lsp, %op_vlayer2 ],
                      [ %lsp, %op_vdot64 ], [ %lsp, %op_report ], [ %lsp, %op_tr_init ], [ %lsp, %op_mk_batch ], [ %lsp, %op_embfwd ], [ %lsp, %op_embbwd ], [ %lsp, %op_sgemm_nt ], [ %lsp, %op_sgemm_tn ], [ %lsp, %op_sgemm_nn ], [ %lsp, %op_silufwd ], [ %lsp, %op_silubwd ], [ %lsp, %op_cebwd ], [ %lsp, %op_adamw ], [ %lsp, %op_gchk ], [ %lsp, %op_reptr ], [ %lsp, %op_sgemm_nts ]
  br label %dispatch

vm_halt:
  store i64 %sp, ptr @dstack_sp, align 8
  ret void
}

; ============================================================================
; SECTION 4: Forth Lexer & Outer Interpreter / Compiler
; ============================================================================

; Read next whitespace-delimited token from %src starting at *%pos into @tok_buf.
; Handles '\' line comments and '( ... )' comments. Returns 1 if token found, 0 on EOF.
define internal i1 @next_token(ptr %src, i64 %len, ptr %pos_ptr) {
entry:
  br label %skip_ws

skip_ws:
  %p0 = load i64, ptr %pos_ptr, align 8
  %eof0 = icmp sge i64 %p0, %len
  br i1 %eof0, label %ret_eof, label %chk_ws

chk_ws:
  %cp0 = getelementptr inbounds i8, ptr %src, i64 %p0
  %c0 = load i8, ptr %cp0, align 1
  %is_ws = icmp ule i8 %c0, 32
  br i1 %is_ws, label %adv_ws, label %chk_backslash

adv_ws:
  %p0n = add nuw nsw i64 %p0, 1
  store i64 %p0n, ptr %pos_ptr, align 8
  br label %skip_ws

chk_backslash:
  %is_bs = icmp eq i8 %c0, 92 ; '\'
  br i1 %is_bs, label %skip_line, label %chk_lparen

skip_line:
  %pl = load i64, ptr %pos_ptr, align 8
  %eofl = icmp sge i64 %pl, %len
  br i1 %eofl, label %ret_eof, label %skip_line_ch

skip_line_ch:
  %cpl = getelementptr inbounds i8, ptr %src, i64 %pl
  %cl = load i8, ptr %cpl, align 1
  %pln = add nuw nsw i64 %pl, 1
  store i64 %pln, ptr %pos_ptr, align 8
  %is_nl = icmp eq i8 %cl, 10
  br i1 %is_nl, label %skip_ws, label %skip_line

chk_lparen:
  %is_lp = icmp eq i8 %c0, 40 ; '('
  br i1 %is_lp, label %chk_lp_space, label %read_tok

chk_lp_space:
  %p1 = add nuw nsw i64 %p0, 1
  %eof1 = icmp sge i64 %p1, %len
  br i1 %eof1, label %read_tok, label %chk_lp_sp2

chk_lp_sp2:
  %cp1 = getelementptr inbounds i8, ptr %src, i64 %p1
  %c1 = load i8, ptr %cp1, align 1
  %is_sp1 = icmp ule i8 %c1, 32
  br i1 %is_sp1, label %skip_paren, label %read_tok

skip_paren:
  %pp = load i64, ptr %pos_ptr, align 8
  %eofp = icmp sge i64 %pp, %len
  br i1 %eofp, label %ret_eof, label %skip_paren_ch

skip_paren_ch:
  %cpp = getelementptr inbounds i8, ptr %src, i64 %pp
  %cp = load i8, ptr %cpp, align 1
  %ppn = add nuw nsw i64 %pp, 1
  store i64 %ppn, ptr %pos_ptr, align 8
  %is_rp = icmp eq i8 %cp, 41 ; ')'
  br i1 %is_rp, label %skip_ws, label %skip_paren

read_tok:
  br label %tok_loop

tok_loop:
  %ti = phi i64 [ 0, %read_tok ], [ %ti.next, %do_st ]
  %pt = load i64, ptr %pos_ptr, align 8
  %eoft = icmp sge i64 %pt, %len
  br i1 %eoft, label %tok_done, label %tok_chk

tok_chk:
  %cpt = getelementptr inbounds i8, ptr %src, i64 %pt
  %ct = load i8, ptr %cpt, align 1
  %is_end = icmp ule i8 %ct, 32
  br i1 %is_end, label %tok_done, label %tok_store

tok_store:
  %ptn = add nuw nsw i64 %pt, 1
  store i64 %ptn, ptr %pos_ptr, align 8
  %can_st = icmp ult i64 %ti, 63
  br i1 %can_st, label %do_st, label %tok_loop_skip

do_st:
  %dstp = getelementptr inbounds [64 x i8], ptr @tok_buf, i64 0, i64 %ti
  store i8 %ct, ptr %dstp, align 1
  %ti.next = add nuw nsw i64 %ti, 1
  br label %tok_loop

tok_loop_skip:
  br label %tok_done

tok_done:
  %nul_p = getelementptr inbounds [64 x i8], ptr @tok_buf, i64 0, i64 %ti
  store i8 0, ptr %nul_p, align 1
  ret i1 true

ret_eof:
  ret i1 false
}

; Push / pop compile-time control stack
define internal void @cpush(i64 %v) {
  %p = load i64, ptr @csp, align 8
  %slot = getelementptr inbounds [256 x i64], ptr @cstack, i64 0, i64 %p
  store i64 %v, ptr %slot, align 8
  %p1 = add nuw nsw i64 %p, 1
  store i64 %p1, ptr @csp, align 8
  ret void
}

define internal i64 @cpop() {
  %p = load i64, ptr @csp, align 8
  %p1 = sub nsw i64 %p, 1
  store i64 %p1, ptr @csp, align 8
  %slot = getelementptr inbounds [256 x i64], ptr @cstack, i64 0, i64 %p1
  %v = load i64, ptr %slot, align 8
  ret i64 %v
}

; Register all built-in primitives
define internal void @init_dict() {
  call void @dict_add(ptr @wn_exit,     i64 0)
  call void @dict_add(ptr @wn_i,        i64 6)
  call void @dict_add(ptr @wn_j,        i64 7)
  call void @dict_add(ptr @wn_dup,      i64 10)
  call void @dict_add(ptr @wn_drop,     i64 11)
  call void @dict_add(ptr @wn_swap,     i64 12)
  call void @dict_add(ptr @wn_over,     i64 13)
  call void @dict_add(ptr @wn_rot,      i64 14)
  call void @dict_add(ptr @wn_nip,      i64 15)
  call void @dict_add(ptr @wn_2dup,     i64 16)
  call void @dict_add(ptr @wn_2drop,    i64 17)
  call void @dict_add(ptr @wn_tor,      i64 18)
  call void @dict_add(ptr @wn_rfrom,    i64 19)
  call void @dict_add(ptr @wn_rfetch,   i64 20)
  call void @dict_add(ptr @wn_add,      i64 21)
  call void @dict_add(ptr @wn_sub,      i64 22)
  call void @dict_add(ptr @wn_mul,      i64 23)
  call void @dict_add(ptr @wn_div,      i64 24)
  call void @dict_add(ptr @wn_mod,      i64 25)
  call void @dict_add(ptr @wn_1plus,    i64 26)
  call void @dict_add(ptr @wn_1minus,   i64 27)
  call void @dict_add(ptr @wn_and,      i64 28)
  call void @dict_add(ptr @wn_or,       i64 29)
  call void @dict_add(ptr @wn_xor,      i64 30)
  call void @dict_add(ptr @wn_lshift,   i64 31)
  call void @dict_add(ptr @wn_rshift,   i64 32)
  call void @dict_add(ptr @wn_arshift,  i64 33)
  call void @dict_add(ptr @wn_min,      i64 34)
  call void @dict_add(ptr @wn_max,      i64 35)
  call void @dict_add(ptr @wn_negate,   i64 36)
  call void @dict_add(ptr @wn_eq,       i64 37)
  call void @dict_add(ptr @wn_ne,       i64 38)
  call void @dict_add(ptr @wn_lt,       i64 39)
  call void @dict_add(ptr @wn_gt,       i64 40)
  call void @dict_add(ptr @wn_zeq,      i64 41)
  call void @dict_add(ptr @wn_zlt,      i64 42)
  call void @dict_add(ptr @wn_zgt,      i64 43)
  call void @dict_add(ptr @wn_fetch,    i64 44)
  call void @dict_add(ptr @wn_store,    i64 45)
  call void @dict_add(ptr @wn_pstore,   i64 58)
  call void @dict_add(ptr @wn_cfetch,   i64 46)
  call void @dict_add(ptr @wn_cstore,   i64 47)
  call void @dict_add(ptr @wn_i8fetch,  i64 48)
  call void @dict_add(ptr @wn_i32fetch, i64 49)
  call void @dict_add(ptr @wn_i32store, i64 50)
  call void @dict_add(ptr @wn_cmove,    i64 51)
  call void @dict_add(ptr @wn_zero,     i64 52)
  call void @dict_add(ptr @wn_memcmp,   i64 53)
  call void @dict_add(ptr @wn_dot,      i64 54)
  call void @dict_add(ptr @wn_emit,     i64 55)
  call void @dict_add(ptr @wn_cr,       i64 56)
  call void @dict_add(ptr @wn_nowns,    i64 57)
  call void @dict_add(ptr @wn_modelptr, i64 60)
  call void @dict_add(ptr @wn_vecsptr,  i64 61)
  call void @dict_add(ptr @wn_veccount, i64 62)
  call void @dict_add(ptr @wn_iters,    i64 63)
  call void @dict_add(ptr @wn_scratch,  i64 64)
  call void @dict_add(ptr @wn_samples,  i64 65)
  call void @dict_add(ptr @wn_vgram,    i64 70)
  call void @dict_add(ptr @wn_vlayer1,  i64 71)
  call void @dict_add(ptr @wn_vlayer2,  i64 72)
  call void @dict_add(ptr @wn_vdot64,   i64 73)
  call void @dict_add(ptr @wn_report,   i64 74)
  call void @dict_add(ptr @wn_tr_init,  i64 90)
  call void @dict_add(ptr @wn_mk_batch, i64 91)
  call void @dict_add(ptr @wn_embfwd,   i64 92)
  call void @dict_add(ptr @wn_embbwd,   i64 93)
  call void @dict_add(ptr @wn_sgemm_nt, i64 94)
  call void @dict_add(ptr @wn_sgemm_tn, i64 95)
  call void @dict_add(ptr @wn_sgemm_nn, i64 96)
  call void @dict_add(ptr @wn_silufwd,  i64 97)
  call void @dict_add(ptr @wn_silubwd,  i64 98)
  call void @dict_add(ptr @wn_cebwd,    i64 99)
  call void @dict_add(ptr @wn_adamw,    i64 100)
  call void @dict_add(ptr @wn_gchk,     i64 101)
  call void @dict_add(ptr @wn_reptr,    i64 102)
  call void @dict_add(ptr @wn_sgemm_nts, i64 103)
  ret void
}

; Interpret and execute a Forth source buffer
define internal void @forth_eval(ptr %src, i64 %len) {
entry:
  %pos = alloca i64, align 8
  %num = alloca i64, align 8
  store i64 0, ptr %pos, align 8
  br label %loop

loop:
  %has = call i1 @next_token(ptr %src, i64 %len, ptr %pos)
  br i1 %has, label %handle, label %done

handle:
  ; Check special compiler / defining keywords
  %is_col = call i1 @streq_ci(ptr @tok_buf, ptr @kw_colon)
  br i1 %is_col, label %do_colon, label %chk_semi

do_colon:
  %has_nm = call i1 @next_token(ptr %src, i64 %len, ptr %pos)
  %h_col = load i64, ptr @here, align 8
  %op_col = add nuw nsw i64 %h_col, 1000
  call void @dict_add(ptr @tok_buf, i64 %op_col)
  store i64 1, ptr @compiling, align 8
  br label %loop

chk_semi:
  %is_semi = call i1 @streq_ci(ptr @tok_buf, ptr @kw_semi)
  br i1 %is_semi, label %do_semi, label %chk_const

do_semi:
  call void @emit_cell(i64 0) ; OP_EXIT
  store i64 0, ptr @compiling, align 8
  br label %loop

chk_const:
  %is_const = call i1 @streq_ci(ptr @tok_buf, ptr @kw_const)
  br i1 %is_const, label %do_const, label %chk_var

do_const:
  %has_cn = call i1 @next_token(ptr %src, i64 %len, ptr %pos)
  %sp_c = load i64, ptr @dstack_sp, align 8
  %sp_c1 = sub nsw i64 %sp_c, 1
  store i64 %sp_c1, ptr @dstack_sp, align 8
  %pc = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_c1
  %cval = load i64, ptr %pc, align 8
  call void @dict_add_kind(ptr @tok_buf, i64 %cval, i8 1)
  br label %loop

chk_var:
  %is_var = call i1 @streq_ci(ptr @tok_buf, ptr @kw_var)
  br i1 %is_var, label %do_var, label %chk_if

do_var:
  %has_vn = call i1 @next_token(ptr %src, i64 %len, ptr %pos)
  %uh = load i64, ptr @user_here, align 8
  %vptr = getelementptr inbounds [4096 x i8], ptr @user_mem, i64 0, i64 %uh
  %vaddr = ptrtoint ptr %vptr to i64
  %uh1 = add nuw nsw i64 %uh, 8
  store i64 %uh1, ptr @user_here, align 8
  call void @dict_add_kind(ptr @tok_buf, i64 %vaddr, i8 1)
  br label %loop

chk_if:
  %is_if = call i1 @streq_ci(ptr @tok_buf, ptr @kw_if)
  br i1 %is_if, label %do_if, label %chk_else

do_if:
  call void @emit_cell(i64 3) ; OP_0BRANCH
  %h_if = load i64, ptr @here, align 8
  call void @cpush(i64 %h_if)
  call void @emit_cell(i64 0)
  br label %loop

chk_else:
  %is_else = call i1 @streq_ci(ptr @tok_buf, ptr @kw_else)
  br i1 %is_else, label %do_else, label %chk_then

do_else:
  call void @emit_cell(i64 2) ; OP_BRANCH
  %h_el = load i64, ptr @here, align 8
  call void @emit_cell(i64 0)
  %patch_if = call i64 @cpop()
  %h_el_after = load i64, ptr @here, align 8
  %pp_if = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %patch_if
  store i64 %h_el_after, ptr %pp_if, align 8
  call void @cpush(i64 %h_el)
  br label %loop

chk_then:
  %is_then = call i1 @streq_ci(ptr @tok_buf, ptr @kw_then)
  br i1 %is_then, label %do_then, label %chk_begin

do_then:
  %patch_th = call i64 @cpop()
  %h_th = load i64, ptr @here, align 8
  %pp_th = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %patch_th
  store i64 %h_th, ptr %pp_th, align 8
  br label %loop

chk_begin:
  %is_bg = call i1 @streq_ci(ptr @tok_buf, ptr @kw_begin)
  br i1 %is_bg, label %do_begin, label %chk_until

do_begin:
  %h_bg = load i64, ptr @here, align 8
  call void @cpush(i64 %h_bg)
  br label %loop

chk_until:
  %is_un = call i1 @streq_ci(ptr @tok_buf, ptr @kw_until)
  br i1 %is_un, label %do_until, label %chk_do

do_until:
  %tgt_un = call i64 @cpop()
  call void @emit_cell(i64 3) ; OP_0BRANCH
  call void @emit_cell(i64 %tgt_un)
  br label %loop

chk_do:
  %is_do = call i1 @streq_ci(ptr @tok_buf, ptr @kw_do)
  br i1 %is_do, label %do_do, label %chk_loop

do_do:
  call void @emit_cell(i64 4) ; OP_DO
  %h_do = load i64, ptr @here, align 8
  call void @cpush(i64 %h_do)
  br label %loop

chk_loop:
  %is_lp = call i1 @streq_ci(ptr @tok_buf, ptr @kw_loop)
  br i1 %is_lp, label %do_loop, label %lookup_word

do_loop:
  %tgt_lp = call i64 @cpop()
  call void @emit_cell(i64 5) ; OP_LOOP
  call void @emit_cell(i64 %tgt_lp)
  br label %loop

lookup_word:
  %didx = call i64 @dict_find_idx(ptr @tok_buf)
  %found = icmp sge i64 %didx, 0
  br i1 %found, label %word_found, label %try_num

word_found:
  %opp_w = getelementptr inbounds [256 x i64], ptr @dict_ops, i64 0, i64 %didx
  %op = load i64, ptr %opp_w, align 8
  %kp_w = getelementptr inbounds [256 x i8], ptr @dict_kind, i64 0, i64 %didx
  %dk = load i8, ptr %kp_w, align 1
  %is_inline_const = icmp eq i8 %dk, 1
  br i1 %is_inline_const, label %inline_const, label %normal_word

inline_const:
  %comp_ic = load i64, ptr @compiling, align 8
  %is_comp_ic = icmp ne i64 %comp_ic, 0
  br i1 %is_comp_ic, label %compile_ic, label %push_ic

compile_ic:
  call void @emit_cell(i64 1) ; OP_LIT
  call void @emit_cell(i64 %op)
  br label %loop

push_ic:
  %sp_ic = load i64, ptr @dstack_sp, align 8
  %dp_ic = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_ic
  store i64 %op, ptr %dp_ic, align 8
  %sp_ic1 = add nuw nsw i64 %sp_ic, 1
  store i64 %sp_ic1, ptr @dstack_sp, align 8
  br label %loop

normal_word:
  %comp = load i64, ptr @compiling, align 8
  %is_comp = icmp ne i64 %comp, 0
  br i1 %is_comp, label %compile_word, label %exec_word

compile_word:
  %is_plus_op = icmp eq i64 %op, 21
  br i1 %is_plus_op, label %chk_fuse_add, label %emit_normal_op

chk_fuse_add:
  %h_fa = load i64, ptr @here, align 8
  %ge2 = icmp sge i64 %h_fa, 2
  br i1 %ge2, label %chk_prev_lit, label %emit_normal_op

chk_prev_lit:
  %hm2 = sub nsw i64 %h_fa, 2
  %p_hm2 = getelementptr inbounds [4096 x i64], ptr @code, i64 0, i64 %hm2
  %prev_op = load i64, ptr %p_hm2, align 8
  %was_lit = icmp eq i64 %prev_op, 1
  br i1 %was_lit, label %do_fuse_add, label %emit_normal_op

do_fuse_add:
  store i64 8, ptr %p_hm2, align 8 ; OP_ADD_LIT
  br label %loop

emit_normal_op:
  call void @emit_cell(i64 %op)
  br label %loop

exec_word:
  call void @vm_exec(i64 %op)
  br label %loop

try_num:
  %is_num = call i1 @parse_int(ptr @tok_buf, ptr %num)
  br i1 %is_num, label %num_ok, label %unknown_word

num_ok:
  %nval = load i64, ptr %num, align 8
  %comp2 = load i64, ptr @compiling, align 8
  %is_comp2 = icmp ne i64 %comp2, 0
  br i1 %is_comp2, label %compile_num, label %push_num

compile_num:
  call void @emit_cell(i64 1) ; OP_LIT
  call void @emit_cell(i64 %nval)
  br label %loop

push_num:
  %sp_n = load i64, ptr @dstack_sp, align 8
  %dp_n = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_n
  store i64 %nval, ptr %dp_n, align 8
  %sp_n1 = add nuw nsw i64 %sp_n, 1
  store i64 %sp_n1, ptr @dstack_sp, align 8
  br label %loop

unknown_word:
  %ign_u = call i32 (ptr, ...) @printf(ptr @str_err_unk, ptr @tok_buf)
  call void @exit(i32 1)
  unreachable

done:
  ret void
}

; ============================================================================
; SECTION 5: Program Entrypoint (@main in Pure LLVM IR)
; ============================================================================

define i32 @main(i32 %argc, ptr %argv) {
entry:
  %ok_args = icmp sge i32 %argc, 4
  br i1 %ok_args, label %load_args, label %bad_args

bad_args:
  %ign_u = call i32 (ptr, ...) @printf(ptr @str_err_use)
  ret i32 2

load_args:
  %p_a1 = getelementptr inbounds ptr, ptr %argv, i64 1
  %p_a2 = getelementptr inbounds ptr, ptr %argv, i64 2
  %p_a3 = getelementptr inbounds ptr, ptr %argv, i64 3
  %script_path = load ptr, ptr %p_a1, align 8
  %model_path  = load ptr, ptr %p_a2, align 8
  %vecs_path   = load ptr, ptr %p_a3, align 8

  %has_iters = icmp sge i32 %argc, 5
  br i1 %has_iters, label %parse_iters, label %load_model

parse_iters:
  %p_a4 = getelementptr inbounds ptr, ptr %argv, i64 4
  %iters_str = load ptr, ptr %p_a4, align 8
  %it32 = call i32 @atoi(ptr %iters_str)
  %it64 = sext i32 %it32 to i64
  store i64 %it64, ptr @g_iters, align 8
  br label %load_model

load_model:
  %fm = call ptr @fopen(ptr %model_path, ptr @str_rb)
  %fm_ok = icmp ne ptr %fm, null
  br i1 %fm_ok, label %read_model, label %io_err_model

io_err_model:
  %ign_em = call i32 (ptr, ...) @printf(ptr @str_err_io, ptr %model_path)
  ret i32 2

read_model:
  %ign_m1 = call i32 @fseek(ptr %fm, i64 0, i32 2)
  %msz = call i64 @ftell(ptr %fm)
  %ign_m2 = call i32 @fseek(ptr %fm, i64 0, i32 0)
  store i64 %msz, ptr @g_corpus_len, align 8
  %model_buf = call ptr @calloc(i64 1, i64 %msz)
  %ign_rm = call i64 @fread(ptr %model_buf, i64 1, i64 %msz, ptr %fm)
  %ign_cm = call i32 @fclose(ptr %fm)
  %model_i = ptrtoint ptr %model_buf to i64
  store i64 %model_i, ptr @g_model_ptr, align 8

  ; Load packed parity vectors
  %fv = call ptr @fopen(ptr %vecs_path, ptr @str_rb)
  %fv_ok = icmp ne ptr %fv, null
  br i1 %fv_ok, label %read_vecs, label %io_err_vecs

io_err_vecs:
  %ign_ev = call i32 (ptr, ...) @printf(ptr @str_err_io, ptr %vecs_path)
  ret i32 2

read_vecs:
  %cnt_buf = alloca i32, align 4
  %ign_rc = call i64 @fread(ptr %cnt_buf, i64 4, i64 1, ptr %fv)
  %cnt32 = load i32, ptr %cnt_buf, align 4
  %cnt64 = zext i32 %cnt32 to i64
  store i64 %cnt64, ptr @g_vec_count, align 8
  %ign_sk = call i32 @fseek(ptr %fv, i64 64, i32 0)
  %vecs_bytes = mul i64 %cnt64, 192
  %vecs_buf = call ptr @calloc(i64 1, i64 %vecs_bytes)
  %ign_rv = call i64 @fread(ptr %vecs_buf, i64 192, i64 %cnt64, ptr %fv)
  %ign_cv = call i32 @fclose(ptr %fv)
  %vecs_i = ptrtoint ptr %vecs_buf to i64
  store i64 %vecs_i, ptr @g_vecs_ptr, align 8

  ; Allocate 256-byte scratch buffer and latency samples buffer
  %scratch_buf = call ptr @calloc(i64 1, i64 4194304)
  %scratch_i = ptrtoint ptr %scratch_buf to i64
  store i64 %scratch_i, ptr @g_scratch_ptr, align 8

  %iters_v = load i64, ptr @g_iters, align 8
  %total_s = mul i64 %iters_v, %cnt64
  %samples_bytes = shl i64 %total_s, 3
  %samples_buf = call ptr @malloc(i64 %samples_bytes)
  %samples_i = ptrtoint ptr %samples_buf to i64
  store i64 %samples_i, ptr @g_samples_ptr, align 8

  ; Read Forth script file
  %fs = call ptr @fopen(ptr %script_path, ptr @str_rb)
  %fs_ok = icmp ne ptr %fs, null
  br i1 %fs_ok, label %read_script, label %io_err_script

io_err_script:
  %ign_es = call i32 (ptr, ...) @printf(ptr @str_err_io, ptr %script_path)
  ret i32 2

read_script:
  %ign_s1 = call i32 @fseek(ptr %fs, i64 0, i32 2) ; SEEK_END
  %slen = call i64 @ftell(ptr %fs)
  %ign_s2 = call i32 @fseek(ptr %fs, i64 0, i32 0) ; SEEK_SET
  %slen1 = add i64 %slen, 1
  %sbuf = call ptr @calloc(i64 1, i64 %slen1)
  %ign_rs = call i64 @fread(ptr %sbuf, i64 1, i64 %slen, ptr %fs)
  %ign_cs = call i32 @fclose(ptr %fs)

  ; Initialize Forth dictionary and evaluate the Forth program!
  call void @init_dict()
  call void @forth_eval(ptr %sbuf, i64 %slen)

  call void @free(ptr %sbuf)
  call void @free(ptr %samples_buf)
  call void @free(ptr %scratch_buf)
  call void @free(ptr %vecs_buf)
  call void @free(ptr %model_buf)
  ret i32 0
}
