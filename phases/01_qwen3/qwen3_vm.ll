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
declare double @cos(double)
declare double @sin(double)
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
@dstack      = internal global [1024 x i64] zeroinitializer, align 16
@rstack      = internal global [1024 x i64] zeroinitializer, align 16
@lstack      = internal global [512 x i64] zeroinitializer, align 16
@code        = internal global [65536 x i64] zeroinitializer, align 16
@here        = internal global i64 0, align 8
@dstack_sp   = internal global i64 0, align 8

@dict_names  = internal global [512 x [32 x i8]] zeroinitializer, align 16
@dict_ops    = internal global [512 x i64] zeroinitializer, align 16
@dict_kind   = internal global [512 x i8] zeroinitializer, align 16
@dict_count  = internal global i64 0, align 8

@cstack      = internal global [256 x i64] zeroinitializer, align 16
@csp         = internal global i64 0, align 8
@compiling   = internal global i64 0, align 8

@user_mem    = internal global [65536 x i8] zeroinitializer, align 16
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
@rope_ready = internal global i8 0, align 1
@rope_cos   = internal global [1024 x float] zeroinitializer, align 16
@rope_sin   = internal global [1024 x float] zeroinitializer, align 16
@str_qwen3    = private unnamed_addr constant [90 x i8] c"PHASE01_LLVM_FORTH tokens=%lld/16 cosine=%.7f tok_per_sec=%.2f ms_per_tok=%.3f sink=%lld\0A\00"
@wn_vq8mv     = private unnamed_addr constant [12 x i8] c"V-Q8-MATVEC\00"
@wn_vfp32mv   = private unnamed_addr constant [14 x i8] c"V-FP32-MATVEC\00"
@wn_vrmsnorm  = private unnamed_addr constant [10 x i8] c"V-RMSNORM\00"
@wn_vqknrope  = private unnamed_addr constant [14 x i8] c"V-QKNORM-ROPE\00"
@wn_vgqa      = private unnamed_addr constant [11 x i8] c"V-GQA-ATTN\00"
@wn_vswiglu   = private unnamed_addr constant [9 x i8] c"V-SWIGLU\00"
@wn_vvadd     = private unnamed_addr constant [7 x i8] c"V-VADD\00"
@wn_vargmax   = private unnamed_addr constant [9 x i8] c"V-ARGMAX\00"
@wn_vcosine   = private unnamed_addr constant [9 x i8] c"V-COSINE\00"
@wn_repqwen3  = private unnamed_addr constant [13 x i8] c"REPORT-QWEN3\00"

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


; --- Phase 01 Qwen3 AVX2+FMA Kernels ---

; V-Q8-MATVEC: 4-row-blocked AVX2+FMA Q8_0 matvec (32-element blocks)
define internal void @q8_matvec(ptr noalias readonly %x, ptr noalias readonly %wq, ptr noalias readonly %ws, ptr noalias writeonly %out, i64 %rows, i64 %cols) alwaysinline {
entry:
  %nb = lshr i64 %cols, 5
  br label %row_loop
row_loop:
  %r = phi i64 [ 0, %entry ], [ %r.next, %store4 ]
  %r_done = icmp sge i64 %r, %rows
  br i1 %r_done, label %exit, label %blk_pre
blk_pre:
  %r1 = add nuw nsw i64 %r, 1
  %r2 = add nuw nsw i64 %r, 2
  %r3 = add nuw nsw i64 %r, 3
  %qrow0 = mul nsw i64 %r, %cols
  %srow0 = mul nsw i64 %r, %nb
  %qrow1 = add nsw i64 %qrow0, %cols
  %srow1 = add nsw i64 %srow0, %nb
  %qrow2 = add nsw i64 %qrow1, %cols
  %srow2 = add nsw i64 %srow1, %nb
  %qrow3 = add nsw i64 %qrow2, %cols
  %srow3 = add nsw i64 %srow2, %nb
  br label %blk_loop4
blk_loop4:
  %b4 = phi i64 [ 0, %blk_pre ], [ %b4.next, %blk_loop4 ]
  %acc0 = phi <8 x float> [ zeroinitializer, %blk_pre ], [ %acc0.n, %blk_loop4 ]
  %acc1 = phi <8 x float> [ zeroinitializer, %blk_pre ], [ %acc1.n, %blk_loop4 ]
  %acc2 = phi <8 x float> [ zeroinitializer, %blk_pre ], [ %acc2.n, %blk_loop4 ]
  %acc3 = phi <8 x float> [ zeroinitializer, %blk_pre ], [ %acc3.n, %blk_loop4 ]
  %xoff = shl nuw nsw i64 %b4, 5
  %xp0 = getelementptr inbounds float, ptr %x, i64 %xoff
  %xp1 = getelementptr inbounds float, ptr %xp0, i64 8
  %xp2 = getelementptr inbounds float, ptr %xp0, i64 16
  %xp3 = getelementptr inbounds float, ptr %xp0, i64 24
  %xv0 = load <8 x float>, ptr %xp0, align 4
  %xv1 = load <8 x float>, ptr %xp1, align 4
  %xv2 = load <8 x float>, ptr %xp2, align 4
  %xv3 = load <8 x float>, ptr %xp3, align 4
  %qo0 = add nsw i64 %qrow0, %xoff
  %qp00 = getelementptr inbounds i8, ptr %wq, i64 %qo0
  %qp01 = getelementptr inbounds i8, ptr %qp00, i64 8
  %qp02 = getelementptr inbounds i8, ptr %qp00, i64 16
  %qp03 = getelementptr inbounds i8, ptr %qp00, i64 24
  %w00b = load <8 x i8>, ptr %qp00, align 1
  %w01b = load <8 x i8>, ptr %qp01, align 1
  %w02b = load <8 x i8>, ptr %qp02, align 1
  %w03b = load <8 x i8>, ptr %qp03, align 1
  %w00 = sitofp <8 x i8> %w00b to <8 x float>
  %w01 = sitofp <8 x i8> %w01b to <8 x float>
  %w02 = sitofp <8 x i8> %w02b to <8 x float>
  %w03 = sitofp <8 x i8> %w03b to <8 x float>
  %d00 = fmul <8 x float> %w00, %xv0
  %d01 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w01, <8 x float> %xv1, <8 x float> %d00)
  %d02 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w02, <8 x float> %xv2, <8 x float> %d01)
  %d03 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w03, <8 x float> %xv3, <8 x float> %d02)
  %so0 = add nsw i64 %srow0, %b4
  %sp0 = getelementptr inbounds float, ptr %ws, i64 %so0
  %sc0 = load float, ptr %sp0, align 4
  %sc0i = insertelement <8 x float> poison, float %sc0, i64 0
  %sc0v = shufflevector <8 x float> %sc0i, <8 x float> poison, <8 x i32> zeroinitializer
  %acc0.n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %d03, <8 x float> %sc0v, <8 x float> %acc0)

  %qo1 = add nsw i64 %qrow1, %xoff
  %qp10 = getelementptr inbounds i8, ptr %wq, i64 %qo1
  %qp11 = getelementptr inbounds i8, ptr %qp10, i64 8
  %qp12 = getelementptr inbounds i8, ptr %qp10, i64 16
  %qp13 = getelementptr inbounds i8, ptr %qp10, i64 24
  %w10b = load <8 x i8>, ptr %qp10, align 1
  %w11b = load <8 x i8>, ptr %qp11, align 1
  %w12b = load <8 x i8>, ptr %qp12, align 1
  %w13b = load <8 x i8>, ptr %qp13, align 1
  %w10 = sitofp <8 x i8> %w10b to <8 x float>
  %w11 = sitofp <8 x i8> %w11b to <8 x float>
  %w12 = sitofp <8 x i8> %w12b to <8 x float>
  %w13 = sitofp <8 x i8> %w13b to <8 x float>
  %d10 = fmul <8 x float> %w10, %xv0
  %d11 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w11, <8 x float> %xv1, <8 x float> %d10)
  %d12 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w12, <8 x float> %xv2, <8 x float> %d11)
  %d13 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w13, <8 x float> %xv3, <8 x float> %d12)
  %so1 = add nsw i64 %srow1, %b4
  %sp1 = getelementptr inbounds float, ptr %ws, i64 %so1
  %sc1 = load float, ptr %sp1, align 4
  %sc1i = insertelement <8 x float> poison, float %sc1, i64 0
  %sc1v = shufflevector <8 x float> %sc1i, <8 x float> poison, <8 x i32> zeroinitializer
  %acc1.n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %d13, <8 x float> %sc1v, <8 x float> %acc1)

  %qo2 = add nsw i64 %qrow2, %xoff
  %qp20 = getelementptr inbounds i8, ptr %wq, i64 %qo2
  %qp21 = getelementptr inbounds i8, ptr %qp20, i64 8
  %qp22 = getelementptr inbounds i8, ptr %qp20, i64 16
  %qp23 = getelementptr inbounds i8, ptr %qp20, i64 24
  %w20b = load <8 x i8>, ptr %qp20, align 1
  %w21b = load <8 x i8>, ptr %qp21, align 1
  %w22b = load <8 x i8>, ptr %qp22, align 1
  %w23b = load <8 x i8>, ptr %qp23, align 1
  %w20 = sitofp <8 x i8> %w20b to <8 x float>
  %w21 = sitofp <8 x i8> %w21b to <8 x float>
  %w22 = sitofp <8 x i8> %w22b to <8 x float>
  %w23 = sitofp <8 x i8> %w23b to <8 x float>
  %d20 = fmul <8 x float> %w20, %xv0
  %d21 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w21, <8 x float> %xv1, <8 x float> %d20)
  %d22 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w22, <8 x float> %xv2, <8 x float> %d21)
  %d23 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w23, <8 x float> %xv3, <8 x float> %d22)
  %so2 = add nsw i64 %srow2, %b4
  %sp2 = getelementptr inbounds float, ptr %ws, i64 %so2
  %sc2 = load float, ptr %sp2, align 4
  %sc2i = insertelement <8 x float> poison, float %sc2, i64 0
  %sc2v = shufflevector <8 x float> %sc2i, <8 x float> poison, <8 x i32> zeroinitializer
  %acc2.n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %d23, <8 x float> %sc2v, <8 x float> %acc2)

  %qo3 = add nsw i64 %qrow3, %xoff
  %qp30 = getelementptr inbounds i8, ptr %wq, i64 %qo3
  %qp31 = getelementptr inbounds i8, ptr %qp30, i64 8
  %qp32 = getelementptr inbounds i8, ptr %qp30, i64 16
  %qp33 = getelementptr inbounds i8, ptr %qp30, i64 24
  %w30b = load <8 x i8>, ptr %qp30, align 1
  %w31b = load <8 x i8>, ptr %qp31, align 1
  %w32b = load <8 x i8>, ptr %qp32, align 1
  %w33b = load <8 x i8>, ptr %qp33, align 1
  %w30 = sitofp <8 x i8> %w30b to <8 x float>
  %w31 = sitofp <8 x i8> %w31b to <8 x float>
  %w32 = sitofp <8 x i8> %w32b to <8 x float>
  %w33 = sitofp <8 x i8> %w33b to <8 x float>
  %d30 = fmul <8 x float> %w30, %xv0
  %d31 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w31, <8 x float> %xv1, <8 x float> %d30)
  %d32 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w32, <8 x float> %xv2, <8 x float> %d31)
  %d33 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %w33, <8 x float> %xv3, <8 x float> %d32)
  %so3 = add nsw i64 %srow3, %b4
  %sp3 = getelementptr inbounds float, ptr %ws, i64 %so3
  %sc3 = load float, ptr %sp3, align 4
  %sc3i = insertelement <8 x float> poison, float %sc3, i64 0
  %sc3v = shufflevector <8 x float> %sc3i, <8 x float> poison, <8 x i32> zeroinitializer
  %acc3.n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %d33, <8 x float> %sc3v, <8 x float> %acc3)

  %b4.next = add nuw nsw i64 %b4, 1
  %b4_done = icmp eq i64 %b4.next, %nb
  br i1 %b4_done, label %store4, label %blk_loop4
store4:
  %res0 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc0.n)
  %res1 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc1.n)
  %res2 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc2.n)
  %res3 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc3.n)
  %op0 = getelementptr inbounds float, ptr %out, i64 %r
  %op1 = getelementptr inbounds float, ptr %out, i64 %r1
  %op2 = getelementptr inbounds float, ptr %out, i64 %r2
  %op3 = getelementptr inbounds float, ptr %out, i64 %r3
  store float %res0, ptr %op0, align 4
  store float %res1, ptr %op1, align 4
  store float %res2, ptr %op2, align 4
  store float %res3, ptr %op3, align 4
  %r.next = add nuw nsw i64 %r, 4
  br label %row_loop
exit:
  ret void
}

; V-FP32-MATVEC: AVX2+FMA FP32 matvec (for tied LM head)
define internal void @fp32_matvec(ptr noalias readonly %x, ptr noalias readonly %w, ptr noalias writeonly %out, i64 %rows, i64 %cols) alwaysinline {
entry:
  br label %rloop

rloop:
  %r = phi i64 [ 0, %entry ], [ %rn, %rend ]
  %rd = icmp sge i64 %r, %rows
  br i1 %rd, label %done, label %cloop_pre

cloop_pre:
  %roff = mul nsw i64 %r, %cols
  br label %cloop

cloop:
  %c = phi i64 [ 0, %cloop_pre ], [ %cn, %cloop ]
  %acc = phi <8 x float> [ zeroinitializer, %cloop_pre ], [ %accn, %cloop ]
  %xp = getelementptr inbounds float, ptr %x, i64 %c
  %wo = add nsw i64 %roff, %c
  %wp = getelementptr inbounds float, ptr %w, i64 %wo
  %xv = load <8 x float>, ptr %xp, align 4
  %wv = load <8 x float>, ptr %wp, align 4
  %accn = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %wv, <8 x float> %xv, <8 x float> %acc)
  %cn = add nuw nsw i64 %c, 8
  %cd = icmp eq i64 %cn, %cols
  br i1 %cd, label %rend, label %cloop

rend:
  %sum = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %accn)
  %op = getelementptr inbounds float, ptr %out, i64 %r
  store float %sum, ptr %op, align 4
  %rn = add nuw nsw i64 %r, 1
  br label %rloop

done:
  ret void
}

; V-RMSNORM: AVX2+FMA RMSNorm (eps = 1e-6)
define internal void @kern_rmsnorm(ptr readonly %x, ptr readonly %w, ptr writeonly %out, i64 %n) alwaysinline {
entry:
  br label %sum_loop

sum_loop:
  %i = phi i64 [ 0, %entry ], [ %in, %sum_loop ]
  %ss = phi <8 x float> [ zeroinitializer, %entry ], [ %ssn, %sum_loop ]
  %xp = getelementptr inbounds float, ptr %x, i64 %i
  %xv = load <8 x float>, ptr %xp, align 4
  %ssn = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %xv, <8 x float> %xv, <8 x float> %ss)
  %in = add nuw nsw i64 %i, 8
  %d1 = icmp eq i64 %in, %n
  br i1 %d1, label %norm_pre, label %sum_loop

norm_pre:
  %tot = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %ssn)
  %nf = sitofp i64 %n to float
  %ms = fdiv float %tot, %nf
  %mse = fadd float %ms, 0x3EB0C6F7A0000000 ; 1e-6f
  %sq = call float @sqrtf(float %mse)
  %inv = fdiv float 1.0, %sq
  %invi = insertelement <8 x float> poison, float %inv, i64 0
  %invv = shufflevector <8 x float> %invi, <8 x float> poison, <8 x i32> zeroinitializer
  br label %norm_loop

norm_loop:
  %j = phi i64 [ 0, %norm_pre ], [ %jn, %norm_loop ]
  %xp2 = getelementptr inbounds float, ptr %x, i64 %j
  %wp2 = getelementptr inbounds float, ptr %w, i64 %j
  %op2 = getelementptr inbounds float, ptr %out, i64 %j
  %xv2 = load <8 x float>, ptr %xp2, align 4
  %wv2 = load <8 x float>, ptr %wp2, align 4
  %t1 = fmul <8 x float> %xv2, %invv
  %t2 = fmul <8 x float> %t1, %wv2
  store <8 x float> %t2, ptr %op2, align 4
  %jn = add nuw nsw i64 %j, 8
  %d2 = icmp eq i64 %jn, %n
  br i1 %d2, label %done, label %norm_loop

done:
  ret void
}

; V-QKNORM-ROPE: Per-head RMSNorm + precomputed split-half NeoX RoPE (theta = 1e6)
define internal void @init_rope_table(i64 %hd) {
entry:
  %half = lshr i64 %hd, 1
  %hd_d = sitofp i64 %hd to double
  br label %ploop
ploop:
  %pos = phi i64 [ 0, %entry ], [ %posn, %pend ]
  %pos_d = sitofp i64 %pos to double
  %poff = mul nuw nsw i64 %pos, %half
  br label %iloop
iloop:
  %i = phi i64 [ 0, %ploop ], [ %in, %iloop ]
  %i2 = shl nuw nsw i64 %i, 1
  %i2d = sitofp i64 %i2 to double
  %exp_d = fdiv double %i2d, %hd_d
  %pw = call double @pow(double 1.000000e+06, double %exp_d)
  %freq = fdiv double 1.0, %pw
  %ang = fmul double %pos_d, %freq
  %cd = call double @cos(double %ang)
  %sd = call double @sin(double %ang)
  %cf = fptrunc double %cd to float
  %sf = fptrunc double %sd to float
  %idx = add nuw nsw i64 %poff, %i
  %cp = getelementptr inbounds [1024 x float], ptr @rope_cos, i64 0, i64 %idx
  %sp = getelementptr inbounds [1024 x float], ptr @rope_sin, i64 0, i64 %idx
  store float %cf, ptr %cp, align 4
  store float %sf, ptr %sp, align 4
  %in = add nuw nsw i64 %i, 1
  %id = icmp eq i64 %in, %half
  br i1 %id, label %pend, label %iloop
pend:
  %posn = add nuw nsw i64 %pos, 1
  %pd = icmp eq i64 %posn, 64
  br i1 %pd, label %done, label %ploop
done:
  store i8 1, ptr @rope_ready, align 1
  ret void
}

define internal void @kern_qknorm_rope(ptr %x, ptr readonly %wn, i64 %pos, i64 %nheads, i64 %hd) {
entry:
  %rdy = load i8, ptr @rope_ready, align 1
  %need = icmp eq i8 %rdy, 0
  br i1 %need, label %do_init, label %ready
do_init:
  call void @init_rope_table(i64 %hd)
  br label %ready
ready:
  %tmp = alloca [128 x float], align 16
  %half = lshr i64 %hd, 1
  %poff = mul nuw nsw i64 %pos, %half
  %cbase = getelementptr inbounds [1024 x float], ptr @rope_cos, i64 0, i64 %poff
  %sbase = getelementptr inbounds [1024 x float], ptr @rope_sin, i64 0, i64 %poff
  br label %hloop
hloop:
  %h = phi i64 [ 0, %ready ], [ %hn, %hend ]
  %hd_done = icmp sge i64 %h, %nheads
  br i1 %hd_done, label %done, label %hbody
hbody:
  %hoff = mul nsw i64 %h, %hd
  %xh = getelementptr inbounds float, ptr %x, i64 %hoff
  call void @kern_rmsnorm(ptr %xh, ptr %wn, ptr %tmp, i64 %hd)
  br label %rloop
rloop:
  %i = phi i64 [ 0, %hbody ], [ %in, %rloop ]
  %ih = add nuw nsw i64 %i, %half
  %p0 = getelementptr inbounds float, ptr %tmp, i64 %i
  %p1 = getelementptr inbounds float, ptr %tmp, i64 %ih
  %cp = getelementptr inbounds float, ptr %cbase, i64 %i
  %sp = getelementptr inbounds float, ptr %sbase, i64 %i
  %x0 = load <8 x float>, ptr %p0, align 4
  %x1 = load <8 x float>, ptr %p1, align 4
  %cv = load <8 x float>, ptr %cp, align 4
  %sv = load <8 x float>, ptr %sp, align 4
  %xc = fmul <8 x float> %x0, %cv
  %xs = fmul <8 x float> %x1, %sv
  %y0 = fsub <8 x float> %xc, %xs
  %x0s = fmul <8 x float> %x0, %sv
  %y1 = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %x1, <8 x float> %cv, <8 x float> %x0s)
  %o0 = getelementptr inbounds float, ptr %xh, i64 %i
  %o1 = getelementptr inbounds float, ptr %xh, i64 %ih
  store <8 x float> %y0, ptr %o0, align 4
  store <8 x float> %y1, ptr %o1, align 4
  %in = add nuw nsw i64 %i, 8
  %rd = icmp eq i64 %in, %half
  br i1 %rd, label %hend, label %rloop
hend:
  %hn = add nuw nsw i64 %h, 1
  br label %hloop
done:
  ret void
}

; V-GQA-ATTN: Grouped-Query Attention (nq Q heads, nkv KV heads)
define internal void @kern_gqa_attn(ptr readonly %q, ptr readonly %kcache, ptr readonly %vcache, ptr writeonly %out, i64 %pos, i64 %nq, i64 %nkv, i64 %hd) {
entry:
  %scores = alloca [64 x float], align 16
  %grp = sdiv i64 %nq, %nkv
  %kvdim = mul nsw i64 %nkv, %hd
  %hd_f = sitofp i64 %hd to float
  %sq_hd = call float @sqrtf(float %hd_f)
  %inv_sq = fdiv float 1.0, %sq_hd
  %len = add nuw nsw i64 %pos, 1
  br label %hloop

hloop:
  %h = phi i64 [ 0, %entry ], [ %hn, %hend ]
  %hd_done = icmp sge i64 %h, %nq
  br i1 %hd_done, label %done, label %hbody

hbody:
  %kvh = sdiv i64 %h, %grp
  %qoff = mul nsw i64 %h, %hd
  %qh = getelementptr inbounds float, ptr %q, i64 %qoff
  %kv_hoff = mul nsw i64 %kvh, %hd
  br label %sloop

sloop:
  %t = phi i64 [ 0, %hbody ], [ %tn, %sloop_end ]
  %mx = phi float [ 0xC7EFFFFFE0000000, %hbody ], [ %mxn, %sloop_end ]
  %toff = mul nsw i64 %t, %kvdim
  %koff = add nsw i64 %toff, %kv_hoff
  %kh = getelementptr inbounds float, ptr %kcache, i64 %koff
  br label %dloop

dloop:
  %j = phi i64 [ 0, %sloop ], [ %jn, %dloop ]
  %dv = phi <8 x float> [ zeroinitializer, %sloop ], [ %dvn, %dloop ]
  %qp = getelementptr inbounds float, ptr %qh, i64 %j
  %kp = getelementptr inbounds float, ptr %kh, i64 %j
  %qv = load <8 x float>, ptr %qp, align 4
  %kv = load <8 x float>, ptr %kp, align 4
  %dvn = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %qv, <8 x float> %kv, <8 x float> %dv)
  %jn = add nuw nsw i64 %j, 8
  %jd = icmp eq i64 %jn, %hd
  br i1 %jd, label %sloop_end, label %dloop

sloop_end:
  %dot = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %dvn)
  %sc = fmul float %dot, %inv_sq
  %scp = getelementptr inbounds float, ptr %scores, i64 %t
  store float %sc, ptr %scp, align 4
  %gt = fcmp ogt float %sc, %mx
  %mxn = select i1 %gt, float %sc, float %mx
  %tn = add nuw nsw i64 %t, 1
  %td = icmp eq i64 %tn, %len
  br i1 %td, label %eloop, label %sloop

eloop:
  %te = phi i64 [ 0, %sloop_end ], [ %ten, %eloop ]
  %sm = phi float [ 0.0, %sloop_end ], [ %smn, %eloop ]
  %ep = getelementptr inbounds float, ptr %scores, i64 %te
  %ev = load float, ptr %ep, align 4
  %ed = fsub float %ev, %mxn
  %ex = call float @expf(float %ed)
  store float %ex, ptr %ep, align 4
  %smn = fadd float %sm, %ex
  %ten = add nuw nsw i64 %te, 1
  %ted = icmp eq i64 %ten, %len
  br i1 %ted, label %vpre, label %eloop

vpre:
  %inv_sm = fdiv float 1.0, %smn
  %oh = getelementptr inbounds float, ptr %out, i64 %qoff
  ; Zero output head
  br label %zloop

zloop:
  %zj = phi i64 [ 0, %vpre ], [ %zjn, %zloop ]
  %zp = getelementptr inbounds float, ptr %oh, i64 %zj
  store <8 x float> zeroinitializer, ptr %zp, align 4
  %zjn = add nuw nsw i64 %zj, 8
  %zd = icmp eq i64 %zjn, %hd
  br i1 %zd, label %vloop, label %zloop

vloop:
  %tv = phi i64 [ 0, %zloop ], [ %tvn, %vloop_end ]
  %pp = getelementptr inbounds float, ptr %scores, i64 %tv
  %pv = load float, ptr %pp, align 4
  %pr = fmul float %pv, %inv_sm
  %pri = insertelement <8 x float> poison, float %pr, i64 0
  %prv = shufflevector <8 x float> %pri, <8 x float> poison, <8 x i32> zeroinitializer
  %vtoff = mul nsw i64 %tv, %kvdim
  %voff = add nsw i64 %vtoff, %kv_hoff
  %vh = getelementptr inbounds float, ptr %vcache, i64 %voff
  br label %vjloop

vjloop:
  %vj = phi i64 [ 0, %vloop ], [ %vjn, %vjloop ]
  %op = getelementptr inbounds float, ptr %oh, i64 %vj
  %vp = getelementptr inbounds float, ptr %vh, i64 %vj
  %ov = load <8 x float>, ptr %op, align 4
  %vv = load <8 x float>, ptr %vp, align 4
  %ovn = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %prv, <8 x float> %vv, <8 x float> %ov)
  store <8 x float> %ovn, ptr %op, align 4
  %vjn = add nuw nsw i64 %vj, 8
  %vjd = icmp eq i64 %vjn, %hd
  br i1 %vjd, label %vloop_end, label %vjloop

vloop_end:
  %tvn = add nuw nsw i64 %tv, 1
  %tvd = icmp eq i64 %tvn, %len
  br i1 %tvd, label %hend, label %vloop

hend:
  %hn = add nuw nsw i64 %h, 1
  br label %hloop

done:
  ret void
}

; V-SWIGLU: out[i] = (g[i] / (1 + exp(-g[i]))) * u[i]
define internal void @kern_swiglu(ptr readonly %g, ptr readonly %u, ptr writeonly %out, i64 %n) alwaysinline {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %gp = getelementptr inbounds float, ptr %g, i64 %i
  %up = getelementptr inbounds float, ptr %u, i64 %i
  %op = getelementptr inbounds float, ptr %out, i64 %i
  %gv = load float, ptr %gp, align 4
  %uv = load float, ptr %up, align 4
  %ng = fneg float %gv
  %ex = call float @expf(float %ng)
  %dn = fadd float 1.0, %ex
  %si = fdiv float %gv, %dn
  %res = fmul float %si, %uv
  store float %res, ptr %op, align 4
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %n
  br i1 %d, label %done, label %loop

done:
  ret void
}

; V-VADD: AVX2 vector add out = a + b
define internal void @kern_vadd(ptr readonly %a, ptr readonly %b, ptr writeonly %out, i64 %n) alwaysinline {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %ap = getelementptr inbounds float, ptr %a, i64 %i
  %bp = getelementptr inbounds float, ptr %b, i64 %i
  %op = getelementptr inbounds float, ptr %out, i64 %i
  %av = load <8 x float>, ptr %ap, align 4
  %bv = load <8 x float>, ptr %bp, align 4
  %cv = fadd <8 x float> %av, %bv
  store <8 x float> %cv, ptr %op, align 4
  %in = add nuw nsw i64 %i, 8
  %d = icmp eq i64 %in, %n
  br i1 %d, label %done, label %loop

done:
  ret void
}

; V-ARGMAX: returns index of max float
define internal i64 @kern_argmax(ptr readonly %x, i64 %n) alwaysinline {
entry:
  %v0 = load float, ptr %x, align 4
  br label %loop

loop:
  %i = phi i64 [ 1, %entry ], [ %in, %loop ]
  %best_i = phi i64 [ 0, %entry ], [ %bi_n, %loop ]
  %best_v = phi float [ %v0, %entry ], [ %bv_n, %loop ]
  %p = getelementptr inbounds float, ptr %x, i64 %i
  %v = load float, ptr %p, align 4
  %gt = fcmp ogt float %v, %best_v
  %bi_n = select i1 %gt, i64 %i, i64 %best_i
  %bv_n = select i1 %gt, float %v, float %best_v
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %n
  br i1 %d, label %done, label %loop

done:
  ret i64 %bi_n
}

; V-COSINE: returns cosine(a, b) * 1e7 as i64
define internal i64 @kern_cosine(ptr readonly %a, ptr readonly %b, i64 %n) {
entry:
  br label %loop

loop:
  %i = phi i64 [ 0, %entry ], [ %in, %loop ]
  %dot = phi double [ 0.0, %entry ], [ %dotn, %loop ]
  %na = phi double [ 0.0, %entry ], [ %nan, %loop ]
  %nb = phi double [ 0.0, %entry ], [ %nbn, %loop ]
  %ap = getelementptr inbounds float, ptr %a, i64 %i
  %bp = getelementptr inbounds float, ptr %b, i64 %i
  %af = load float, ptr %ap, align 4
  %bf = load float, ptr %bp, align 4
  %ad = fpext float %af to double
  %bd = fpext float %bf to double
  %ab = fmul double %ad, %bd
  %aa = fmul double %ad, %ad
  %bb = fmul double %bd, %bd
  %dotn = fadd double %dot, %ab
  %nan = fadd double %na, %aa
  %nbn = fadd double %nb, %bb
  %in = add nuw nsw i64 %i, 1
  %d = icmp eq i64 %in, %n
  br i1 %d, label %done, label %loop

done:
  %sa = call double @sqrt(double %nan)
  %sb = call double @sqrt(double %nbn)
  %den = fmul double %sa, %sb
  %cos = fdiv double %dotn, %den
  %sc = fmul double %cos, 1.000000e+07
  %res = fptosi double %sc to i64
  ret i64 %res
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

; Register word (name, opcode, kind: 0=op, 1=inline-constant) in dictionary
define internal void @dict_add_kind(ptr %name, i64 %op, i8 %kind) {
entry:
  %cnt = load i64, ptr @dict_count, align 8
  %dst = getelementptr inbounds [512 x [32 x i8]], ptr @dict_names, i64 0, i64 %cnt, i64 0
  br label %copy

copy:
  %i = phi i64 [ 0, %entry ], [ %i.next, %copy_cont ]
  %sp = getelementptr inbounds i8, ptr %name, i64 %i
  %ch = load i8, ptr %sp, align 1
  %dp = getelementptr inbounds i8, ptr %dst, i64 %i
  store i8 %ch, ptr %dp, align 1
  %is_nul = icmp eq i8 %ch, 0
  %is_max = icmp eq i64 %i, 31
  %done = or i1 %is_nul, %is_max
  br i1 %done, label %finish, label %copy_cont

copy_cont:
  %i.next = add nuw nsw i64 %i, 1
  br label %copy

finish:
  %last = getelementptr inbounds i8, ptr %dst, i64 31
  store i8 0, ptr %last, align 1
  %opp = getelementptr inbounds [512 x i64], ptr @dict_ops, i64 0, i64 %cnt
  store i64 %op, ptr %opp, align 8
  %kp = getelementptr inbounds [512 x i8], ptr @dict_kind, i64 0, i64 %cnt
  store i8 %kind, ptr %kp, align 1
  %cnt.next = add nuw nsw i64 %cnt, 1
  store i64 %cnt.next, ptr @dict_count, align 8
  ret void
}

define internal void @dict_add(ptr %name, i64 %op) {
  call void @dict_add_kind(ptr %name, i64 %op, i8 0)
  ret void
}

; Lookup word in dictionary (reverse order so newest wins). Returns index >= 0, or -1 if not found.
define internal i64 @dict_find_idx(ptr %name) {
entry:
  %cnt = load i64, ptr @dict_count, align 8
  %empty = icmp eq i64 %cnt, 0
  br i1 %empty, label %not_found, label %loop

loop:
  %idx = phi i64 [ %cnt, %entry ], [ %i, %next ]
  %i = sub nsw i64 %idx, 1
  %entry_name = getelementptr inbounds [512 x [32 x i8]], ptr @dict_names, i64 0, i64 %i, i64 0
  %eq = call i1 @streq_ci(ptr %entry_name, ptr %name)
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
  %p = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %h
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
  %tp0 = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 65530
  %tp1 = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 65531
  store i64 %start_op, ptr %tp0, align 8
  store i64 0, ptr %tp1, align 8
  br label %dispatch

start_colon:
  %start_ip = sub nsw i64 %start_op, 1000
  br label %dispatch

dispatch:
  %ip  = phi i64 [ 65530, %start_prim ], [ %start_ip, %start_colon ], [ %ip.next, %next_step ]
  %sp  = phi i64 [ %sp_init, %start_prim ], [ %sp_init, %start_colon ], [ %sp.next, %next_step ]
  %rsp = phi i64 [ 0, %start_prim ], [ 0, %start_colon ], [ %rsp.next, %next_step ]
  %lsp = phi i64 [ 0, %start_prim ], [ 0, %start_colon ], [ %lsp.next, %next_step ]

  %cp = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %ip
  %op = load i64, ptr %cp, align 8
  %ip1 = add nuw nsw i64 %ip, 1

  %is_call = icmp sge i64 %op, 1000
  br i1 %is_call, label %op_call, label %op_switch

op_call:
  %rp_call = getelementptr inbounds [1024 x i64], ptr @rstack, i64 0, i64 %rsp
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
    i64 80, label %op_vq8mv
    i64 81, label %op_vfp32mv
    i64 82, label %op_vrmsnorm
    i64 83, label %op_vqknrope
    i64 84, label %op_vgqa
    i64 85, label %op_vswiglu
    i64 86, label %op_vvadd
    i64 87, label %op_vargmax
    i64 88, label %op_vcosine
    i64 89, label %op_repqwen3
  ]

op_addlit:
  %alp = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %ip1
  %alv = load i64, ptr %alp, align 8
  %al_sp1 = sub nsw i64 %sp, 1
  %al_dp = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %al_sp1
  %al_top = load i64, ptr %al_dp, align 8
  %al_sum = add i64 %al_top, %alv
  store i64 %al_sum, ptr %al_dp, align 8
  %ip_al = add nuw nsw i64 %ip1, 1
  br label %next_step

op_pstore:
  ; ( n addr -- ) *addr += n
  %ps1 = sub nsw i64 %sp, 1
  %ps2 = sub nsw i64 %sp, 2
  %pps1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ps1
  %pps2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ps2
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
  %rp_ex = getelementptr inbounds [1024 x i64], ptr @rstack, i64 0, i64 %rsp_ex
  %ip_ex = load i64, ptr %rp_ex, align 8
  br label %next_step

op_lit:
  %lp = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %ip1
  %lv = load i64, ptr %lp, align 8
  %dp_lit = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %lv, ptr %dp_lit, align 8
  %sp_lit = add nuw nsw i64 %sp, 1
  %ip_lit = add nuw nsw i64 %ip1, 1
  br label %next_step

op_branch:
  %bp = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %ip1
  %ip_br = load i64, ptr %bp, align 8
  br label %next_step

op_0branch:
  %sp_0b = sub nsw i64 %sp, 1
  %dp_0b = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_0b
  %cond = load i64, ptr %dp_0b, align 8
  %bp0 = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %ip1
  %btgt = load i64, ptr %bp0, align 8
  %ip2 = add nuw nsw i64 %ip1, 1
  %is_z = icmp eq i64 %cond, 0
  %ip_0b = select i1 %is_z, i64 %btgt, i64 %ip2
  br label %next_step

op_do:
  ; ( limit start -- ) push limit, start onto lstack
  %sp_do1 = sub nsw i64 %sp, 1
  %sp_do2 = sub nsw i64 %sp, 2
  %dp_do1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_do1
  %dp_do2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_do2
  %l_start = load i64, ptr %dp_do1, align 8
  %l_limit = load i64, ptr %dp_do2, align 8
  %ls_p0 = getelementptr inbounds [512 x i64], ptr @lstack, i64 0, i64 %lsp
  %lsp1 = add nuw nsw i64 %lsp, 1
  %ls_p1 = getelementptr inbounds [512 x i64], ptr @lstack, i64 0, i64 %lsp1
  store i64 %l_limit, ptr %ls_p0, align 8
  store i64 %l_start, ptr %ls_p1, align 8
  %lsp_do = add nuw nsw i64 %lsp, 2
  br label %next_step

op_loop:
  %lsp_idx = sub nsw i64 %lsp, 1
  %lsp_lim = sub nsw i64 %lsp, 2
  %p_lidx = getelementptr inbounds [512 x i64], ptr @lstack, i64 0, i64 %lsp_idx
  %p_llim = getelementptr inbounds [512 x i64], ptr @lstack, i64 0, i64 %lsp_lim
  %cur_i = load i64, ptr %p_lidx, align 8
  %cur_lim = load i64, ptr %p_llim, align 8
  %nxt_i = add nsw i64 %cur_i, 1
  %loop_tgt_p = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %ip1
  %loop_tgt = load i64, ptr %loop_tgt_p, align 8
  %loop_after = add nuw nsw i64 %ip1, 1
  %cont_loop = icmp slt i64 %nxt_i, %cur_lim
  store i64 %nxt_i, ptr %p_lidx, align 8
  %ip_lp = select i1 %cont_loop, i64 %loop_tgt, i64 %loop_after
  %lsp_lp = select i1 %cont_loop, i64 %lsp, i64 %lsp_lim
  br label %next_step

op_i:
  %lsp_i = sub nsw i64 %lsp, 1
  %pi = getelementptr inbounds [512 x i64], ptr @lstack, i64 0, i64 %lsp_i
  %vi = load i64, ptr %pi, align 8
  %dpi = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %vi, ptr %dpi, align 8
  %sp_i = add nuw nsw i64 %sp, 1
  br label %next_step

op_j:
  %lsp_j = sub nsw i64 %lsp, 3
  %pj = getelementptr inbounds [512 x i64], ptr @lstack, i64 0, i64 %lsp_j
  %vj = load i64, ptr %pj, align 8
  %dpj = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %vj, ptr %dpj, align 8
  %sp_j = add nuw nsw i64 %sp, 1
  br label %next_step

op_dup:
  %sp_m1 = sub nsw i64 %sp, 1
  %dp_t = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_m1
  %v_dup = load i64, ptr %dp_t, align 8
  %dp_n = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_dup, ptr %dp_n, align 8
  %sp_dup = add nuw nsw i64 %sp, 1
  br label %next_step

op_drop:
  %sp_drop = sub nsw i64 %sp, 1
  br label %next_step

op_swap:
  %sw1 = sub nsw i64 %sp, 1
  %sw2 = sub nsw i64 %sp, 2
  %psw1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sw1
  %psw2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sw2
  %vsw1 = load i64, ptr %psw1, align 8
  %vsw2 = load i64, ptr %psw2, align 8
  store i64 %vsw2, ptr %psw1, align 8
  store i64 %vsw1, ptr %psw2, align 8
  br label %next_step

op_over:
  %ov2 = sub nsw i64 %sp, 2
  %pov2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ov2
  %vov = load i64, ptr %pov2, align 8
  %povn = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %vov, ptr %povn, align 8
  %sp_over = add nuw nsw i64 %sp, 1
  br label %next_step

op_rot:
  %rt1 = sub nsw i64 %sp, 1
  %rt2 = sub nsw i64 %sp, 2
  %rt3 = sub nsw i64 %sp, 3
  %prt1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rt1
  %prt2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rt2
  %prt3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rt3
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
  %pnp1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %np1
  %pnp2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %np2
  %vnp = load i64, ptr %pnp1, align 8
  store i64 %vnp, ptr %pnp2, align 8
  br label %next_step

op_2dup:
  %d21 = sub nsw i64 %sp, 1
  %d22 = sub nsw i64 %sp, 2
  %pd21 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %d21
  %pd22 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %d22
  %v2b = load i64, ptr %pd21, align 8
  %v2a = load i64, ptr %pd22, align 8
  %pd2n0 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  %sp_2d1 = add nuw nsw i64 %sp, 1
  %pd2n1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_2d1
  store i64 %v2a, ptr %pd2n0, align 8
  store i64 %v2b, ptr %pd2n1, align 8
  %sp_2dup = add nuw nsw i64 %sp, 2
  br label %next_step

op_2drop:
  %sp_2drop = sub nsw i64 %sp, 2
  br label %next_step

op_tor:
  %sp_tor = sub nsw i64 %sp, 1
  %dp_tor = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_tor
  %v_tor = load i64, ptr %dp_tor, align 8
  %rp_tor = getelementptr inbounds [1024 x i64], ptr @rstack, i64 0, i64 %rsp
  store i64 %v_tor, ptr %rp_tor, align 8
  %rsp_tor = add nuw nsw i64 %rsp, 1
  br label %next_step

op_rfrom:
  %rsp_rf = sub nsw i64 %rsp, 1
  %rp_rf = getelementptr inbounds [1024 x i64], ptr @rstack, i64 0, i64 %rsp_rf
  %v_rf = load i64, ptr %rp_rf, align 8
  %dp_rf = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_rf, ptr %dp_rf, align 8
  %sp_rf = add nuw nsw i64 %sp, 1
  br label %next_step

op_rfetch:
  %rsp_rg = sub nsw i64 %rsp, 1
  %rp_rg = getelementptr inbounds [1024 x i64], ptr @rstack, i64 0, i64 %rsp_rg
  %v_rg = load i64, ptr %rp_rg, align 8
  %dp_rg = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_rg, ptr %dp_rg, align 8
  %sp_rg = add nuw nsw i64 %sp, 1
  br label %next_step

op_add:
  %ad1 = sub nsw i64 %sp, 1
  %ad2 = sub nsw i64 %sp, 2
  %pad1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ad1
  %pad2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ad2
  %b_ad = load i64, ptr %pad1, align 8
  %a_ad = load i64, ptr %pad2, align 8
  %r_ad = add i64 %a_ad, %b_ad
  store i64 %r_ad, ptr %pad2, align 8
  br label %next_step

op_sub:
  %sb1 = sub nsw i64 %sp, 1
  %sb2 = sub nsw i64 %sp, 2
  %psb1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sb1
  %psb2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sb2
  %b_sb = load i64, ptr %psb1, align 8
  %a_sb = load i64, ptr %psb2, align 8
  %r_sb = sub i64 %a_sb, %b_sb
  store i64 %r_sb, ptr %psb2, align 8
  br label %next_step

op_mul:
  %ml1 = sub nsw i64 %sp, 1
  %ml2 = sub nsw i64 %sp, 2
  %pml1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ml1
  %pml2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ml2
  %b_ml = load i64, ptr %pml1, align 8
  %a_ml = load i64, ptr %pml2, align 8
  %r_ml = mul i64 %a_ml, %b_ml
  store i64 %r_ml, ptr %pml2, align 8
  br label %next_step

op_div:
  %dv1 = sub nsw i64 %sp, 1
  %dv2 = sub nsw i64 %sp, 2
  %pdv1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %dv1
  %pdv2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %dv2
  %b_dv = load i64, ptr %pdv1, align 8
  %a_dv = load i64, ptr %pdv2, align 8
  %r_dv = sdiv i64 %a_dv, %b_dv
  store i64 %r_dv, ptr %pdv2, align 8
  br label %next_step

op_mod:
  %md1 = sub nsw i64 %sp, 1
  %md2 = sub nsw i64 %sp, 2
  %pmd1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %md1
  %pmd2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %md2
  %b_md = load i64, ptr %pmd1, align 8
  %a_md = load i64, ptr %pmd2, align 8
  %r_md = srem i64 %a_md, %b_md
  store i64 %r_md, ptr %pmd2, align 8
  br label %next_step

op_1plus:
  %p1p = sub nsw i64 %sp, 1
  %dp1p = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %p1p
  %v1p = load i64, ptr %dp1p, align 8
  %r1p = add i64 %v1p, 1
  store i64 %r1p, ptr %dp1p, align 8
  br label %next_step

op_1minus:
  %p1m = sub nsw i64 %sp, 1
  %dp1m = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %p1m
  %v1m = load i64, ptr %dp1m, align 8
  %r1m = sub i64 %v1m, 1
  store i64 %r1m, ptr %dp1m, align 8
  br label %next_step

op_and:
  %an1 = sub nsw i64 %sp, 1
  %an2 = sub nsw i64 %sp, 2
  %pan1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %an1
  %pan2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %an2
  %b_an = load i64, ptr %pan1, align 8
  %a_an = load i64, ptr %pan2, align 8
  %r_an = and i64 %a_an, %b_an
  store i64 %r_an, ptr %pan2, align 8
  br label %next_step

op_or:
  %or1 = sub nsw i64 %sp, 1
  %or2 = sub nsw i64 %sp, 2
  %por1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %or1
  %por2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %or2
  %b_or = load i64, ptr %por1, align 8
  %a_or = load i64, ptr %por2, align 8
  %r_or = or i64 %a_or, %b_or
  store i64 %r_or, ptr %por2, align 8
  br label %next_step

op_xor:
  %xr1 = sub nsw i64 %sp, 1
  %xr2 = sub nsw i64 %sp, 2
  %pxr1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %xr1
  %pxr2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %xr2
  %b_xr = load i64, ptr %pxr1, align 8
  %a_xr = load i64, ptr %pxr2, align 8
  %r_xr = xor i64 %a_xr, %b_xr
  store i64 %r_xr, ptr %pxr2, align 8
  br label %next_step

op_lshift:
  %ls1 = sub nsw i64 %sp, 1
  %ls2 = sub nsw i64 %sp, 2
  %pls1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ls1
  %pls2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ls2
  %b_ls = load i64, ptr %pls1, align 8
  %a_ls = load i64, ptr %pls2, align 8
  %r_ls = shl i64 %a_ls, %b_ls
  store i64 %r_ls, ptr %pls2, align 8
  br label %next_step

op_rshift:
  %rs1 = sub nsw i64 %sp, 1
  %rs2 = sub nsw i64 %sp, 2
  %prs1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rs1
  %prs2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rs2
  %b_rs = load i64, ptr %prs1, align 8
  %a_rs = load i64, ptr %prs2, align 8
  %r_rs = lshr i64 %a_rs, %b_rs
  store i64 %r_rs, ptr %prs2, align 8
  br label %next_step

op_arshift:
  %ar1 = sub nsw i64 %sp, 1
  %ar2 = sub nsw i64 %sp, 2
  %par1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ar1
  %par2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ar2
  %b_ar = load i64, ptr %par1, align 8
  %a_ar = load i64, ptr %par2, align 8
  %r_ar = ashr i64 %a_ar, %b_ar
  store i64 %r_ar, ptr %par2, align 8
  br label %next_step

op_min:
  %mn1 = sub nsw i64 %sp, 1
  %mn2 = sub nsw i64 %sp, 2
  %pmn1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %mn1
  %pmn2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %mn2
  %b_mn = load i64, ptr %pmn1, align 8
  %a_mn = load i64, ptr %pmn2, align 8
  %c_mn = icmp slt i64 %a_mn, %b_mn
  %r_mn = select i1 %c_mn, i64 %a_mn, i64 %b_mn
  store i64 %r_mn, ptr %pmn2, align 8
  br label %next_step

op_max:
  %mx1 = sub nsw i64 %sp, 1
  %mx2 = sub nsw i64 %sp, 2
  %pmx1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %mx1
  %pmx2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %mx2
  %b_mx = load i64, ptr %pmx1, align 8
  %a_mx = load i64, ptr %pmx2, align 8
  %c_mx = icmp sgt i64 %a_mx, %b_mx
  %r_mx = select i1 %c_mx, i64 %a_mx, i64 %b_mx
  store i64 %r_mx, ptr %pmx2, align 8
  br label %next_step

op_negate:
  %ng1 = sub nsw i64 %sp, 1
  %png1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ng1
  %v_ng = load i64, ptr %png1, align 8
  %r_ng = sub i64 0, %v_ng
  store i64 %r_ng, ptr %png1, align 8
  br label %next_step

op_eq:
  %eq1 = sub nsw i64 %sp, 1
  %eq2 = sub nsw i64 %sp, 2
  %peq1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %eq1
  %peq2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %eq2
  %b_eq = load i64, ptr %peq1, align 8
  %a_eq = load i64, ptr %peq2, align 8
  %c_eq = icmp eq i64 %a_eq, %b_eq
  %r_eq = sext i1 %c_eq to i64
  store i64 %r_eq, ptr %peq2, align 8
  br label %next_step

op_ne:
  %ne1 = sub nsw i64 %sp, 1
  %ne2 = sub nsw i64 %sp, 2
  %pne1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ne1
  %pne2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ne2
  %b_ne = load i64, ptr %pne1, align 8
  %a_ne = load i64, ptr %pne2, align 8
  %c_ne = icmp ne i64 %a_ne, %b_ne
  %r_ne = sext i1 %c_ne to i64
  store i64 %r_ne, ptr %pne2, align 8
  br label %next_step

op_lt:
  %lt1 = sub nsw i64 %sp, 1
  %lt2 = sub nsw i64 %sp, 2
  %plt1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %lt1
  %plt2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %lt2
  %b_lt = load i64, ptr %plt1, align 8
  %a_lt = load i64, ptr %plt2, align 8
  %c_lt = icmp slt i64 %a_lt, %b_lt
  %r_lt = sext i1 %c_lt to i64
  store i64 %r_lt, ptr %plt2, align 8
  br label %next_step

op_gt:
  %gt1 = sub nsw i64 %sp, 1
  %gt2 = sub nsw i64 %sp, 2
  %pgt1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gt1
  %pgt2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gt2
  %b_gt = load i64, ptr %pgt1, align 8
  %a_gt = load i64, ptr %pgt2, align 8
  %c_gt = icmp sgt i64 %a_gt, %b_gt
  %r_gt = sext i1 %c_gt to i64
  store i64 %r_gt, ptr %pgt2, align 8
  br label %next_step

op_zeq:
  %ze1 = sub nsw i64 %sp, 1
  %pze1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ze1
  %v_ze = load i64, ptr %pze1, align 8
  %c_ze = icmp eq i64 %v_ze, 0
  %r_ze = sext i1 %c_ze to i64
  store i64 %r_ze, ptr %pze1, align 8
  br label %next_step

op_zlt:
  %zl1 = sub nsw i64 %sp, 1
  %pzl1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %zl1
  %v_zl = load i64, ptr %pzl1, align 8
  %c_zl = icmp slt i64 %v_zl, 0
  %r_zl = sext i1 %c_zl to i64
  store i64 %r_zl, ptr %pzl1, align 8
  br label %next_step

op_zgt:
  %zg1 = sub nsw i64 %sp, 1
  %pzg1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %zg1
  %v_zg = load i64, ptr %pzg1, align 8
  %c_zg = icmp sgt i64 %v_zg, 0
  %r_zg = sext i1 %c_zg to i64
  store i64 %r_zg, ptr %pzg1, align 8
  br label %next_step

op_fetch:
  %ft1 = sub nsw i64 %sp, 1
  %pft1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %ft1
  %addr_ft = load i64, ptr %pft1, align 8
  %ptr_ft = inttoptr i64 %addr_ft to ptr
  %val_ft = load i64, ptr %ptr_ft, align 1
  store i64 %val_ft, ptr %pft1, align 8
  br label %next_step

op_store:
  %st1 = sub nsw i64 %sp, 1
  %st2 = sub nsw i64 %sp, 2
  %pst1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %st1
  %pst2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %st2
  %addr_st = load i64, ptr %pst1, align 8
  %val_st = load i64, ptr %pst2, align 8
  %ptr_st = inttoptr i64 %addr_st to ptr
  store i64 %val_st, ptr %ptr_st, align 1
  br label %next_step

op_cfetch:
  %cf1 = sub nsw i64 %sp, 1
  %pcf1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cf1
  %addr_cf = load i64, ptr %pcf1, align 8
  %ptr_cf = inttoptr i64 %addr_cf to ptr
  %b_cf = load i8, ptr %ptr_cf, align 1
  %val_cf = zext i8 %b_cf to i64
  store i64 %val_cf, ptr %pcf1, align 8
  br label %next_step

op_cstore:
  %cs1 = sub nsw i64 %sp, 1
  %cs2 = sub nsw i64 %sp, 2
  %pcs1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cs1
  %pcs2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cs2
  %addr_cs = load i64, ptr %pcs1, align 8
  %val_cs = load i64, ptr %pcs2, align 8
  %b_cs = trunc i64 %val_cs to i8
  %ptr_cs = inttoptr i64 %addr_cs to ptr
  store i8 %b_cs, ptr %ptr_cs, align 1
  br label %next_step

op_i8fetch:
  %s81 = sub nsw i64 %sp, 1
  %ps81 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %s81
  %addr_s8 = load i64, ptr %ps81, align 8
  %ptr_s8 = inttoptr i64 %addr_s8 to ptr
  %b_s8 = load i8, ptr %ptr_s8, align 1
  %val_s8 = sext i8 %b_s8 to i64
  store i64 %val_s8, ptr %ps81, align 8
  br label %next_step

op_i32fetch:
  %s321 = sub nsw i64 %sp, 1
  %ps321 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %s321
  %addr_s32 = load i64, ptr %ps321, align 8
  %ptr_s32 = inttoptr i64 %addr_s32 to ptr
  %w_s32 = load i32, ptr %ptr_s32, align 1
  %val_s32 = sext i32 %w_s32 to i64
  store i64 %val_s32, ptr %ps321, align 8
  br label %next_step

op_i32store:
  %w321 = sub nsw i64 %sp, 1
  %w322 = sub nsw i64 %sp, 2
  %pw321 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %w321
  %pw322 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %w322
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
  %pcm1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cm1
  %pcm2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cm2
  %pcm3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cm3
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
  %pzr1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %zr1
  %pzr2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %zr2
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
  %pmc1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %mc1
  %pmc2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %mc2
  %pmc3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %mc3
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
  %pdt1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %dt1
  %v_dt = load i64, ptr %pdt1, align 8
  %ign_dt = call i32 (ptr, ...) @printf(ptr @str_fmt_i64, i64 %v_dt)
  br label %next_step

op_emit:
  %em1 = sub nsw i64 %sp, 1
  %pem1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %em1
  %v_em = load i64, ptr %pem1, align 8
  %c_em = trunc i64 %v_em to i32
  %ign_em = call i32 @putchar(i32 %c_em)
  br label %next_step

op_cr:
  %ign_cr = call i32 @putchar(i32 10)
  br label %next_step

op_nowns:
  %t_ns = call i64 @get_now_ns()
  %dp_ns = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %t_ns, ptr %dp_ns, align 8
  %sp_ns = add nuw nsw i64 %sp, 1
  br label %next_step

op_modelptr:
  %v_mp = load i64, ptr @g_model_ptr, align 8
  %dp_mp = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_mp, ptr %dp_mp, align 8
  %sp_mp = add nuw nsw i64 %sp, 1
  br label %next_step

op_vecsptr:
  %v_vp = load i64, ptr @g_vecs_ptr, align 8
  %dp_vp = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_vp, ptr %dp_vp, align 8
  %sp_vp = add nuw nsw i64 %sp, 1
  br label %next_step

op_veccount:
  %v_vc = load i64, ptr @g_vec_count, align 8
  %dp_vc = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_vc, ptr %dp_vc, align 8
  %sp_vc = add nuw nsw i64 %sp, 1
  br label %next_step

op_iters:
  %v_it = load i64, ptr @g_iters, align 8
  %dp_it = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_it, ptr %dp_it, align 8
  %sp_it = add nuw nsw i64 %sp, 1
  br label %next_step

op_scratch:
  %v_sc = load i64, ptr @g_scratch_ptr, align 8
  %dp_sc = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_sc, ptr %dp_sc, align 8
  %sp_sc = add nuw nsw i64 %sp, 1
  br label %next_step

op_samples:
  %v_sm = load i64, ptr @g_samples_ptr, align 8
  %dp_sm = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %v_sm, ptr %dp_sm, align 8
  %sp_sm = add nuw nsw i64 %sp, 1
  br label %next_step

op_vgram:
  ; ( name-ptr emb-ptr emb-shift out16-ptr -- )
  %vg1 = sub nsw i64 %sp, 1
  %vg2 = sub nsw i64 %sp, 2
  %vg3 = sub nsw i64 %sp, 3
  %vg4 = sub nsw i64 %sp, 4
  %pvg1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %vg1
  %pvg2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %vg2
  %pvg3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %vg3
  %pvg4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %vg4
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
  %pl11 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l11
  %pl12 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l12
  %pl13 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l13
  %pl14 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l14
  %pl15 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l15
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
  %pl21 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l21
  %pl22 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l22
  %pl23 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l23
  %pl24 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l24
  %pl25 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l25
  %pl26 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %l26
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
  %pvd1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %vd1
  %pvd2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %vd2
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
  %prp1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rp1
  %prp2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rp2
  %prp3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rp3
  %prp4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rp4
  %prp5 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rp5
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

op_vq8mv:
  ; ( x wq ws out rows cols -- )
  %q8_1 = sub nsw i64 %sp, 1
  %q8_2 = sub nsw i64 %sp, 2
  %q8_3 = sub nsw i64 %sp, 3
  %q8_4 = sub nsw i64 %sp, 4
  %q8_5 = sub nsw i64 %sp, 5
  %q8_6 = sub nsw i64 %sp, 6
  %pq8_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %q8_1
  %pq8_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %q8_2
  %pq8_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %q8_3
  %pq8_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %q8_4
  %pq8_5 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %q8_5
  %pq8_6 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %q8_6
  %q8_cols = load i64, ptr %pq8_1, align 8
  %q8_rows = load i64, ptr %pq8_2, align 8
  %q8_out  = load i64, ptr %pq8_3, align 8
  %q8_ws   = load i64, ptr %pq8_4, align 8
  %q8_wq   = load i64, ptr %pq8_5, align 8
  %q8_x    = load i64, ptr %pq8_6, align 8
  %p_q8x   = inttoptr i64 %q8_x to ptr
  %p_q8wq  = inttoptr i64 %q8_wq to ptr
  %p_q8ws  = inttoptr i64 %q8_ws to ptr
  %p_q8out = inttoptr i64 %q8_out to ptr
  call void @q8_matvec(ptr %p_q8x, ptr %p_q8wq, ptr %p_q8ws, ptr %p_q8out, i64 %q8_rows, i64 %q8_cols)
  br label %next_step

op_vfp32mv:
  ; ( x w out rows cols -- )
  %f3_1 = sub nsw i64 %sp, 1
  %f3_2 = sub nsw i64 %sp, 2
  %f3_3 = sub nsw i64 %sp, 3
  %f3_4 = sub nsw i64 %sp, 4
  %f3_5 = sub nsw i64 %sp, 5
  %pf3_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %f3_1
  %pf3_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %f3_2
  %pf3_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %f3_3
  %pf3_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %f3_4
  %pf3_5 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %f3_5
  %f3_cols = load i64, ptr %pf3_1, align 8
  %f3_rows = load i64, ptr %pf3_2, align 8
  %f3_out  = load i64, ptr %pf3_3, align 8
  %f3_w    = load i64, ptr %pf3_4, align 8
  %f3_x    = load i64, ptr %pf3_5, align 8
  %p_f3x   = inttoptr i64 %f3_x to ptr
  %p_f3w   = inttoptr i64 %f3_w to ptr
  %p_f3out = inttoptr i64 %f3_out to ptr
  call void @fp32_matvec(ptr %p_f3x, ptr %p_f3w, ptr %p_f3out, i64 %f3_rows, i64 %f3_cols)
  br label %next_step

op_vrmsnorm:
  ; ( x w out dim -- )
  %rn_1 = sub nsw i64 %sp, 1
  %rn_2 = sub nsw i64 %sp, 2
  %rn_3 = sub nsw i64 %sp, 3
  %rn_4 = sub nsw i64 %sp, 4
  %prn_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rn_1
  %prn_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rn_2
  %prn_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rn_3
  %prn_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rn_4
  %rms_d  = load i64, ptr %prn_1, align 8
  %rn_out = load i64, ptr %prn_2, align 8
  %rn_w   = load i64, ptr %prn_3, align 8
  %rn_x   = load i64, ptr %prn_4, align 8
  %p_rnx  = inttoptr i64 %rn_x to ptr
  %p_rnw  = inttoptr i64 %rn_w to ptr
  %p_rno  = inttoptr i64 %rn_out to ptr
  call void @kern_rmsnorm(ptr %p_rnx, ptr %p_rnw, ptr %p_rno, i64 %rms_d)
  br label %next_step

op_vqknrope:
  ; ( x wn pos nheads hd -- )
  %qk_1 = sub nsw i64 %sp, 1
  %qk_2 = sub nsw i64 %sp, 2
  %qk_3 = sub nsw i64 %sp, 3
  %qk_4 = sub nsw i64 %sp, 4
  %qk_5 = sub nsw i64 %sp, 5
  %pqk_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %qk_1
  %pqk_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %qk_2
  %pqk_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %qk_3
  %pqk_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %qk_4
  %pqk_5 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %qk_5
  %qk_hd  = load i64, ptr %pqk_1, align 8
  %qk_nh  = load i64, ptr %pqk_2, align 8
  %qk_pos = load i64, ptr %pqk_3, align 8
  %qk_wn  = load i64, ptr %pqk_4, align 8
  %qk_x   = load i64, ptr %pqk_5, align 8
  %p_qkx  = inttoptr i64 %qk_x to ptr
  %p_qkwn = inttoptr i64 %qk_wn to ptr
  call void @kern_qknorm_rope(ptr %p_qkx, ptr %p_qkwn, i64 %qk_pos, i64 %qk_nh, i64 %qk_hd)
  br label %next_step

op_vgqa:
  ; ( q kc vc out pos nq nkv hd -- )
  %gq_1 = sub nsw i64 %sp, 1
  %gq_2 = sub nsw i64 %sp, 2
  %gq_3 = sub nsw i64 %sp, 3
  %gq_4 = sub nsw i64 %sp, 4
  %gq_5 = sub nsw i64 %sp, 5
  %gq_6 = sub nsw i64 %sp, 6
  %gq_7 = sub nsw i64 %sp, 7
  %gq_8 = sub nsw i64 %sp, 8
  %pgq_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_1
  %pgq_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_2
  %pgq_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_3
  %pgq_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_4
  %pgq_5 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_5
  %pgq_6 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_6
  %pgq_7 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_7
  %pgq_8 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %gq_8
  %gq_hd  = load i64, ptr %pgq_1, align 8
  %gq_nkv = load i64, ptr %pgq_2, align 8
  %gq_nq  = load i64, ptr %pgq_3, align 8
  %gq_pos = load i64, ptr %pgq_4, align 8
  %gq_out = load i64, ptr %pgq_5, align 8
  %gq_vc  = load i64, ptr %pgq_6, align 8
  %gq_kc  = load i64, ptr %pgq_7, align 8
  %gq_q   = load i64, ptr %pgq_8, align 8
  %p_gqq  = inttoptr i64 %gq_q to ptr
  %p_gqkc = inttoptr i64 %gq_kc to ptr
  %p_gqvc = inttoptr i64 %gq_vc to ptr
  %p_gqo  = inttoptr i64 %gq_out to ptr
  call void @kern_gqa_attn(ptr %p_gqq, ptr %p_gqkc, ptr %p_gqvc, ptr %p_gqo, i64 %gq_pos, i64 %gq_nq, i64 %gq_nkv, i64 %gq_hd)
  br label %next_step

op_vswiglu:
  ; ( g u out dim -- )
  %sw_1 = sub nsw i64 %sp, 1
  %sw_2 = sub nsw i64 %sp, 2
  %sw_3 = sub nsw i64 %sp, 3
  %sw_4 = sub nsw i64 %sp, 4
  %psw_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sw_1
  %psw_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sw_2
  %psw_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sw_3
  %psw_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sw_4
  %sw_d = load i64, ptr %psw_1, align 8
  %sw_o = load i64, ptr %psw_2, align 8
  %sw_u = load i64, ptr %psw_3, align 8
  %sw_g = load i64, ptr %psw_4, align 8
  %p_swg = inttoptr i64 %sw_g to ptr
  %p_swu = inttoptr i64 %sw_u to ptr
  %p_swo = inttoptr i64 %sw_o to ptr
  call void @kern_swiglu(ptr %p_swg, ptr %p_swu, ptr %p_swo, i64 %sw_d)
  br label %next_step

op_vvadd:
  ; ( a b out dim -- )
  %va_1 = sub nsw i64 %sp, 1
  %va_2 = sub nsw i64 %sp, 2
  %va_3 = sub nsw i64 %sp, 3
  %va_4 = sub nsw i64 %sp, 4
  %pva_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %va_1
  %pva_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %va_2
  %pva_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %va_3
  %pva_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %va_4
  %va_d = load i64, ptr %pva_1, align 8
  %va_o = load i64, ptr %pva_2, align 8
  %va_b = load i64, ptr %pva_3, align 8
  %va_a = load i64, ptr %pva_4, align 8
  %p_vaa = inttoptr i64 %va_a to ptr
  %p_vab = inttoptr i64 %va_b to ptr
  %p_vao = inttoptr i64 %va_o to ptr
  call void @kern_vadd(ptr %p_vaa, ptr %p_vab, ptr %p_vao, i64 %va_d)
  br label %next_step

op_vargmax:
  ; ( x len -- idx )
  %am_1 = sub nsw i64 %sp, 1
  %am_2 = sub nsw i64 %sp, 2
  %pam_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %am_1
  %pam_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %am_2
  %am_n = load i64, ptr %pam_1, align 8
  %am_x = load i64, ptr %pam_2, align 8
  %p_amx = inttoptr i64 %am_x to ptr
  %am_res = call i64 @kern_argmax(ptr %p_amx, i64 %am_n)
  store i64 %am_res, ptr %pam_2, align 8
  br label %next_step

op_vcosine:
  ; ( a b len -- cos_x1e7 )
  %cs_1 = sub nsw i64 %sp, 1
  %cs_2 = sub nsw i64 %sp, 2
  %cs_3 = sub nsw i64 %sp, 3
  %pcs_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cs_1
  %pcs_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cs_2
  %pcs_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %cs_3
  %cs_n = load i64, ptr %pcs_1, align 8
  %cs_b = load i64, ptr %pcs_2, align 8
  %cs_a = load i64, ptr %pcs_3, align 8
  %p_csa = inttoptr i64 %cs_a to ptr
  %p_csb = inttoptr i64 %cs_b to ptr
  %cs_res = call i64 @kern_cosine(ptr %p_csa, ptr %p_csb, i64 %cs_n)
  store i64 %cs_res, ptr %pcs_3, align 8
  br label %next_step

op_repqwen3:
  ; ( cos_x1e7 elapsed_ns match_cnt total_toks sink -- )
  %rq_1 = sub nsw i64 %sp, 1
  %rq_2 = sub nsw i64 %sp, 2
  %rq_3 = sub nsw i64 %sp, 3
  %rq_4 = sub nsw i64 %sp, 4
  %rq_5 = sub nsw i64 %sp, 5
  %prq_1 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rq_1
  %prq_2 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rq_2
  %prq_3 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rq_3
  %prq_4 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rq_4
  %prq_5 = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %rq_5
  %rq_sink  = load i64, ptr %prq_1, align 8
  %rq_ntoks = load i64, ptr %prq_2, align 8
  %rq_match = load i64, ptr %prq_3, align 8
  %rq_ns    = load i64, ptr %prq_4, align 8
  %rq_cosi  = load i64, ptr %prq_5, align 8
  %rq_cosd  = sitofp i64 %rq_cosi to double
  %rq_cos   = fdiv double %rq_cosd, 1.000000e+07
  %rq_nsd   = sitofp i64 %rq_ns to double
  %rq_ntd   = sitofp i64 %rq_ntoks to double
  %rq_num   = fmul double %rq_ntd, 1.000000e+09
  %rq_tps   = fdiv double %rq_num, %rq_nsd
  %rq_msd   = fmul double %rq_ntd, 1.000000e+06
  %rq_mspt  = fdiv double %rq_nsd, %rq_msd
  %ign_rq = call i32 (ptr, ...) @printf(ptr @str_qwen3, i64 %rq_match, double %rq_cos, double %rq_tps, double %rq_mspt, i64 %rq_sink)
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
                     [ %ip1, %op_vdot64 ], [ %ip1, %op_report ], [ %ip1, %op_vq8mv ], [ %ip1, %op_vfp32mv ], [ %ip1, %op_vrmsnorm ], [ %ip1, %op_vqknrope ], [ %ip1, %op_vgqa ], [ %ip1, %op_vswiglu ], [ %ip1, %op_vvadd ], [ %ip1, %op_vargmax ], [ %ip1, %op_vcosine ], [ %ip1, %op_repqwen3 ]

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
                     [ %vd1, %op_vdot64 ], [ %rp5, %op_report ], [ %q8_6, %op_vq8mv ], [ %f3_5, %op_vfp32mv ], [ %rn_4, %op_vrmsnorm ], [ %qk_5, %op_vqknrope ], [ %gq_8, %op_vgqa ], [ %sw_4, %op_vswiglu ], [ %va_4, %op_vvadd ], [ %am_1, %op_vargmax ], [ %cs_2, %op_vcosine ], [ %rq_5, %op_repqwen3 ]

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
                      [ %rsp, %op_vdot64 ], [ %rsp, %op_report ], [ %rsp, %op_vq8mv ], [ %rsp, %op_vfp32mv ], [ %rsp, %op_vrmsnorm ], [ %rsp, %op_vqknrope ], [ %rsp, %op_vgqa ], [ %rsp, %op_vswiglu ], [ %rsp, %op_vvadd ], [ %rsp, %op_vargmax ], [ %rsp, %op_vcosine ], [ %rsp, %op_repqwen3 ]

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
                      [ %lsp, %op_vdot64 ], [ %lsp, %op_report ], [ %lsp, %op_vq8mv ], [ %lsp, %op_vfp32mv ], [ %lsp, %op_vrmsnorm ], [ %lsp, %op_vqknrope ], [ %lsp, %op_vgqa ], [ %lsp, %op_vswiglu ], [ %lsp, %op_vvadd ], [ %lsp, %op_vargmax ], [ %lsp, %op_vcosine ], [ %lsp, %op_repqwen3 ]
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
  call void @dict_add(ptr @wn_vq8mv,    i64 80)
  call void @dict_add(ptr @wn_vfp32mv,  i64 81)
  call void @dict_add(ptr @wn_vrmsnorm, i64 82)
  call void @dict_add(ptr @wn_vqknrope, i64 83)
  call void @dict_add(ptr @wn_vgqa,     i64 84)
  call void @dict_add(ptr @wn_vswiglu,  i64 85)
  call void @dict_add(ptr @wn_vvadd,    i64 86)
  call void @dict_add(ptr @wn_vargmax,  i64 87)
  call void @dict_add(ptr @wn_vcosine,  i64 88)
  call void @dict_add(ptr @wn_repqwen3, i64 89)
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
  %pc = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_c1
  %cval = load i64, ptr %pc, align 8
  call void @dict_add_kind(ptr @tok_buf, i64 %cval, i8 1)
  br label %loop

chk_var:
  %is_var = call i1 @streq_ci(ptr @tok_buf, ptr @kw_var)
  br i1 %is_var, label %do_var, label %chk_if

do_var:
  %has_vn = call i1 @next_token(ptr %src, i64 %len, ptr %pos)
  %uh = load i64, ptr @user_here, align 8
  %vptr = getelementptr inbounds [65536 x i8], ptr @user_mem, i64 0, i64 %uh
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
  %pp_if = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %patch_if
  store i64 %h_el_after, ptr %pp_if, align 8
  call void @cpush(i64 %h_el)
  br label %loop

chk_then:
  %is_then = call i1 @streq_ci(ptr @tok_buf, ptr @kw_then)
  br i1 %is_then, label %do_then, label %chk_begin

do_then:
  %patch_th = call i64 @cpop()
  %h_th = load i64, ptr @here, align 8
  %pp_th = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %patch_th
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
  %opp_w = getelementptr inbounds [512 x i64], ptr @dict_ops, i64 0, i64 %didx
  %op = load i64, ptr %opp_w, align 8
  %kp_w = getelementptr inbounds [512 x i8], ptr @dict_kind, i64 0, i64 %didx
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
  %dp_ic = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_ic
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
  %p_hm2 = getelementptr inbounds [65536 x i64], ptr @code, i64 0, i64 %hm2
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
  %dp_n = getelementptr inbounds [1024 x i64], ptr @dstack, i64 0, i64 %sp_n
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
  %scratch_buf = call ptr @calloc(i64 1, i64 262144)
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
