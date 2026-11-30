; ============================================================================
; qwen3_06b_vm.ll — Pure LLVM IR Forth VM + Multi-Threaded AVX2/FMA/F16C Q8_0 v2
; ============================================================================
; Runs real Qwen/Qwen3-0.6B (28L D=1024 GQA 16Q/8KV HD=128 FF=3072 V=151936)
; directly from .asmbin v2 (FP16-scale row-split Q8_0) via zero-copy mmap().
; Zero C code. Compiles directly via opt -> llc -> ld.lld.
; ============================================================================

target datalayout = "e-m:e-p270:32:32-p271:32:32-p272:64:64-i64:64-i128:128-f80:128-n8:16:32:64-S128"
target triple = "x86_64-unknown-linux-gnu"

; --- External POSIX / libc declarations ---
declare ptr @fopen(ptr, ptr)
declare i64 @fread(ptr, i64, i64, ptr)
declare i32 @fseek(ptr, i64, i32)
declare i64 @ftell(ptr)
declare i32 @fclose(ptr)
declare i32 @open(ptr, i32)
declare i64 @lseek(i32, i64, i32)
declare i32 @close(i32)
declare ptr @mmap(ptr, i64, i32, i32, i32, i64)
declare i32 @munmap(ptr, i64)
declare i64 @write(i32, ptr, i64)
declare i64 @strlen(ptr)
declare ptr @calloc(i64, i64)
declare void @free(ptr)
declare i32 @printf(ptr, ...)
declare i32 @putchar(i32)
declare i32 @atoi(ptr)
declare i32 @clock_gettime(i32, ptr)
declare i32 @memcmp(ptr, ptr, i64)
declare ptr @memcpy(ptr, ptr, i64)
declare ptr @memset(ptr, i32, i64)
declare void @exit(i32)
declare i32 @pthread_create(ptr, ptr, ptr, ptr)
declare float @sqrtf(float)
declare float @expf(float)
declare double @cos(double)
declare double @sin(double)
declare double @pow(double, double)
declare <8 x float> @llvm.fmuladd.v8f32(<8 x float>, <8 x float>, <8 x float>)
declare float @llvm.vector.reduce.fadd.v8f32(float, <8 x float>)
declare float @llvm.vector.reduce.fmax.v8f32(<8 x float>)
declare <8 x float> @llvm.fabs.v8f32(<8 x float>)
declare <8 x float> @llvm.rint.v8f32(<8 x float>)
declare <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16>, <16 x i16>)
declare <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8>, <32 x i8>)
declare <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8>, <32 x i8>)
declare void @llvm.x86.sse2.pause()
declare void @llvm.prefetch.p0(ptr nocapture readonly, i32 immarg, i32 immarg, i32 immarg)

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
@g_scratch_ptr = internal global i64 0, align 8
@g_prompt_ptr  = internal global i64 0, align 8
@g_prompt_len  = internal global i64 0, align 8
@g_max_toks    = internal global i64 64, align 8
@g_nthreads    = internal global i64 1, align 8

; --- Persistent lock-free pthread worker pool state ---
@g_pool_gen    = internal global i64 0, align 64
@g_pool_done   = internal global i64 0, align 64
@g_pool_stop   = internal global i64 0, align 64
@g_job_k       = internal global i64 1, align 8
@g_job_m       = internal global i64 1, align 8
@g_job_cols    = internal global i64 0, align 8
@g_job_w0      = internal global ptr null, align 8
@g_job_w1      = internal global ptr null, align 8
@g_job_w2      = internal global ptr null, align 8
@g_job_o0      = internal global ptr null, align 8
@g_job_o1      = internal global ptr null, align 8
@g_job_o2      = internal global ptr null, align 8
@g_job_r0      = internal global i64 0, align 8
@g_job_r1      = internal global i64 0, align 8
@g_job_r2      = internal global i64 0, align 8
@g_tids        = internal global [32 x i64] zeroinitializer, align 16
@g_xq          = internal global [786432 x i8] zeroinitializer, align 32
@g_xabs        = internal global [786432 x i8] zeroinitializer, align 32
@g_xs          = internal global [24576 x float] zeroinitializer, align 32

; --- RoPE table for 512 positions x 64 freqs (HD=128) ---
@rope_ready = internal global i8 0, align 1
@rope_cos   = internal global [32768 x float] zeroinitializer, align 32
@rope_sin   = internal global [32768 x float] zeroinitializer, align 32

; --- String constants ---
@str_rb       = private unnamed_addr constant [3 x i8] c"rb\00"
@str_fmt_i64  = private unnamed_addr constant [6 x i8] c"%lld \00"
@str_err_unk  = private unnamed_addr constant [22 x i8] c"FORTH: unknown: '%s'\0A\00"
@str_err_use  = private unnamed_addr constant [74 x i8] c"usage: qwen3_06b SCRIPT.fs MODEL.asmbin [PROMPT] [MAX_TOKENS] [NTHREADS]\0A\00"
@str_err_io   = private unnamed_addr constant [26 x i8] c"FORTH: failed to open %s\0A\00"
@str_def_prm  = private unnamed_addr constant [46 x i8] c"Explain how a CPU cache works in 2 sentences.\00"
@str_rep06b   = private unnamed_addr constant [99 x i8] c"QWEN3_06B_LLVM_FORTH threads=%lld prefill=%lldtok(%.2ftok/s) decode=%lldtok(%.2ftok/s,%.2fms/tok)\0A\00"

; --- Primitive word names ---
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
@wn_scratch   = private unnamed_addr constant [12 x i8] c"SCRATCH-PTR\00"
@wn_promptptr = private unnamed_addr constant [11 x i8] c"PROMPT-PTR\00"
@wn_promptlen = private unnamed_addr constant [11 x i8] c"PROMPT-LEN\00"
@wn_maxtoks   = private unnamed_addr constant [9 x i8] c"MAX-TOKS\00"
@wn_nthreads  = private unnamed_addr constant [9 x i8] c"NTHREADS\00"
@wn_vq8v2mv   = private unnamed_addr constant [14 x i8] c"V-Q8V2-MATVEC\00"
@wn_vq8v2mv2  = private unnamed_addr constant [15 x i8] c"V-Q8V2-MATVEC2\00"
@wn_vq8v2mv3  = private unnamed_addr constant [15 x i8] c"V-Q8V2-MATVEC3\00"
@wn_vq8v2gemm = private unnamed_addr constant [12 x i8] c"V-Q8V2-GEMM\00"
@wn_vq8v2gemm2 = private unnamed_addr constant [13 x i8] c"V-Q8V2-GEMM2\00"
@wn_vq8v2gemm3 = private unnamed_addr constant [13 x i8] c"V-Q8V2-GEMM3\00"
@wn_vq8v2emb  = private unnamed_addr constant [11 x i8] c"V-Q8V2-EMB\00"
@wn_vrmsnorm  = private unnamed_addr constant [10 x i8] c"V-RMSNORM\00"
@wn_vrmsnormb = private unnamed_addr constant [12 x i8] c"V-RMSNORM-B\00"
@wn_vqknrope  = private unnamed_addr constant [14 x i8] c"V-QKNORM-ROPE\00"
@wn_vgqa      = private unnamed_addr constant [11 x i8] c"V-GQA-ATTN\00"
@wn_vswiglu   = private unnamed_addr constant [9 x i8] c"V-SWIGLU\00"
@wn_vvadd     = private unnamed_addr constant [7 x i8] c"V-VADD\00"
@wn_vargmax   = private unnamed_addr constant [9 x i8] c"V-ARGMAX\00"
@wn_vbpeenc   = private unnamed_addr constant [13 x i8] c"V-BPE-ENCODE\00"
@wn_vtokprt   = private unnamed_addr constant [12 x i8] c"V-TOK-PRINT\00"
@wn_rep06b    = private unnamed_addr constant [15 x i8] c"REPORT-QWEN06B\00"

; --- Special syntax tokens ---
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
; SECTION 1: Qwen3-0.6B .asmbin v2 AVX2+FMA+F16C Kernels & Thread Pool
; ============================================================================

; Quantize M activation vectors X[0..m-1, 0..cols-1] into @g_xq, @g_xabs, @g_xs
define internal void @quantize_x_batch(ptr noalias readonly %x, i64 %m, i64 %cols) {
entry:
  %nblocks = lshr i64 %cols, 5
  br label %mloop

mloop:
  %t = phi i64 [ 0, %entry ], [ %tn, %mend ]
  %tdone = icmp sge i64 %t, %m
  br i1 %tdone, label %done, label %mbody

mbody:
  %x_off = mul nuw nsw i64 %t, %cols
  %q_off = mul nuw nsw i64 %t, 3072
  %s_off = mul nuw nsw i64 %t, 96
  br label %bloop

bloop:
  %b = phi i64 [ 0, %mbody ], [ %bn, %bloop ]
  %boff = shl nuw nsw i64 %b, 5
  %xidx = add nuw nsw i64 %x_off, %boff
  %xp0 = getelementptr inbounds float, ptr %x, i64 %xidx
  %xp1 = getelementptr inbounds float, ptr %xp0, i64 8
  %xp2 = getelementptr inbounds float, ptr %xp0, i64 16
  %xp3 = getelementptr inbounds float, ptr %xp0, i64 24
  %v0 = load <8 x float>, ptr %xp0, align 4
  %v1 = load <8 x float>, ptr %xp1, align 4
  %v2 = load <8 x float>, ptr %xp2, align 4
  %v3 = load <8 x float>, ptr %xp3, align 4
  %a0 = call <8 x float> @llvm.fabs.v8f32(<8 x float> %v0)
  %a1 = call <8 x float> @llvm.fabs.v8f32(<8 x float> %v1)
  %a2 = call <8 x float> @llvm.fabs.v8f32(<8 x float> %v2)
  %a3 = call <8 x float> @llvm.fabs.v8f32(<8 x float> %v3)
  %m01 = fcmp ogt <8 x float> %a0, %a1
  %mx01 = select <8 x i1> %m01, <8 x float> %a0, <8 x float> %a1
  %m23 = fcmp ogt <8 x float> %a2, %a3
  %mx23 = select <8 x i1> %m23, <8 x float> %a2, <8 x float> %a3
  %m03 = fcmp ogt <8 x float> %mx01, %mx23
  %mx03 = select <8 x i1> %m03, <8 x float> %mx01, <8 x float> %mx23
  %amax = call float @llvm.vector.reduce.fmax.v8f32(<8 x float> %mx03)
  %nz = fcmp ogt float %amax, 0.0
  %sx = fdiv float %amax, 127.0
  %inv_raw = fdiv float 127.0, %amax
  %sx_ok = select i1 %nz, float %sx, float 0.0
  %inv = select i1 %nz, float %inv_raw, float 0.0
  %sidx = add nuw nsw i64 %s_off, %b
  %sp = getelementptr inbounds [24576 x float], ptr @g_xs, i64 0, i64 %sidx
  store float %sx_ok, ptr %sp, align 4
  %invi = insertelement <8 x float> poison, float %inv, i64 0
  %invv = shufflevector <8 x float> %invi, <8 x float> poison, <8 x i32> zeroinitializer
  %s0 = fmul <8 x float> %v0, %invv
  %s1 = fmul <8 x float> %v1, %invv
  %s2 = fmul <8 x float> %v2, %invv
  %s3 = fmul <8 x float> %v3, %invv
  %r0 = call <8 x float> @llvm.rint.v8f32(<8 x float> %s0)
  %r1 = call <8 x float> @llvm.rint.v8f32(<8 x float> %s1)
  %r2 = call <8 x float> @llvm.rint.v8f32(<8 x float> %s2)
  %r3 = call <8 x float> @llvm.rint.v8f32(<8 x float> %s3)
  %i0 = fptosi <8 x float> %r0 to <8 x i32>
  %i1 = fptosi <8 x float> %r1 to <8 x i32>
  %i2 = fptosi <8 x float> %r2 to <8 x i32>
  %i3 = fptosi <8 x float> %r3 to <8 x i32>
  %q0 = trunc <8 x i32> %i0 to <8 x i8>
  %q1 = trunc <8 x i32> %i1 to <8 x i8>
  %q2 = trunc <8 x i32> %i2 to <8 x i8>
  %q3 = trunc <8 x i32> %i3 to <8 x i8>
  %qidx = add nuw nsw i64 %q_off, %boff
  %qp0 = getelementptr inbounds [786432 x i8], ptr @g_xq, i64 0, i64 %qidx
  %qp1 = getelementptr inbounds i8, ptr %qp0, i64 8
  %qp2 = getelementptr inbounds i8, ptr %qp0, i64 16
  %qp3 = getelementptr inbounds i8, ptr %qp0, i64 24
  store <8 x i8> %q0, ptr %qp0, align 8
  store <8 x i8> %q1, ptr %qp1, align 8
  store <8 x i8> %q2, ptr %qp2, align 8
  store <8 x i8> %q3, ptr %qp3, align 8
  %qv32 = load <32 x i8>, ptr %qp0, align 32
  %bn = add nuw nsw i64 %b, 1
  %bd = icmp eq i64 %bn, %nblocks
  br i1 %bd, label %mend, label %bloop

mend:
  %tn = add nuw nsw i64 %t, 1
  br label %mloop

done:
  ret void
}

; Helper: 1-row sequential 4-block (128B) unrolled AVX2+FMA+F16C Q8xQ8 matvec
; Uses precomputed |x| (@g_xabs) and software prefetch on next row!
define internal void @kern_q8v2_matvec_slice(ptr noalias readonly %w, ptr noalias writeonly %out, i64 %r_start, i64 %r_end, i64 %cols) {
entry:
  %nblocks = lshr i64 %cols, 5
  %sbytes = shl nuw nsw i64 %nblocks, 1
  %rstride = add nuw nsw i64 %cols, %sbytes
  br label %rloop

rloop:
  %r = phi i64 [ %r_start, %entry ], [ %rn, %rend ]
  %done = icmp sge i64 %r, %r_end
  br i1 %done, label %exit, label %rbody

rbody:
  %roff = mul nuw nsw i64 %r, %rstride
  %qp = getelementptr inbounds i8, ptr %w, i64 %roff
  %sp = getelementptr inbounds i8, ptr %qp, i64 %cols
  br label %bloop

bloop:
  %b = phi i64 [ 0, %rbody ], [ %bn, %bloop ]
  %a0 = phi <8 x float> [ zeroinitializer, %rbody ], [ %a0n, %bloop ]
  %a1 = phi <8 x float> [ zeroinitializer, %rbody ], [ %a1n, %bloop ]
  %a2 = phi <8 x float> [ zeroinitializer, %rbody ], [ %a2n, %bloop ]
  %a3 = phi <8 x float> [ zeroinitializer, %rbody ], [ %a3n, %bloop ]

  %shp4 = getelementptr inbounds half, ptr %sp, i64 %b
  %sh4 = load <4 x half>, ptr %shp4, align 2
  %sw4 = fpext <4 x half> %sh4 to <4 x float>
  %xsp4 = getelementptr inbounds [24576 x float], ptr @g_xs, i64 0, i64 %b
  %xs4 = load <4 x float>, ptr %xsp4, align 16
  %st4 = fmul <4 x float> %sw4, %xs4

  %sv0 = shufflevector <4 x float> %st4, <4 x float> poison, <8 x i32> <i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0, i32 0>
  %sv1 = shufflevector <4 x float> %st4, <4 x float> poison, <8 x i32> <i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1, i32 1>
  %sv2 = shufflevector <4 x float> %st4, <4 x float> poison, <8 x i32> <i32 2, i32 2, i32 2, i32 2, i32 2, i32 2, i32 2, i32 2>
  %sv3 = shufflevector <4 x float> %st4, <4 x float> poison, <8 x i32> <i32 3, i32 3, i32 3, i32 3, i32 3, i32 3, i32 3, i32 3>

  %boff = shl nuw nsw i64 %b, 5

  ; Block 0
  %xqp0 = getelementptr inbounds [786432 x i8], ptr @g_xq, i64 0, i64 %boff
  %xv0 = load <32 x i8>, ptr %xqp0, align 32
  %xa0 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %xv0, <32 x i8> %xv0)
  %wqp0 = getelementptr inbounds i8, ptr %qp, i64 %boff
  %wv0 = load <32 x i8>, ptr %wqp0, align 1
  %ws0 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv0, <32 x i8> %xv0)
  %p16_0 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa0, <32 x i8> %ws0)
  %d32_0 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_0, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df0 = sitofp <8 x i32> %d32_0 to <8 x float>
  %a0n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df0, <8 x float> %sv0, <8 x float> %a0)

  ; Block 1
  %xqp1 = getelementptr inbounds i8, ptr %xqp0, i64 32
  %xv1 = load <32 x i8>, ptr %xqp1, align 32
  %xa1 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %xv1, <32 x i8> %xv1)
  %wqp1 = getelementptr inbounds i8, ptr %wqp0, i64 32
  %wv1 = load <32 x i8>, ptr %wqp1, align 1
  %ws1 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv1, <32 x i8> %xv1)
  %p16_1 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa1, <32 x i8> %ws1)
  %d32_1 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_1, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df1 = sitofp <8 x i32> %d32_1 to <8 x float>
  %a1n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df1, <8 x float> %sv1, <8 x float> %a1)

  ; Block 2
  %xqp2 = getelementptr inbounds i8, ptr %xqp0, i64 64
  %xv2 = load <32 x i8>, ptr %xqp2, align 32
  %xa2 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %xv2, <32 x i8> %xv2)
  %wqp2 = getelementptr inbounds i8, ptr %wqp0, i64 64
  %wv2 = load <32 x i8>, ptr %wqp2, align 1
  %ws2 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv2, <32 x i8> %xv2)
  %p16_2 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa2, <32 x i8> %ws2)
  %d32_2 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_2, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df2 = sitofp <8 x i32> %d32_2 to <8 x float>
  %a2n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df2, <8 x float> %sv2, <8 x float> %a2)

  ; Block 3
  %xqp3 = getelementptr inbounds i8, ptr %xqp0, i64 96
  %xv3 = load <32 x i8>, ptr %xqp3, align 32
  %xa3 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %xv3, <32 x i8> %xv3)
  %wqp3 = getelementptr inbounds i8, ptr %wqp0, i64 96
  %wv3 = load <32 x i8>, ptr %wqp3, align 1
  %ws3 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv3, <32 x i8> %xv3)
  %p16_3 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa3, <32 x i8> %ws3)
  %d32_3 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_3, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df3 = sitofp <8 x i32> %d32_3 to <8 x float>
  %a3n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df3, <8 x float> %sv3, <8 x float> %a3)

  %bn = add nuw nsw i64 %b, 4
  %bd = icmp eq i64 %bn, %nblocks
  br i1 %bd, label %rend, label %bloop

rend:
  %s01 = fadd <8 x float> %a0n, %a1n
  %s23 = fadd <8 x float> %a2n, %a3n
  %stot = fadd <8 x float> %s01, %s23
  %sum = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %stot)
  %op = getelementptr inbounds float, ptr %out, i64 %r
  store float %sum, ptr %op, align 4
  %rn = add nuw nsw i64 %r, 1
  br label %rloop

exit:
  ret void
}

; Batched Prefill GEMM slice: streams each weight row ONCE across M tokens (4 tokens at a time!)
define internal void @kern_q8v2_gemm_slice(ptr noalias readonly %w, ptr noalias writeonly %out, i64 %r_start, i64 %r_end, i64 %rows, i64 %cols, i64 %m) {
entry:
  %nblocks = lshr i64 %cols, 5
  %sbytes = shl nuw nsw i64 %nblocks, 1
  %rstride = add nuw nsw i64 %cols, %sbytes
  %m4 = and i64 %m, -4
  br label %rloop

rloop:
  %r = phi i64 [ %r_start, %entry ], [ %rn, %rend ]
  %done = icmp sge i64 %r, %r_end
  br i1 %done, label %exit, label %rbody

rbody:
  %roff = mul nuw nsw i64 %r, %rstride
  %qp = getelementptr inbounds i8, ptr %w, i64 %roff
  %sp = getelementptr inbounds i8, ptr %qp, i64 %cols
  %next_qp = getelementptr inbounds i8, ptr %qp, i64 %rstride
  call void @llvm.prefetch.p0(ptr %next_qp, i32 0, i32 0, i32 1)
  br label %t4loop

t4loop:
  %t4 = phi i64 [ 0, %rbody ], [ %t4n, %t4end ]
  %t4_done = icmp sge i64 %t4, %m4
  br i1 %t4_done, label %t1loop, label %t4pre

t4pre:
  %qoff0 = mul nuw nsw i64 %t4, 3072
  %qoff1 = add nuw nsw i64 %qoff0, 3072
  %qoff2 = add nuw nsw i64 %qoff0, 6144
  %qoff3 = add nuw nsw i64 %qoff0, 9216
  %soff0 = mul nuw nsw i64 %t4, 96
  %soff1 = add nuw nsw i64 %soff0, 96
  %soff2 = add nuw nsw i64 %soff0, 192
  %soff3 = add nuw nsw i64 %soff0, 288
  br label %b4loop

b4loop:
  %b4 = phi i64 [ 0, %t4pre ], [ %b4n, %b4loop ]
  %acc0 = phi <8 x float> [ zeroinitializer, %t4pre ], [ %acc0n, %b4loop ]
  %acc1 = phi <8 x float> [ zeroinitializer, %t4pre ], [ %acc1n, %b4loop ]
  %acc2 = phi <8 x float> [ zeroinitializer, %t4pre ], [ %acc2n, %b4loop ]
  %acc3 = phi <8 x float> [ zeroinitializer, %t4pre ], [ %acc3n, %b4loop ]

  %boff4 = shl nuw nsw i64 %b4, 5
  %wqp4 = getelementptr inbounds i8, ptr %qp, i64 %boff4
  %wv4 = load <32 x i8>, ptr %wqp4, align 1
  %shp_1 = getelementptr inbounds half, ptr %sp, i64 %b4
  %sh_1 = load half, ptr %shp_1, align 2
  %sw_1 = fpext half %sh_1 to float

  ; Token 0
  %qi0 = add nuw nsw i64 %qoff0, %boff4
  %si0 = add nuw nsw i64 %soff0, %b4
  %xp0 = getelementptr inbounds [786432 x i8], ptr @g_xq, i64 0, i64 %qi0
  %ap0 = getelementptr inbounds [786432 x i8], ptr @g_xabs, i64 0, i64 %qi0
  %sp_0 = getelementptr inbounds [24576 x float], ptr @g_xs, i64 0, i64 %si0
  %xv_0 = load <32 x i8>, ptr %xp0, align 32
  %xa_0 = load <32 x i8>, ptr %ap0, align 32
  %xs_0 = load float, ptr %sp_0, align 4
  %sc_0 = fmul float %sw_1, %xs_0
  %sci0 = insertelement <8 x float> poison, float %sc_0, i64 0
  %scv0 = shufflevector <8 x float> %sci0, <8 x float> poison, <8 x i32> zeroinitializer
  %ws_0 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv4, <32 x i8> %xv_0)
  %p16_t0 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa_0, <32 x i8> %ws_0)
  %d32_t0 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_t0, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df_t0 = sitofp <8 x i32> %d32_t0 to <8 x float>
  %acc0n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df_t0, <8 x float> %scv0, <8 x float> %acc0)

  ; Token 1
  %qi1 = add nuw nsw i64 %qoff1, %boff4
  %si1 = add nuw nsw i64 %soff1, %b4
  %xp1 = getelementptr inbounds [786432 x i8], ptr @g_xq, i64 0, i64 %qi1
  %ap1 = getelementptr inbounds [786432 x i8], ptr @g_xabs, i64 0, i64 %qi1
  %sp_1 = getelementptr inbounds [24576 x float], ptr @g_xs, i64 0, i64 %si1
  %xv_1 = load <32 x i8>, ptr %xp1, align 32
  %xa_1 = load <32 x i8>, ptr %ap1, align 32
  %xs_1 = load float, ptr %sp_1, align 4
  %sc_1 = fmul float %sw_1, %xs_1
  %sci1 = insertelement <8 x float> poison, float %sc_1, i64 0
  %scv1 = shufflevector <8 x float> %sci1, <8 x float> poison, <8 x i32> zeroinitializer
  %ws_1 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv4, <32 x i8> %xv_1)
  %p16_t1 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa_1, <32 x i8> %ws_1)
  %d32_t1 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_t1, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df_t1 = sitofp <8 x i32> %d32_t1 to <8 x float>
  %acc1n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df_t1, <8 x float> %scv1, <8 x float> %acc1)

  ; Token 2
  %qi2 = add nuw nsw i64 %qoff2, %boff4
  %si2 = add nuw nsw i64 %soff2, %b4
  %xp2 = getelementptr inbounds [786432 x i8], ptr @g_xq, i64 0, i64 %qi2
  %ap2 = getelementptr inbounds [786432 x i8], ptr @g_xabs, i64 0, i64 %qi2
  %sp_2 = getelementptr inbounds [24576 x float], ptr @g_xs, i64 0, i64 %si2
  %xv_2 = load <32 x i8>, ptr %xp2, align 32
  %xa_2 = load <32 x i8>, ptr %ap2, align 32
  %xs_2 = load float, ptr %sp_2, align 4
  %sc_2 = fmul float %sw_1, %xs_2
  %sci2 = insertelement <8 x float> poison, float %sc_2, i64 0
  %scv2 = shufflevector <8 x float> %sci2, <8 x float> poison, <8 x i32> zeroinitializer
  %ws_2 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv4, <32 x i8> %xv_2)
  %p16_t2 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa_2, <32 x i8> %ws_2)
  %d32_t2 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_t2, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df_t2 = sitofp <8 x i32> %d32_t2 to <8 x float>
  %acc2n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df_t2, <8 x float> %scv2, <8 x float> %acc2)

  ; Token 3
  %qi3 = add nuw nsw i64 %qoff3, %boff4
  %si3 = add nuw nsw i64 %soff3, %b4
  %xp3 = getelementptr inbounds [786432 x i8], ptr @g_xq, i64 0, i64 %qi3
  %ap3 = getelementptr inbounds [786432 x i8], ptr @g_xabs, i64 0, i64 %qi3
  %sp_3 = getelementptr inbounds [24576 x float], ptr @g_xs, i64 0, i64 %si3
  %xv_3 = load <32 x i8>, ptr %xp3, align 32
  %xa_3 = load <32 x i8>, ptr %ap3, align 32
  %xs_3 = load float, ptr %sp_3, align 4
  %sc_3 = fmul float %sw_1, %xs_3
  %sci3 = insertelement <8 x float> poison, float %sc_3, i64 0
  %scv3 = shufflevector <8 x float> %sci3, <8 x float> poison, <8 x i32> zeroinitializer
  %ws_3 = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv4, <32 x i8> %xv_3)
  %p16_t3 = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa_3, <32 x i8> %ws_3)
  %d32_t3 = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_t3, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df_t3 = sitofp <8 x i32> %d32_t3 to <8 x float>
  %acc3n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df_t3, <8 x float> %scv3, <8 x float> %acc3)

  %b4n = add nuw nsw i64 %b4, 1
  %b4d = icmp eq i64 %b4n, %nblocks
  br i1 %b4d, label %t4end, label %b4loop

t4end:
  %sum_t0 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc0n)
  %sum_t1 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc1n)
  %sum_t2 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc2n)
  %sum_t3 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc3n)
  %t4_1 = add nuw nsw i64 %t4, 1
  %t4_2 = add nuw nsw i64 %t4, 2
  %t4_3 = add nuw nsw i64 %t4, 3
  %ooff0 = mul nuw nsw i64 %t4, %rows
  %ooff1 = mul nuw nsw i64 %t4_1, %rows
  %ooff2 = mul nuw nsw i64 %t4_2, %rows
  %ooff3 = mul nuw nsw i64 %t4_3, %rows
  %oidx0 = add nuw nsw i64 %ooff0, %r
  %oidx1 = add nuw nsw i64 %ooff1, %r
  %oidx2 = add nuw nsw i64 %ooff2, %r
  %oidx3 = add nuw nsw i64 %ooff3, %r
  %op_0 = getelementptr inbounds float, ptr %out, i64 %oidx0
  %op_1 = getelementptr inbounds float, ptr %out, i64 %oidx1
  %op_2 = getelementptr inbounds float, ptr %out, i64 %oidx2
  %op_3 = getelementptr inbounds float, ptr %out, i64 %oidx3
  store float %sum_t0, ptr %op_0, align 4
  store float %sum_t1, ptr %op_1, align 4
  store float %sum_t2, ptr %op_2, align 4
  store float %sum_t3, ptr %op_3, align 4
  %t4n = add nuw nsw i64 %t4, 4
  br label %t4loop

t1loop:
  %t1 = phi i64 [ %m4, %t4loop ], [ %t1n, %t1end ]
  %t1_done = icmp sge i64 %t1, %m
  br i1 %t1_done, label %rend, label %t1pre

t1pre:
  %qoff_1 = mul nuw nsw i64 %t1, 3072
  %soff_1 = mul nuw nsw i64 %t1, 96
  br label %b1loop

b1loop:
  %b1 = phi i64 [ 0, %t1pre ], [ %b1n, %b1loop ]
  %acc_1 = phi <8 x float> [ zeroinitializer, %t1pre ], [ %acc_1n, %b1loop ]
  %boff1 = shl nuw nsw i64 %b1, 5
  %wqp1_ = getelementptr inbounds i8, ptr %qp, i64 %boff1
  %wv1_ = load <32 x i8>, ptr %wqp1_, align 1
  %shp1_ = getelementptr inbounds half, ptr %sp, i64 %b1
  %sh1_ = load half, ptr %shp1_, align 2
  %sw1_ = fpext half %sh1_ to float
  %qi1_ = add nuw nsw i64 %qoff_1, %boff1
  %si1_ = add nuw nsw i64 %soff_1, %b1
  %xp1_ = getelementptr inbounds [786432 x i8], ptr @g_xq, i64 0, i64 %qi1_
  %ap1_ = getelementptr inbounds [786432 x i8], ptr @g_xabs, i64 0, i64 %qi1_
  %sp1_ = getelementptr inbounds [24576 x float], ptr @g_xs, i64 0, i64 %si1_
  %xv1_ = load <32 x i8>, ptr %xp1_, align 32
  %xa1_ = load <32 x i8>, ptr %ap1_, align 32
  %xs1_ = load float, ptr %sp1_, align 4
  %sc1_ = fmul float %sw1_, %xs1_
  %sci1_ = insertelement <8 x float> poison, float %sc1_, i64 0
  %scv1_ = shufflevector <8 x float> %sci1_, <8 x float> poison, <8 x i32> zeroinitializer
  %ws1_ = call <32 x i8> @llvm.x86.avx2.psign.b(<32 x i8> %wv1_, <32 x i8> %xv1_)
  %p16_1_ = call <16 x i16> @llvm.x86.avx2.pmadd.ub.sw(<32 x i8> %xa1_, <32 x i8> %ws1_)
  %d32_1_ = call <8 x i32> @llvm.x86.avx2.pmadd.wd(<16 x i16> %p16_1_, <16 x i16> <i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1, i16 1>)
  %df_1_ = sitofp <8 x i32> %d32_1_ to <8 x float>
  %acc_1n = call <8 x float> @llvm.fmuladd.v8f32(<8 x float> %df_1_, <8 x float> %scv1_, <8 x float> %acc_1)
  %b1n = add nuw nsw i64 %b1, 1
  %b1d = icmp eq i64 %b1n, %nblocks
  br i1 %b1d, label %t1end, label %b1loop

t1end:
  %sum_1 = call float @llvm.vector.reduce.fadd.v8f32(float 0.0, <8 x float> %acc_1n)
  %ooff_1 = mul nuw nsw i64 %t1, %rows
  %oidx_1 = add nuw nsw i64 %ooff_1, %r
  %op_1_ = getelementptr inbounds float, ptr %out, i64 %oidx_1
  store float %sum_1, ptr %op_1_, align 4
  %t1n = add nuw nsw i64 %t1, 1
  br label %t1loop

rend:
  %rn = add nuw nsw i64 %r, 1
  br label %rloop

exit:
  ret void
}

; Run slice [tid, nt) for a single matrix (m=1 -> matvec, m>1 -> batched gemm)
define internal void @run_mat_slice(ptr %w, ptr %out, i64 %rows, i64 %cols, i64 %m, i64 %tid, i64 %nt) {
entry:
  %groups = lshr i64 %rows, 2
  %g0m = mul nuw nsw i64 %groups, %tid
  %g0 = udiv i64 %g0m, %nt
  %tid1 = add nuw nsw i64 %tid, 1
  %g1m = mul nuw nsw i64 %groups, %tid1
  %g1 = udiv i64 %g1m, %nt
  %r0 = shl nuw nsw i64 %g0, 2
  %r1 = shl nuw nsw i64 %g1, 2
  %is_gemm = icmp sgt i64 %m, 1
  br i1 %is_gemm, label %do_gemm, label %do_mv

do_mv:
  call void @kern_q8v2_matvec_slice(ptr %w, ptr %out, i64 %r0, i64 %r1, i64 %cols)
  ret void

do_gemm:
  call void @kern_q8v2_gemm_slice(ptr %w, ptr %out, i64 %r0, i64 %r1, i64 %rows, i64 %cols, i64 %m)
  ret void
}

; Persistent worker thread for multi-threaded matvec/gemm (1..3 fused matrices)
define internal ptr @pool_worker(ptr %arg) {
entry:
  %tid = ptrtoint ptr %arg to i64
  br label %spin

spin:
  %last_gen = phi i64 [ 0, %entry ], [ %last_gen, %pause_lbl ], [ %cur_gen, %work_done ]
  %cur_gen = load atomic i64, ptr @g_pool_gen acquire, align 64
  %same = icmp eq i64 %cur_gen, %last_gen
  br i1 %same, label %pause_lbl, label %chk_stop

pause_lbl:
  call void @llvm.x86.sse2.pause()
  br label %spin

chk_stop:
  %stop = load atomic i64, ptr @g_pool_stop acquire, align 64
  %is_stop = icmp ne i64 %stop, 0
  br i1 %is_stop, label %ret_lbl, label %do_work

do_work:
  %k = load i64, ptr @g_job_k, align 8
  %m = load i64, ptr @g_job_m, align 8
  %cols = load i64, ptr @g_job_cols, align 8
  %nt = load i64, ptr @g_nthreads, align 8
  %w0 = load ptr, ptr @g_job_w0, align 8
  %o0 = load ptr, ptr @g_job_o0, align 8
  %r0 = load i64, ptr @g_job_r0, align 8
  call void @run_mat_slice(ptr %w0, ptr %o0, i64 %r0, i64 %cols, i64 %m, i64 %tid, i64 %nt)
  %has2 = icmp sge i64 %k, 2
  br i1 %has2, label %do_m2, label %work_done

do_m2:
  %w1 = load ptr, ptr @g_job_w1, align 8
  %o1 = load ptr, ptr @g_job_o1, align 8
  %r1 = load i64, ptr @g_job_r1, align 8
  call void @run_mat_slice(ptr %w1, ptr %o1, i64 %r1, i64 %cols, i64 %m, i64 %tid, i64 %nt)
  %has3 = icmp sge i64 %k, 3
  br i1 %has3, label %do_m3, label %work_done

do_m3:
  %w2 = load ptr, ptr @g_job_w2, align 8
  %o2 = load ptr, ptr @g_job_o2, align 8
  %r2 = load i64, ptr @g_job_r2, align 8
  call void @run_mat_slice(ptr %w2, ptr %o2, i64 %r2, i64 %cols, i64 %m, i64 %tid, i64 %nt)
  br label %work_done

work_done:
  %ign = atomicrmw add ptr @g_pool_done, i64 1 release, align 64
  br label %spin

ret_lbl:
  ret ptr null
}

; Unified dispatcher for 1..3 fused Q8_0 v2 matrices (m=1 decode, m>1 prefill)
define internal void @kern_q8v2_dispatch(ptr readonly %x, ptr readonly %w0, ptr readonly %w1, ptr readonly %w2, ptr writeonly %o0, ptr writeonly %o1, ptr writeonly %o2, i64 %r0, i64 %r1, i64 %r2, i64 %cols, i64 %m, i64 %k) {
entry:
  call void @quantize_x_batch(ptr %x, i64 %m, i64 %cols)
  %nt = load i64, ptr @g_nthreads, align 8
  %multi = icmp sgt i64 %nt, 1
  %big = icmp sge i64 %r0, 256
  %use_pool = and i1 %multi, %big
  br i1 %use_pool, label %dispatch_pool, label %single

single:
  call void @run_mat_slice(ptr %w0, ptr %o0, i64 %r0, i64 %cols, i64 %m, i64 0, i64 1)
  %s_has2 = icmp sge i64 %k, 2
  br i1 %s_has2, label %s_m2, label %s_done
s_m2:
  call void @run_mat_slice(ptr %w1, ptr %o1, i64 %r1, i64 %cols, i64 %m, i64 0, i64 1)
  %s_has3 = icmp sge i64 %k, 3
  br i1 %s_has3, label %s_m3, label %s_done
s_m3:
  call void @run_mat_slice(ptr %w2, ptr %o2, i64 %r2, i64 %cols, i64 %m, i64 0, i64 1)
  br label %s_done
s_done:
  ret void

dispatch_pool:
  store i64 %k, ptr @g_job_k, align 8
  store i64 %m, ptr @g_job_m, align 8
  store i64 %cols, ptr @g_job_cols, align 8
  store ptr %w0, ptr @g_job_w0, align 8
  store ptr %w1, ptr @g_job_w1, align 8
  store ptr %w2, ptr @g_job_w2, align 8
  store ptr %o0, ptr @g_job_o0, align 8
  store ptr %o1, ptr @g_job_o1, align 8
  store ptr %o2, ptr @g_job_o2, align 8
  store i64 %r0, ptr @g_job_r0, align 8
  store i64 %r1, ptr @g_job_r1, align 8
  store i64 %r2, ptr @g_job_r2, align 8
  store atomic i64 0, ptr @g_pool_done monotonic, align 64
  %ign_g = atomicrmw add ptr @g_pool_gen, i64 1 release, align 64

  call void @run_mat_slice(ptr %w0, ptr %o0, i64 %r0, i64 %cols, i64 %m, i64 0, i64 %nt)
  %p_has2 = icmp sge i64 %k, 2
  br i1 %p_has2, label %p_m2, label %wait_pre
p_m2:
  call void @run_mat_slice(ptr %w1, ptr %o1, i64 %r1, i64 %cols, i64 %m, i64 0, i64 %nt)
  %p_has3 = icmp sge i64 %k, 3
  br i1 %p_has3, label %p_m3, label %wait_pre
p_m3:
  call void @run_mat_slice(ptr %w2, ptr %o2, i64 %r2, i64 %cols, i64 %m, i64 0, i64 %nt)
  br label %wait_pre

wait_pre:
  %want = sub nsw i64 %nt, 1
  br label %wait_done

wait_done:
  %dc = load atomic i64, ptr @g_pool_done acquire, align 64
  %ok = icmp sge i64 %dc, %want
  br i1 %ok, label %done, label %wait_pause

wait_pause:
  call void @llvm.x86.sse2.pause()
  br label %wait_done

done:
  ret void
}

; V-Q8V2-EMB: dequantize one Q8_0 v2 row (tok_id) into FP32 out[0..cols-1]
define internal void @kern_q8v2_emb(i64 %tok_id, ptr readonly %emb, ptr writeonly %out, i64 %cols) {
entry:
  %nblocks = lshr i64 %cols, 5
  %sbytes = shl nuw nsw i64 %nblocks, 1
  %rstride = add nuw nsw i64 %cols, %sbytes
  %off = mul nuw nsw i64 %tok_id, %rstride
  %qp = getelementptr inbounds i8, ptr %emb, i64 %off
  %sp = getelementptr inbounds i8, ptr %qp, i64 %cols
  br label %bloop

bloop:
  %b = phi i64 [ 0, %entry ], [ %bn, %bloop ]
  %shp = getelementptr inbounds half, ptr %sp, i64 %b
  %sh = load half, ptr %shp, align 2
  %sf = fpext half %sh to float
  %si = insertelement <8 x float> poison, float %sf, i64 0
  %sv = shufflevector <8 x float> %si, <8 x float> poison, <8 x i32> zeroinitializer
  %boff = shl nuw nsw i64 %b, 5
  %q0 = getelementptr inbounds i8, ptr %qp, i64 %boff
  %q1 = getelementptr inbounds i8, ptr %q0, i64 8
  %q2 = getelementptr inbounds i8, ptr %q0, i64 16
  %q3 = getelementptr inbounds i8, ptr %q0, i64 24
  %b0 = load <8 x i8>, ptr %q0, align 1
  %b1 = load <8 x i8>, ptr %q1, align 1
  %b2 = load <8 x i8>, ptr %q2, align 1
  %b3 = load <8 x i8>, ptr %q3, align 1
  %i0 = sext <8 x i8> %b0 to <8 x i32>
  %i1 = sext <8 x i8> %b1 to <8 x i32>
  %i2 = sext <8 x i8> %b2 to <8 x i32>
  %i3 = sext <8 x i8> %b3 to <8 x i32>
  %f0 = sitofp <8 x i32> %i0 to <8 x float>
  %f1 = sitofp <8 x i32> %i1 to <8 x float>
  %f2 = sitofp <8 x i32> %i2 to <8 x float>
  %f3 = sitofp <8 x i32> %i3 to <8 x float>
  %v0 = fmul <8 x float> %f0, %sv
  %v1 = fmul <8 x float> %f1, %sv
  %v2 = fmul <8 x float> %f2, %sv
  %v3 = fmul <8 x float> %f3, %sv
  %o0 = getelementptr inbounds float, ptr %out, i64 %boff
  %o1 = getelementptr inbounds float, ptr %o0, i64 8
  %o2 = getelementptr inbounds float, ptr %o0, i64 16
  %o3 = getelementptr inbounds float, ptr %o0, i64 24
  store <8 x float> %v0, ptr %o0, align 4
  store <8 x float> %v1, ptr %o1, align 4
  store <8 x float> %v2, ptr %o2, align 4
  store <8 x float> %v3, ptr %o3, align 4
  %bn = add nuw nsw i64 %b, 1
  %bd = icmp eq i64 %bn, %nblocks
  br i1 %bd, label %done, label %bloop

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

; V-RMSNORM-B: batched RMSNorm over total_elems (stride n=1024)
define internal void @kern_rmsnorm_batch(ptr readonly %x, ptr readonly %w, ptr writeonly %out, i64 %total_elems) {
entry:
  br label %loop
loop:
  %off = phi i64 [ 0, %entry ], [ %offn, %body ]
  %done = icmp sge i64 %off, %total_elems
  br i1 %done, label %exit, label %body
body:
  %xp = getelementptr inbounds float, ptr %x, i64 %off
  %op = getelementptr inbounds float, ptr %out, i64 %off
  call void @kern_rmsnorm(ptr %xp, ptr %w, ptr %op, i64 1024)
  %offn = add nuw nsw i64 %off, 1024
  br label %loop
exit:
  ret void
}

; V-QKNORM-ROPE: Per-head RMSNorm + precomputed NeoX split-half RoPE (512 pos, theta=1e6)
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
  %cp = getelementptr inbounds [32768 x float], ptr @rope_cos, i64 0, i64 %idx
  %sp = getelementptr inbounds [32768 x float], ptr @rope_sin, i64 0, i64 %idx
  store float %cf, ptr %cp, align 4
  store float %sf, ptr %sp, align 4
  %in = add nuw nsw i64 %i, 1
  %id = icmp eq i64 %in, %half
  br i1 %id, label %pend, label %iloop
pend:
  %posn = add nuw nsw i64 %pos, 1
  %pd = icmp eq i64 %posn, 512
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
  %tmp = alloca [128 x float], align 32
  %half = lshr i64 %hd, 1
  %poff = mul nuw nsw i64 %pos, %half
  %cbase = getelementptr inbounds [32768 x float], ptr @rope_cos, i64 0, i64 %poff
  %sbase = getelementptr inbounds [32768 x float], ptr @rope_sin, i64 0, i64 %poff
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

; V-GQA-ATTN: Grouped-Query Attention (16Q/8KV, HD=128, up to 512 ctx)
define internal void @kern_gqa_attn(ptr readonly %q, ptr readonly %kcache, ptr readonly %vcache, ptr writeonly %out, i64 %pos, i64 %nq, i64 %nkv, i64 %hd) {
entry:
  %scores = alloca [512 x float], align 32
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

; V-ARGMAX: 8-wide SIMD argmax
define internal i64 @kern_argmax(ptr readonly %x, i64 %n) alwaysinline {
entry:
  %n8 = and i64 %n, -8
  br label %vloop

vloop:
  %i = phi i64 [ 0, %entry ], [ %in, %vloop ]
  %bv = phi <8 x float> [ <float 0xC7EFFFFFE0000000, float 0xC7EFFFFFE0000000, float 0xC7EFFFFFE0000000, float 0xC7EFFFFFE0000000, float 0xC7EFFFFFE0000000, float 0xC7EFFFFFE0000000, float 0xC7EFFFFFE0000000, float 0xC7EFFFFFE0000000>, %entry ], [ %bvn, %vloop ]
  %bi = phi <8 x i32> [ zeroinitializer, %entry ], [ %bin, %vloop ]
  %p = getelementptr inbounds float, ptr %x, i64 %i
  %v = load <8 x float>, ptr %p, align 4
  %i32 = trunc i64 %i to i32
  %ii = insertelement <8 x i32> poison, i32 %i32, i64 0
  %ib = shufflevector <8 x i32> %ii, <8 x i32> poison, <8 x i32> zeroinitializer
  %iv = add <8 x i32> %ib, <i32 0, i32 1, i32 2, i32 3, i32 4, i32 5, i32 6, i32 7>
  %gt = fcmp ogt <8 x float> %v, %bv
  %bvn = select <8 x i1> %gt, <8 x float> %v, <8 x float> %bv
  %bin = select <8 x i1> %gt, <8 x i32> %iv, <8 x i32> %bi
  %in = add nuw nsw i64 %i, 8
  %vd = icmp eq i64 %in, %n8
  br i1 %vd, label %hred, label %vloop

hred:
  %mx = call float @llvm.vector.reduce.fmax.v8f32(<8 x float> %bvn)
  br label %rloop

rloop:
  %k = phi i64 [ 0, %hred ], [ %kn, %rnext ]
  %lane_v = extractelement <8 x float> %bvn, i64 %k
  %eq = fcmp oeq float %lane_v, %mx
  br i1 %eq, label %found_lane, label %rnext
rnext:
  %kn = add nuw nsw i64 %k, 1
  %rd = icmp eq i64 %kn, 8
  br i1 %rd, label %found0, label %rloop
found0:
  %idx0 = extractelement <8 x i32> %bin, i64 0
  %idx0_64 = sext i32 %idx0 to i64
  ret i64 %idx0_64
found_lane:
  %idxl = extractelement <8 x i32> %bin, i64 %k
  %idxl_64 = sext i32 %idxl to i64
  ret i64 %idxl_64
}

; V-BPE-ENCODE: byte-level BPE encoding using .asmbin tokenizer merge_ht
define internal i64 @kern_bpe_encode(ptr readonly %model, ptr readonly %str, i64 %slen, ptr %out_ids) {
entry:
  %zlen = icmp sle i64 %slen, 0
  br i1 %zlen, label %ret_zero, label %setup

ret_zero:
  ret i64 0

setup:
  %p_mask = getelementptr inbounds i8, ptr %model, i64 56
  %mask32 = load i32, ptr %p_mask, align 4
  %ht_mask = zext i32 %mask32 to i64
  %p_otok = getelementptr inbounds i8, ptr %model, i64 64
  %off_tok = load i64, ptr %p_otok, align 8
  %tok_base = getelementptr inbounds i8, ptr %model, i64 %off_tok
  %off_b2t = load i64, ptr %tok_base, align 8
  %p_oht = getelementptr inbounds i8, ptr %tok_base, i64 24
  %off_ht = load i64, ptr %p_oht, align 8
  %b2t = getelementptr inbounds i8, ptr %tok_base, i64 %off_b2t
  %mht = getelementptr inbounds i8, ptr %tok_base, i64 %off_ht
  br label %init_loop

init_loop:
  %ii = phi i64 [ 0, %setup ], [ %iin, %init_loop ]
  %sp = getelementptr inbounds i8, ptr %str, i64 %ii
  %ch = load i8, ptr %sp, align 1
  %chu = zext i8 %ch to i64
  %btp = getelementptr inbounds i32, ptr %b2t, i64 %chu
  %tid = load i32, ptr %btp, align 4
  %op = getelementptr inbounds i32, ptr %out_ids, i64 %ii
  store i32 %tid, ptr %op, align 4
  %iin = add nuw nsw i64 %ii, 1
  %id = icmp eq i64 %iin, %slen
  br i1 %id, label %merge_outer, label %init_loop

merge_outer:
  %n = phi i64 [ %slen, %init_loop ], [ %n_dec, %shift_done ]
  %can_m = icmp sge i64 %n, 2
  br i1 %can_m, label %scan_pre, label %done

scan_pre:
  %lim = sub nsw i64 %n, 1
  br label %scan_loop

scan_loop:
  %i = phi i64 [ 0, %scan_pre ], [ %in, %scan_next ]
  %best_rank = phi i32 [ -1, %scan_pre ], [ %br_n, %scan_next ]
  %best_pos  = phi i64 [ -1, %scan_pre ], [ %bp_n, %scan_next ]
  %best_mrg  = phi i32 [ 0, %scan_pre ], [ %bm_n, %scan_next ]
  %pa = getelementptr inbounds i32, ptr %out_ids, i64 %i
  %i1 = add nuw nsw i64 %i, 1
  %pb = getelementptr inbounds i32, ptr %out_ids, i64 %i1
  %ia32 = load i32, ptr %pa, align 4
  %ib32 = load i32, ptr %pb, align 4
  %ia = zext i32 %ia32 to i64
  %ib = zext i32 %ib32 to i64
  %ia_sh = shl nuw i64 %ia, 32
  %key = or i64 %ia_sh, %ib
  %h0 = mul i64 %key, -7046029254386353131 ; 0x9E3779B97F4A7C15
  %h1 = lshr i64 %h0, 45
  %slot0 = and i64 %h1, %ht_mask
  br label %probe

probe:
  %slot = phi i64 [ %slot0, %scan_loop ], [ %slot_n, %probe_next ]
  %soff = shl nuw nsw i64 %slot, 4
  %ep = getelementptr inbounds i8, ptr %mht, i64 %soff
  %ekey = load i64, ptr %ep, align 8
  %emp = getelementptr inbounds i8, ptr %ep, i64 8
  %emrg = load i32, ptr %emp, align 4
  %erp = getelementptr inbounds i8, ptr %ep, i64 12
  %erank = load i32, ptr %erp, align 4
  %is_empty = icmp eq i32 %erank, -1
  br i1 %is_empty, label %probe_miss, label %probe_chk

probe_chk:
  %hit = icmp eq i64 %ekey, %key
  br i1 %hit, label %probe_hit, label %probe_next

probe_next:
  %s1 = add nuw nsw i64 %slot, 1
  %slot_n = and i64 %s1, %ht_mask
  br label %probe

probe_hit:
  %better = icmp ult i32 %erank, %best_rank
  %br_h = select i1 %better, i32 %erank, i32 %best_rank
  %bp_h = select i1 %better, i64 %i, i64 %best_pos
  %bm_h = select i1 %better, i32 %emrg, i32 %best_mrg
  br label %scan_next

probe_miss:
  br label %scan_next

scan_next:
  %br_n = phi i32 [ %br_h, %probe_hit ], [ %best_rank, %probe_miss ]
  %bp_n = phi i64 [ %bp_h, %probe_hit ], [ %best_pos, %probe_miss ]
  %bm_n = phi i32 [ %bm_h, %probe_hit ], [ %best_mrg, %probe_miss ]
  %in = add nuw nsw i64 %i, 1
  %sd = icmp eq i64 %in, %lim
  br i1 %sd, label %apply_chk, label %scan_loop

apply_chk:
  %found = icmp sge i64 %bp_n, 0
  br i1 %found, label %do_apply, label %done

do_apply:
  %dstp = getelementptr inbounds i32, ptr %out_ids, i64 %bp_n
  store i32 %bm_n, ptr %dstp, align 4
  %n_dec = sub nsw i64 %n, 1
  %sstart = add nuw nsw i64 %bp_n, 1
  br label %shift_loop

shift_loop:
  %si = phi i64 [ %sstart, %do_apply ], [ %sin, %shift_step ]
  %sh_done = icmp sge i64 %si, %n_dec
  br i1 %sh_done, label %shift_done, label %shift_step

shift_step:
  %si1 = add nuw nsw i64 %si, 1
  %src_p = getelementptr inbounds i32, ptr %out_ids, i64 %si1
  %dst_p = getelementptr inbounds i32, ptr %out_ids, i64 %si
  %sv = load i32, ptr %src_p, align 4
  store i32 %sv, ptr %dst_p, align 4
  %sin = add nuw nsw i64 %si, 1
  br label %shift_loop

shift_done:
  br label %merge_outer

done:
  ret i64 %n
}

; V-TOK-PRINT: stream raw UTF-8 bytes of tok_id to stdout (fd 1)
define internal void @kern_tok_print(ptr readonly %model, i64 %tok_id) {
entry:
  %p_otok = getelementptr inbounds i8, ptr %model, i64 64
  %off_tok = load i64, ptr %p_otok, align 8
  %tok_base = getelementptr inbounds i8, ptr %model, i64 %off_tok
  %p_ooff = getelementptr inbounds i8, ptr %tok_base, i64 8
  %off_offs = load i64, ptr %p_ooff, align 8
  %p_obyt = getelementptr inbounds i8, ptr %tok_base, i64 16
  %off_byts = load i64, ptr %p_obyt, align 8
  %offs = getelementptr inbounds i8, ptr %tok_base, i64 %off_offs
  %byts = getelementptr inbounds i8, ptr %tok_base, i64 %off_byts
  %ps = getelementptr inbounds i32, ptr %offs, i64 %tok_id
  %tid1 = add nuw nsw i64 %tok_id, 1
  %pe = getelementptr inbounds i32, ptr %offs, i64 %tid1
  %s32 = load i32, ptr %ps, align 4
  %e32 = load i32, ptr %pe, align 4
  %s64 = zext i32 %s32 to i64
  %e64 = zext i32 %e32 to i64
  %len = sub nsw i64 %e64, %s64
  %ok = icmp sgt i64 %len, 0
  br i1 %ok, label %do_write, label %done
do_write:
  %bp = getelementptr inbounds i8, ptr %byts, i64 %s64
  %ign = call i64 @write(i32 1, ptr %bp, i64 %len)
  br label %done
done:
  ret void
}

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

; ============================================================================
; SECTION 3: Forth Inner Interpreter (Threaded Bytecode VM)
; ============================================================================
define internal void @vm_exec(i64 %start_op) {
entry:
  %sp_init = load i64, ptr @dstack_sp, align 8
  %is_colon = icmp sge i64 %start_op, 1000
  br i1 %is_colon, label %start_colon, label %start_prim

start_prim:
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
    i64 61, label %op_scratch
    i64 62, label %op_promptptr
    i64 63, label %op_promptlen
    i64 64, label %op_maxtoks
    i64 65, label %op_nthreads
    i64 80, label %op_vq8v2mv
    i64 81, label %op_vq8v2emb
    i64 82, label %op_vrmsnorm
    i64 91, label %op_vq8v2mv2
    i64 92, label %op_vq8v2mv3
    i64 93, label %op_vq8v2gemm
    i64 94, label %op_vq8v2gemm2
    i64 95, label %op_vq8v2gemm3
    i64 96, label %op_vrmsnormb
    i64 83, label %op_vqknrope
    i64 84, label %op_vgqa
    i64 85, label %op_vswiglu
    i64 86, label %op_vvadd
    i64 87, label %op_vargmax
    i64 88, label %op_vbpeenc
    i64 89, label %op_vtokprt
    i64 90, label %op_rep06b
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
  %mp_v = load i64, ptr @g_model_ptr, align 8
  %mp_p = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %mp_v, ptr %mp_p, align 8
  %sp_mp = add nuw nsw i64 %sp, 1
  br label %next_step

op_scratch:
  %sc_v = load i64, ptr @g_scratch_ptr, align 8
  %sc_p = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %sc_v, ptr %sc_p, align 8
  %sp_sc = add nuw nsw i64 %sp, 1
  br label %next_step

op_promptptr:
  %pp_v = load i64, ptr @g_prompt_ptr, align 8
  %pp_p = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %pp_v, ptr %pp_p, align 8
  %sp_pp = add nuw nsw i64 %sp, 1
  br label %next_step

op_promptlen:
  %pl_v = load i64, ptr @g_prompt_len, align 8
  %pl_p = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %pl_v, ptr %pl_p, align 8
  %sp_pl = add nuw nsw i64 %sp, 1
  br label %next_step

op_maxtoks:
  %mt_v = load i64, ptr @g_max_toks, align 8
  %mt_p = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %mt_v, ptr %mt_p, align 8
  %sp_mt = add nuw nsw i64 %sp, 1
  br label %next_step

op_nthreads:
  %nt_v = load i64, ptr @g_nthreads, align 8
  %nt_p = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp
  store i64 %nt_v, ptr %nt_p, align 8
  %sp_nt = add nuw nsw i64 %sp, 1
  br label %next_step

op_vq8v2mv:
  ; ( x w out rows cols -- )
  %sp_q8 = sub nsw i64 %sp, 5
  %q8_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_q8
  %q8_p1 = getelementptr inbounds i64, ptr %q8_p0, i64 1
  %q8_p2 = getelementptr inbounds i64, ptr %q8_p0, i64 2
  %q8_p3 = getelementptr inbounds i64, ptr %q8_p0, i64 3
  %q8_p4 = getelementptr inbounds i64, ptr %q8_p0, i64 4
  %q8_x = load i64, ptr %q8_p0, align 8
  %q8_w = load i64, ptr %q8_p1, align 8
  %q8_o = load i64, ptr %q8_p2, align 8
  %q8_r = load i64, ptr %q8_p3, align 8
  %q8_c = load i64, ptr %q8_p4, align 8
  %q8_xp = inttoptr i64 %q8_x to ptr
  %q8_wp = inttoptr i64 %q8_w to ptr
  %q8_op = inttoptr i64 %q8_o to ptr
  call void @kern_q8v2_dispatch(ptr %q8_xp, ptr %q8_wp, ptr null, ptr null, ptr %q8_op, ptr null, ptr null, i64 %q8_r, i64 0, i64 0, i64 %q8_c, i64 1, i64 1)
  br label %next_step

op_vq8v2mv2:
  ; ( x w0 w1 o0 o1 r0 r1 cols -- )
  %sp_q2 = sub nsw i64 %sp, 8
  %q2_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_q2
  %q2_x  = load i64, ptr %q2_p0, align 8
  %q2_w0 = load i64, ptr %q2_p0, align 8 ; will overwrite below with gep
  %q2_p1 = getelementptr inbounds i64, ptr %q2_p0, i64 1
  %q2_p2 = getelementptr inbounds i64, ptr %q2_p0, i64 2
  %q2_p3 = getelementptr inbounds i64, ptr %q2_p0, i64 3
  %q2_p4 = getelementptr inbounds i64, ptr %q2_p0, i64 4
  %q2_p5 = getelementptr inbounds i64, ptr %q2_p0, i64 5
  %q2_p6 = getelementptr inbounds i64, ptr %q2_p0, i64 6
  %q2_p7 = getelementptr inbounds i64, ptr %q2_p0, i64 7
  %q2_v1 = load i64, ptr %q2_p1, align 8
  %q2_v2 = load i64, ptr %q2_p2, align 8
  %q2_v3 = load i64, ptr %q2_p3, align 8
  %q2_v4 = load i64, ptr %q2_p4, align 8
  %q2_v5 = load i64, ptr %q2_p5, align 8
  %q2_v6 = load i64, ptr %q2_p6, align 8
  %q2_v7 = load i64, ptr %q2_p7, align 8
  %q2_xp  = inttoptr i64 %q2_x to ptr
  %q2_w0p = inttoptr i64 %q2_v1 to ptr
  %q2_w1p = inttoptr i64 %q2_v2 to ptr
  %q2_o0p = inttoptr i64 %q2_v3 to ptr
  %q2_o1p = inttoptr i64 %q2_v4 to ptr
  call void @kern_q8v2_dispatch(ptr %q2_xp, ptr %q2_w0p, ptr %q2_w1p, ptr null, ptr %q2_o0p, ptr %q2_o1p, ptr null, i64 %q2_v5, i64 %q2_v6, i64 0, i64 %q2_v7, i64 1, i64 2)
  br label %next_step

op_vq8v2mv3:
  ; ( x w0 w1 w2 o0 o1 o2 r0 r1 r2 cols -- )
  %sp_q3 = sub nsw i64 %sp, 11
  %q3_p0  = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_q3
  %q3_p1  = getelementptr inbounds i64, ptr %q3_p0, i64 1
  %q3_p2  = getelementptr inbounds i64, ptr %q3_p0, i64 2
  %q3_p3  = getelementptr inbounds i64, ptr %q3_p0, i64 3
  %q3_p4  = getelementptr inbounds i64, ptr %q3_p0, i64 4
  %q3_p5  = getelementptr inbounds i64, ptr %q3_p0, i64 5
  %q3_p6  = getelementptr inbounds i64, ptr %q3_p0, i64 6
  %q3_p7  = getelementptr inbounds i64, ptr %q3_p0, i64 7
  %q3_p8  = getelementptr inbounds i64, ptr %q3_p0, i64 8
  %q3_p9  = getelementptr inbounds i64, ptr %q3_p0, i64 9
  %q3_p10 = getelementptr inbounds i64, ptr %q3_p0, i64 10
  %q3_v0  = load i64, ptr %q3_p0, align 8
  %q3_v1  = load i64, ptr %q3_p1, align 8
  %q3_v2  = load i64, ptr %q3_p2, align 8
  %q3_v3  = load i64, ptr %q3_p3, align 8
  %q3_v4  = load i64, ptr %q3_p4, align 8
  %q3_v5  = load i64, ptr %q3_p5, align 8
  %q3_v6  = load i64, ptr %q3_p6, align 8
  %q3_v7  = load i64, ptr %q3_p7, align 8
  %q3_v8  = load i64, ptr %q3_p8, align 8
  %q3_v9  = load i64, ptr %q3_p9, align 8
  %q3_v10 = load i64, ptr %q3_p10, align 8
  %q3_xp  = inttoptr i64 %q3_v0 to ptr
  %q3_w0p = inttoptr i64 %q3_v1 to ptr
  %q3_w1p = inttoptr i64 %q3_v2 to ptr
  %q3_w2p = inttoptr i64 %q3_v3 to ptr
  %q3_o0p = inttoptr i64 %q3_v4 to ptr
  %q3_o1p = inttoptr i64 %q3_v5 to ptr
  %q3_o2p = inttoptr i64 %q3_v6 to ptr
  call void @kern_q8v2_dispatch(ptr %q3_xp, ptr %q3_w0p, ptr %q3_w1p, ptr %q3_w2p, ptr %q3_o0p, ptr %q3_o1p, ptr %q3_o2p, i64 %q3_v7, i64 %q3_v8, i64 %q3_v9, i64 %q3_v10, i64 1, i64 3)
  br label %next_step

op_vq8v2gemm:
  ; ( x w out rows cols m -- )
  %sp_g1 = sub nsw i64 %sp, 6
  %g1_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_g1
  %g1_p1 = getelementptr inbounds i64, ptr %g1_p0, i64 1
  %g1_p2 = getelementptr inbounds i64, ptr %g1_p0, i64 2
  %g1_p3 = getelementptr inbounds i64, ptr %g1_p0, i64 3
  %g1_p4 = getelementptr inbounds i64, ptr %g1_p0, i64 4
  %g1_p5 = getelementptr inbounds i64, ptr %g1_p0, i64 5
  %g1_v0 = load i64, ptr %g1_p0, align 8
  %g1_v1 = load i64, ptr %g1_p1, align 8
  %g1_v2 = load i64, ptr %g1_p2, align 8
  %g1_v3 = load i64, ptr %g1_p3, align 8
  %g1_v4 = load i64, ptr %g1_p4, align 8
  %g1_v5 = load i64, ptr %g1_p5, align 8
  %g1_xp = inttoptr i64 %g1_v0 to ptr
  %g1_wp = inttoptr i64 %g1_v1 to ptr
  %g1_op = inttoptr i64 %g1_v2 to ptr
  call void @kern_q8v2_dispatch(ptr %g1_xp, ptr %g1_wp, ptr null, ptr null, ptr %g1_op, ptr null, ptr null, i64 %g1_v3, i64 0, i64 0, i64 %g1_v4, i64 %g1_v5, i64 1)
  br label %next_step

op_vq8v2gemm2:
  ; ( x w0 w1 o0 o1 r0 r1 cols m -- )
  %sp_g2 = sub nsw i64 %sp, 9
  %g2_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_g2
  %g2_p1 = getelementptr inbounds i64, ptr %g2_p0, i64 1
  %g2_p2 = getelementptr inbounds i64, ptr %g2_p0, i64 2
  %g2_p3 = getelementptr inbounds i64, ptr %g2_p0, i64 3
  %g2_p4 = getelementptr inbounds i64, ptr %g2_p0, i64 4
  %g2_p5 = getelementptr inbounds i64, ptr %g2_p0, i64 5
  %g2_p6 = getelementptr inbounds i64, ptr %g2_p0, i64 6
  %g2_p7 = getelementptr inbounds i64, ptr %g2_p0, i64 7
  %g2_p8 = getelementptr inbounds i64, ptr %g2_p0, i64 8
  %g2_v0 = load i64, ptr %g2_p0, align 8
  %g2_v1 = load i64, ptr %g2_p1, align 8
  %g2_v2 = load i64, ptr %g2_p2, align 8
  %g2_v3 = load i64, ptr %g2_p3, align 8
  %g2_v4 = load i64, ptr %g2_p4, align 8
  %g2_v5 = load i64, ptr %g2_p5, align 8
  %g2_v6 = load i64, ptr %g2_p6, align 8
  %g2_v7 = load i64, ptr %g2_p7, align 8
  %g2_v8 = load i64, ptr %g2_p8, align 8
  %g2_xp  = inttoptr i64 %g2_v0 to ptr
  %g2_w0p = inttoptr i64 %g2_v1 to ptr
  %g2_w1p = inttoptr i64 %g2_v2 to ptr
  %g2_o0p = inttoptr i64 %g2_v3 to ptr
  %g2_o1p = inttoptr i64 %g2_v4 to ptr
  call void @kern_q8v2_dispatch(ptr %g2_xp, ptr %g2_w0p, ptr %g2_w1p, ptr null, ptr %g2_o0p, ptr %g2_o1p, ptr null, i64 %g2_v5, i64 %g2_v6, i64 0, i64 %g2_v7, i64 %g2_v8, i64 2)
  br label %next_step

op_vq8v2gemm3:
  ; ( x w0 w1 w2 o0 o1 o2 r0 r1 r2 cols m -- )
  %sp_g3 = sub nsw i64 %sp, 12
  %g3_p0  = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_g3
  %g3_p1  = getelementptr inbounds i64, ptr %g3_p0, i64 1
  %g3_p2  = getelementptr inbounds i64, ptr %g3_p0, i64 2
  %g3_p3  = getelementptr inbounds i64, ptr %g3_p0, i64 3
  %g3_p4  = getelementptr inbounds i64, ptr %g3_p0, i64 4
  %g3_p5  = getelementptr inbounds i64, ptr %g3_p0, i64 5
  %g3_p6  = getelementptr inbounds i64, ptr %g3_p0, i64 6
  %g3_p7  = getelementptr inbounds i64, ptr %g3_p0, i64 7
  %g3_p8  = getelementptr inbounds i64, ptr %g3_p0, i64 8
  %g3_p9  = getelementptr inbounds i64, ptr %g3_p0, i64 9
  %g3_p10 = getelementptr inbounds i64, ptr %g3_p0, i64 10
  %g3_p11 = getelementptr inbounds i64, ptr %g3_p0, i64 11
  %g3_v0  = load i64, ptr %g3_p0, align 8
  %g3_v1  = load i64, ptr %g3_p1, align 8
  %g3_v2  = load i64, ptr %g3_p2, align 8
  %g3_v3  = load i64, ptr %g3_p3, align 8
  %g3_v4  = load i64, ptr %g3_p4, align 8
  %g3_v5  = load i64, ptr %g3_p5, align 8
  %g3_v6  = load i64, ptr %g3_p6, align 8
  %g3_v7  = load i64, ptr %g3_p7, align 8
  %g3_v8  = load i64, ptr %g3_p8, align 8
  %g3_v9  = load i64, ptr %g3_p9, align 8
  %g3_v10 = load i64, ptr %g3_p10, align 8
  %g3_v11 = load i64, ptr %g3_p11, align 8
  %g3_xp  = inttoptr i64 %g3_v0 to ptr
  %g3_w0p = inttoptr i64 %g3_v1 to ptr
  %g3_w1p = inttoptr i64 %g3_v2 to ptr
  %g3_w2p = inttoptr i64 %g3_v3 to ptr
  %g3_o0p = inttoptr i64 %g3_v4 to ptr
  %g3_o1p = inttoptr i64 %g3_v5 to ptr
  %g3_o2p = inttoptr i64 %g3_v6 to ptr
  call void @kern_q8v2_dispatch(ptr %g3_xp, ptr %g3_w0p, ptr %g3_w1p, ptr %g3_w2p, ptr %g3_o0p, ptr %g3_o1p, ptr %g3_o2p, i64 %g3_v7, i64 %g3_v8, i64 %g3_v9, i64 %g3_v10, i64 %g3_v11, i64 3)
  br label %next_step

op_vrmsnormb:
  ; ( x w out total_elems -- )
  %sp_rb = sub nsw i64 %sp, 4
  %rb_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_rb
  %rb_p1 = getelementptr inbounds i64, ptr %rb_p0, i64 1
  %rb_p2 = getelementptr inbounds i64, ptr %rb_p0, i64 2
  %rb_p3 = getelementptr inbounds i64, ptr %rb_p0, i64 3
  %rb_x = load i64, ptr %rb_p0, align 8
  %rb_w = load i64, ptr %rb_p1, align 8
  %rb_o = load i64, ptr %rb_p2, align 8
  %rb_n = load i64, ptr %rb_p3, align 8
  %rb_xp = inttoptr i64 %rb_x to ptr
  %rb_wp = inttoptr i64 %rb_w to ptr
  %rb_op = inttoptr i64 %rb_o to ptr
  call void @kern_rmsnorm_batch(ptr %rb_xp, ptr %rb_wp, ptr %rb_op, i64 %rb_n)
  br label %next_step

op_vq8v2emb:
  ; ( tok_id emb out cols -- )
  %sp_emb = sub nsw i64 %sp, 4
  %em_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_emb
  %em_p1 = getelementptr inbounds i64, ptr %em_p0, i64 1
  %em_p2 = getelementptr inbounds i64, ptr %em_p0, i64 2
  %em_p3 = getelementptr inbounds i64, ptr %em_p0, i64 3
  %em_t = load i64, ptr %em_p0, align 8
  %em_e = load i64, ptr %em_p1, align 8
  %em_o = load i64, ptr %em_p2, align 8
  %em_c = load i64, ptr %em_p3, align 8
  %em_ep = inttoptr i64 %em_e to ptr
  %em_op = inttoptr i64 %em_o to ptr
  call void @kern_q8v2_emb(i64 %em_t, ptr %em_ep, ptr %em_op, i64 %em_c)
  br label %next_step

op_vrmsnorm:
  ; ( x w out n -- )
  %sp_rn = sub nsw i64 %sp, 4
  %rn_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_rn
  %rn_p1 = getelementptr inbounds i64, ptr %rn_p0, i64 1
  %rn_p2 = getelementptr inbounds i64, ptr %rn_p0, i64 2
  %rn_p3 = getelementptr inbounds i64, ptr %rn_p0, i64 3
  %rn_x = load i64, ptr %rn_p0, align 8
  %rn_w = load i64, ptr %rn_p1, align 8
  %rn_o = load i64, ptr %rn_p2, align 8
  %rn_n = load i64, ptr %rn_p3, align 8
  %rn_xp = inttoptr i64 %rn_x to ptr
  %rn_wp = inttoptr i64 %rn_w to ptr
  %rn_op = inttoptr i64 %rn_o to ptr
  call void @kern_rmsnorm(ptr %rn_xp, ptr %rn_wp, ptr %rn_op, i64 %rn_n)
  br label %next_step

op_vqknrope:
  ; ( x wn pos nheads hd -- )
  %sp_qr = sub nsw i64 %sp, 5
  %qr_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_qr
  %qr_p1 = getelementptr inbounds i64, ptr %qr_p0, i64 1
  %qr_p2 = getelementptr inbounds i64, ptr %qr_p0, i64 2
  %qr_p3 = getelementptr inbounds i64, ptr %qr_p0, i64 3
  %qr_p4 = getelementptr inbounds i64, ptr %qr_p0, i64 4
  %qr_x = load i64, ptr %qr_p0, align 8
  %qr_w = load i64, ptr %qr_p1, align 8
  %qr_p = load i64, ptr %qr_p2, align 8
  %qr_nh = load i64, ptr %qr_p3, align 8
  %qr_hd = load i64, ptr %qr_p4, align 8
  %qr_xp = inttoptr i64 %qr_x to ptr
  %qr_wp = inttoptr i64 %qr_w to ptr
  call void @kern_qknorm_rope(ptr %qr_xp, ptr %qr_wp, i64 %qr_p, i64 %qr_nh, i64 %qr_hd)
  br label %next_step

op_vgqa:
  ; ( q kc vc out pos nq nkv hd -- )
  %sp_gq = sub nsw i64 %sp, 8
  %gq_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_gq
  %gq_p1 = getelementptr inbounds i64, ptr %gq_p0, i64 1
  %gq_p2 = getelementptr inbounds i64, ptr %gq_p0, i64 2
  %gq_p3 = getelementptr inbounds i64, ptr %gq_p0, i64 3
  %gq_p4 = getelementptr inbounds i64, ptr %gq_p0, i64 4
  %gq_p5 = getelementptr inbounds i64, ptr %gq_p0, i64 5
  %gq_p6 = getelementptr inbounds i64, ptr %gq_p0, i64 6
  %gq_p7 = getelementptr inbounds i64, ptr %gq_p0, i64 7
  %gq_q  = load i64, ptr %gq_p0, align 8
  %gq_kc = load i64, ptr %gq_p1, align 8
  %gq_vc = load i64, ptr %gq_p2, align 8
  %gq_o  = load i64, ptr %gq_p3, align 8
  %gq_ps = load i64, ptr %gq_p4, align 8
  %gq_nq = load i64, ptr %gq_p5, align 8
  %gq_nv = load i64, ptr %gq_p6, align 8
  %gq_hd = load i64, ptr %gq_p7, align 8
  %gq_qp = inttoptr i64 %gq_q to ptr
  %gq_kp = inttoptr i64 %gq_kc to ptr
  %gq_vp = inttoptr i64 %gq_vc to ptr
  %gq_op = inttoptr i64 %gq_o to ptr
  call void @kern_gqa_attn(ptr %gq_qp, ptr %gq_kp, ptr %gq_vp, ptr %gq_op, i64 %gq_ps, i64 %gq_nq, i64 %gq_nv, i64 %gq_hd)
  br label %next_step

op_vswiglu:
  ; ( g u out n -- )
  %sp_sw = sub nsw i64 %sp, 4
  %sw_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_sw
  %sw_p1 = getelementptr inbounds i64, ptr %sw_p0, i64 1
  %sw_p2 = getelementptr inbounds i64, ptr %sw_p0, i64 2
  %sw_p3 = getelementptr inbounds i64, ptr %sw_p0, i64 3
  %sw_g = load i64, ptr %sw_p0, align 8
  %sw_u = load i64, ptr %sw_p1, align 8
  %sw_o = load i64, ptr %sw_p2, align 8
  %sw_n = load i64, ptr %sw_p3, align 8
  %sw_gp = inttoptr i64 %sw_g to ptr
  %sw_up = inttoptr i64 %sw_u to ptr
  %sw_op = inttoptr i64 %sw_o to ptr
  call void @kern_swiglu(ptr %sw_gp, ptr %sw_up, ptr %sw_op, i64 %sw_n)
  br label %next_step

op_vvadd:
  ; ( a b out n -- )
  %sp_va = sub nsw i64 %sp, 4
  %va_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_va
  %va_p1 = getelementptr inbounds i64, ptr %va_p0, i64 1
  %va_p2 = getelementptr inbounds i64, ptr %va_p0, i64 2
  %va_p3 = getelementptr inbounds i64, ptr %va_p0, i64 3
  %va_a = load i64, ptr %va_p0, align 8
  %va_b = load i64, ptr %va_p1, align 8
  %va_o = load i64, ptr %va_p2, align 8
  %va_n = load i64, ptr %va_p3, align 8
  %va_ap = inttoptr i64 %va_a to ptr
  %va_bp = inttoptr i64 %va_b to ptr
  %va_op = inttoptr i64 %va_o to ptr
  call void @kern_vadd(ptr %va_ap, ptr %va_bp, ptr %va_op, i64 %va_n)
  br label %next_step

op_vargmax:
  ; ( x n -- idx )
  %sp_am = sub nsw i64 %sp, 1
  %am_s0 = sub nsw i64 %sp, 2
  %am_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %am_s0
  %am_p1 = getelementptr inbounds i64, ptr %am_p0, i64 1
  %am_x = load i64, ptr %am_p0, align 8
  %am_n = load i64, ptr %am_p1, align 8
  %am_xp = inttoptr i64 %am_x to ptr
  %am_res = call i64 @kern_argmax(ptr %am_xp, i64 %am_n)
  store i64 %am_res, ptr %am_p0, align 8
  br label %next_step

op_vbpeenc:
  ; ( model str slen out_ids -- n_toks )
  %sp_bp = sub nsw i64 %sp, 3
  %bp_s0 = sub nsw i64 %sp, 4
  %bp_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %bp_s0
  %bp_p1 = getelementptr inbounds i64, ptr %bp_p0, i64 1
  %bp_p2 = getelementptr inbounds i64, ptr %bp_p0, i64 2
  %bp_p3 = getelementptr inbounds i64, ptr %bp_p0, i64 3
  %bp_m = load i64, ptr %bp_p0, align 8
  %bp_s = load i64, ptr %bp_p1, align 8
  %bp_l = load i64, ptr %bp_p2, align 8
  %bp_o = load i64, ptr %bp_p3, align 8
  %bp_mp = inttoptr i64 %bp_m to ptr
  %bp_sp = inttoptr i64 %bp_s to ptr
  %bp_op = inttoptr i64 %bp_o to ptr
  %bp_n = call i64 @kern_bpe_encode(ptr %bp_mp, ptr %bp_sp, i64 %bp_l, ptr %bp_op)
  store i64 %bp_n, ptr %bp_p0, align 8
  br label %next_step

op_vtokprt:
  ; ( model tok_id -- )
  %sp_tp = sub nsw i64 %sp, 2
  %tp_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_tp
  %tp_p1 = getelementptr inbounds i64, ptr %tp_p0, i64 1
  %tp_m = load i64, ptr %tp_p0, align 8
  %tp_t = load i64, ptr %tp_p1, align 8
  %tp_mp = inttoptr i64 %tp_m to ptr
  call void @kern_tok_print(ptr %tp_mp, i64 %tp_t)
  br label %next_step

op_rep06b:
  ; ( pre_toks pre_ns gen_toks gen_ns threads -- )
  %sp_rp = sub nsw i64 %sp, 5
  %rp_p0 = getelementptr inbounds [256 x i64], ptr @dstack, i64 0, i64 %sp_rp
  %rp_p1 = getelementptr inbounds i64, ptr %rp_p0, i64 1
  %rp_p2 = getelementptr inbounds i64, ptr %rp_p0, i64 2
  %rp_p3 = getelementptr inbounds i64, ptr %rp_p0, i64 3
  %rp_p4 = getelementptr inbounds i64, ptr %rp_p0, i64 4
  %rp_pt = load i64, ptr %rp_p0, align 8
  %rp_pn = load i64, ptr %rp_p1, align 8
  %rp_gt = load i64, ptr %rp_p2, align 8
  %rp_gn = load i64, ptr %rp_p3, align 8
  %rp_th = load i64, ptr %rp_p4, align 8
  %pt_d = sitofp i64 %rp_pt to double
  %pn_d = sitofp i64 %rp_pn to double
  %pn_s = fdiv double %pn_d, 1.000000e+09
  %pre_tps = fdiv double %pt_d, %pn_s
  %gt_d = sitofp i64 %rp_gt to double
  %gn_d = sitofp i64 %rp_gn to double
  %gn_s = fdiv double %gn_d, 1.000000e+09
  %gen_tps = fdiv double %gt_d, %gn_s
  %ms_tot = fdiv double %gn_d, 1.000000e+06
  %ms_tok = fdiv double %ms_tot, %gt_d
  %ign_rp = call i32 (ptr, ...) @printf(ptr @str_rep06b, i64 %rp_th, i64 %rp_pt, double %pre_tps, i64 %rp_gt, double %gen_tps, double %ms_tok)
  br label %next_step


next_step:
  %ip.next = phi i64 [ %target_ip, %op_call ], [ %ip_ex, %op_exit_pop ], [ %ip_lit, %op_lit ], [ %ip_br, %op_branch ], [ %ip_0b, %op_0branch ], [ %ip1, %op_do ], [ %ip_lp, %op_loop ], [ %ip1, %op_i ], [ %ip1, %op_j ], [ %ip_al, %op_addlit ], [ %ip1, %op_dup ], [ %ip1, %op_drop ], [ %ip1, %op_swap ], [ %ip1, %op_over ], [ %ip1, %op_rot ], [ %ip1, %op_nip ], [ %ip1, %op_2dup ], [ %ip1, %op_2drop ], [ %ip1, %op_tor ], [ %ip1, %op_rfrom ], [ %ip1, %op_rfetch ], [ %ip1, %op_add ], [ %ip1, %op_sub ], [ %ip1, %op_mul ], [ %ip1, %op_div ], [ %ip1, %op_mod ], [ %ip1, %op_1plus ], [ %ip1, %op_1minus ], [ %ip1, %op_and ], [ %ip1, %op_or ], [ %ip1, %op_xor ], [ %ip1, %op_lshift ], [ %ip1, %op_rshift ], [ %ip1, %op_arshift ], [ %ip1, %op_min ], [ %ip1, %op_max ], [ %ip1, %op_negate ], [ %ip1, %op_eq ], [ %ip1, %op_ne ], [ %ip1, %op_lt ], [ %ip1, %op_gt ], [ %ip1, %op_zeq ], [ %ip1, %op_zlt ], [ %ip1, %op_zgt ], [ %ip1, %op_fetch ], [ %ip1, %op_store ], [ %ip1, %op_cfetch ], [ %ip1, %op_cstore ], [ %ip1, %op_i8fetch ], [ %ip1, %op_i32fetch ], [ %ip1, %op_i32store ], [ %ip1, %op_cmove_done ], [ %ip1, %op_zero ], [ %ip1, %op_memcmp ], [ %ip1, %op_dot ], [ %ip1, %op_emit ], [ %ip1, %op_cr ], [ %ip1, %op_nowns ], [ %ip1, %op_pstore ], [ %ip1, %op_modelptr ], [ %ip1, %op_scratch ], [ %ip1, %op_promptptr ], [ %ip1, %op_promptlen ], [ %ip1, %op_maxtoks ], [ %ip1, %op_nthreads ], [ %ip1, %op_vq8v2mv ], [ %ip1, %op_vq8v2emb ], [ %ip1, %op_vrmsnorm ], [ %ip1, %op_vqknrope ], [ %ip1, %op_vgqa ], [ %ip1, %op_vswiglu ], [ %ip1, %op_vvadd ], [ %ip1, %op_vargmax ], [ %ip1, %op_vbpeenc ], [ %ip1, %op_vtokprt ], [ %ip1, %op_rep06b ], [ %ip1, %op_vq8v2mv2 ], [ %ip1, %op_vq8v2mv3 ], [ %ip1, %op_vq8v2gemm ], [ %ip1, %op_vq8v2gemm2 ], [ %ip1, %op_vq8v2gemm3 ], [ %ip1, %op_vrmsnormb ]
  %sp.next = phi i64 [ %sp, %op_call ], [ %sp, %op_exit_pop ], [ %sp_lit, %op_lit ], [ %sp, %op_branch ], [ %sp_0b, %op_0branch ], [ %sp_do2, %op_do ], [ %sp, %op_loop ], [ %sp_i, %op_i ], [ %sp_j, %op_j ], [ %sp, %op_addlit ], [ %sp_dup, %op_dup ], [ %sp_drop, %op_drop ], [ %sp, %op_swap ], [ %sp_over, %op_over ], [ %sp, %op_rot ], [ %np1, %op_nip ], [ %sp_2dup, %op_2dup ], [ %sp_2drop, %op_2drop ], [ %sp_tor, %op_tor ], [ %sp_rf, %op_rfrom ], [ %sp_rg, %op_rfetch ], [ %ad1, %op_add ], [ %sb1, %op_sub ], [ %ml1, %op_mul ], [ %dv1, %op_div ], [ %md1, %op_mod ], [ %sp, %op_1plus ], [ %sp, %op_1minus ], [ %an1, %op_and ], [ %or1, %op_or ], [ %xr1, %op_xor ], [ %ls1, %op_lshift ], [ %rs1, %op_rshift ], [ %ar1, %op_arshift ], [ %mn1, %op_min ], [ %mx1, %op_max ], [ %sp, %op_negate ], [ %eq1, %op_eq ], [ %ne1, %op_ne ], [ %lt1, %op_lt ], [ %gt1, %op_gt ], [ %sp, %op_zeq ], [ %sp, %op_zlt ], [ %sp, %op_zgt ], [ %sp, %op_fetch ], [ %st2, %op_store ], [ %sp, %op_cfetch ], [ %cs2, %op_cstore ], [ %sp, %op_i8fetch ], [ %sp, %op_i32fetch ], [ %w322, %op_i32store ], [ %cm3, %op_cmove_done ], [ %zr2, %op_zero ], [ %mc2, %op_memcmp ], [ %dt1, %op_dot ], [ %em1, %op_emit ], [ %sp, %op_cr ], [ %sp_ns, %op_nowns ], [ %ps2, %op_pstore ], [ %sp_mp, %op_modelptr ], [ %sp_sc, %op_scratch ], [ %sp_pp, %op_promptptr ], [ %sp_pl, %op_promptlen ], [ %sp_mt, %op_maxtoks ], [ %sp_nt, %op_nthreads ], [ %sp_q8, %op_vq8v2mv ], [ %sp_emb, %op_vq8v2emb ], [ %sp_rn, %op_vrmsnorm ], [ %sp_qr, %op_vqknrope ], [ %sp_gq, %op_vgqa ], [ %sp_sw, %op_vswiglu ], [ %sp_va, %op_vvadd ], [ %sp_am, %op_vargmax ], [ %sp_bp, %op_vbpeenc ], [ %sp_tp, %op_vtokprt ], [ %sp_rp, %op_rep06b ], [ %sp_q2, %op_vq8v2mv2 ], [ %sp_q3, %op_vq8v2mv3 ], [ %sp_g1, %op_vq8v2gemm ], [ %sp_g2, %op_vq8v2gemm2 ], [ %sp_g3, %op_vq8v2gemm3 ], [ %sp_rb, %op_vrmsnormb ]
  %rsp.next = phi i64 [ %rsp_call, %op_call ], [ %rsp_ex, %op_exit_pop ], [ %rsp, %op_lit ], [ %rsp, %op_branch ], [ %rsp, %op_0branch ], [ %rsp, %op_do ], [ %rsp, %op_loop ], [ %rsp, %op_i ], [ %rsp, %op_j ], [ %rsp, %op_addlit ], [ %rsp, %op_dup ], [ %rsp, %op_drop ], [ %rsp, %op_swap ], [ %rsp, %op_over ], [ %rsp, %op_rot ], [ %rsp, %op_nip ], [ %rsp, %op_2dup ], [ %rsp, %op_2drop ], [ %rsp_tor, %op_tor ], [ %rsp_rf, %op_rfrom ], [ %rsp, %op_rfetch ], [ %rsp, %op_add ], [ %rsp, %op_sub ], [ %rsp, %op_mul ], [ %rsp, %op_div ], [ %rsp, %op_mod ], [ %rsp, %op_1plus ], [ %rsp, %op_1minus ], [ %rsp, %op_and ], [ %rsp, %op_or ], [ %rsp, %op_xor ], [ %rsp, %op_lshift ], [ %rsp, %op_rshift ], [ %rsp, %op_arshift ], [ %rsp, %op_min ], [ %rsp, %op_max ], [ %rsp, %op_negate ], [ %rsp, %op_eq ], [ %rsp, %op_ne ], [ %rsp, %op_lt ], [ %rsp, %op_gt ], [ %rsp, %op_zeq ], [ %rsp, %op_zlt ], [ %rsp, %op_zgt ], [ %rsp, %op_fetch ], [ %rsp, %op_store ], [ %rsp, %op_cfetch ], [ %rsp, %op_cstore ], [ %rsp, %op_i8fetch ], [ %rsp, %op_i32fetch ], [ %rsp, %op_i32store ], [ %rsp, %op_cmove_done ], [ %rsp, %op_zero ], [ %rsp, %op_memcmp ], [ %rsp, %op_dot ], [ %rsp, %op_emit ], [ %rsp, %op_cr ], [ %rsp, %op_nowns ], [ %rsp, %op_pstore ], [ %rsp, %op_modelptr ], [ %rsp, %op_scratch ], [ %rsp, %op_promptptr ], [ %rsp, %op_promptlen ], [ %rsp, %op_maxtoks ], [ %rsp, %op_nthreads ], [ %rsp, %op_vq8v2mv ], [ %rsp, %op_vq8v2emb ], [ %rsp, %op_vrmsnorm ], [ %rsp, %op_vqknrope ], [ %rsp, %op_vgqa ], [ %rsp, %op_vswiglu ], [ %rsp, %op_vvadd ], [ %rsp, %op_vargmax ], [ %rsp, %op_vbpeenc ], [ %rsp, %op_vtokprt ], [ %rsp, %op_rep06b ], [ %rsp, %op_vq8v2mv2 ], [ %rsp, %op_vq8v2mv3 ], [ %rsp, %op_vq8v2gemm ], [ %rsp, %op_vq8v2gemm2 ], [ %rsp, %op_vq8v2gemm3 ], [ %rsp, %op_vrmsnormb ]
  %lsp.next = phi i64 [ %lsp, %op_call ], [ %lsp, %op_exit_pop ], [ %lsp, %op_lit ], [ %lsp, %op_branch ], [ %lsp, %op_0branch ], [ %lsp_do, %op_do ], [ %lsp_lp, %op_loop ], [ %lsp, %op_i ], [ %lsp, %op_j ], [ %lsp, %op_addlit ], [ %lsp, %op_dup ], [ %lsp, %op_drop ], [ %lsp, %op_swap ], [ %lsp, %op_over ], [ %lsp, %op_rot ], [ %lsp, %op_nip ], [ %lsp, %op_2dup ], [ %lsp, %op_2drop ], [ %lsp, %op_tor ], [ %lsp, %op_rfrom ], [ %lsp, %op_rfetch ], [ %lsp, %op_add ], [ %lsp, %op_sub ], [ %lsp, %op_mul ], [ %lsp, %op_div ], [ %lsp, %op_mod ], [ %lsp, %op_1plus ], [ %lsp, %op_1minus ], [ %lsp, %op_and ], [ %lsp, %op_or ], [ %lsp, %op_xor ], [ %lsp, %op_lshift ], [ %lsp, %op_rshift ], [ %lsp, %op_arshift ], [ %lsp, %op_min ], [ %lsp, %op_max ], [ %lsp, %op_negate ], [ %lsp, %op_eq ], [ %lsp, %op_ne ], [ %lsp, %op_lt ], [ %lsp, %op_gt ], [ %lsp, %op_zeq ], [ %lsp, %op_zlt ], [ %lsp, %op_zgt ], [ %lsp, %op_fetch ], [ %lsp, %op_store ], [ %lsp, %op_cfetch ], [ %lsp, %op_cstore ], [ %lsp, %op_i8fetch ], [ %lsp, %op_i32fetch ], [ %lsp, %op_i32store ], [ %lsp, %op_cmove_done ], [ %lsp, %op_zero ], [ %lsp, %op_memcmp ], [ %lsp, %op_dot ], [ %lsp, %op_emit ], [ %lsp, %op_cr ], [ %lsp, %op_nowns ], [ %lsp, %op_pstore ], [ %lsp, %op_modelptr ], [ %lsp, %op_scratch ], [ %lsp, %op_promptptr ], [ %lsp, %op_promptlen ], [ %lsp, %op_maxtoks ], [ %lsp, %op_nthreads ], [ %lsp, %op_vq8v2mv ], [ %lsp, %op_vq8v2emb ], [ %lsp, %op_vrmsnorm ], [ %lsp, %op_vqknrope ], [ %lsp, %op_vgqa ], [ %lsp, %op_vswiglu ], [ %lsp, %op_vvadd ], [ %lsp, %op_vargmax ], [ %lsp, %op_vbpeenc ], [ %lsp, %op_vtokprt ], [ %lsp, %op_rep06b ], [ %lsp, %op_vq8v2mv2 ], [ %lsp, %op_vq8v2mv3 ], [ %lsp, %op_vq8v2gemm ], [ %lsp, %op_vq8v2gemm2 ], [ %lsp, %op_vq8v2gemm3 ], [ %lsp, %op_vrmsnormb ]
  br label %dispatch

vm_halt:
  store i64 %sp, ptr @dstack_sp, align 8
  ret void
}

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
  call void @dict_add(ptr @wn_exit,      i64 0)
  call void @dict_add(ptr @wn_i,         i64 6)
  call void @dict_add(ptr @wn_j,         i64 7)
  call void @dict_add(ptr @wn_dup,       i64 10)
  call void @dict_add(ptr @wn_drop,      i64 11)
  call void @dict_add(ptr @wn_swap,      i64 12)
  call void @dict_add(ptr @wn_over,      i64 13)
  call void @dict_add(ptr @wn_rot,       i64 14)
  call void @dict_add(ptr @wn_nip,       i64 15)
  call void @dict_add(ptr @wn_2dup,      i64 16)
  call void @dict_add(ptr @wn_2drop,     i64 17)
  call void @dict_add(ptr @wn_tor,       i64 18)
  call void @dict_add(ptr @wn_rfrom,     i64 19)
  call void @dict_add(ptr @wn_rfetch,    i64 20)
  call void @dict_add(ptr @wn_add,       i64 21)
  call void @dict_add(ptr @wn_sub,       i64 22)
  call void @dict_add(ptr @wn_mul,       i64 23)
  call void @dict_add(ptr @wn_div,       i64 24)
  call void @dict_add(ptr @wn_mod,       i64 25)
  call void @dict_add(ptr @wn_1plus,     i64 26)
  call void @dict_add(ptr @wn_1minus,    i64 27)
  call void @dict_add(ptr @wn_and,       i64 28)
  call void @dict_add(ptr @wn_or,        i64 29)
  call void @dict_add(ptr @wn_xor,       i64 30)
  call void @dict_add(ptr @wn_lshift,    i64 31)
  call void @dict_add(ptr @wn_rshift,    i64 32)
  call void @dict_add(ptr @wn_arshift,   i64 33)
  call void @dict_add(ptr @wn_min,       i64 34)
  call void @dict_add(ptr @wn_max,       i64 35)
  call void @dict_add(ptr @wn_negate,    i64 36)
  call void @dict_add(ptr @wn_eq,        i64 37)
  call void @dict_add(ptr @wn_ne,        i64 38)
  call void @dict_add(ptr @wn_lt,        i64 39)
  call void @dict_add(ptr @wn_gt,        i64 40)
  call void @dict_add(ptr @wn_zeq,       i64 41)
  call void @dict_add(ptr @wn_zlt,       i64 42)
  call void @dict_add(ptr @wn_zgt,       i64 43)
  call void @dict_add(ptr @wn_fetch,     i64 44)
  call void @dict_add(ptr @wn_store,     i64 45)
  call void @dict_add(ptr @wn_pstore,    i64 58)
  call void @dict_add(ptr @wn_cfetch,    i64 46)
  call void @dict_add(ptr @wn_cstore,    i64 47)
  call void @dict_add(ptr @wn_i8fetch,   i64 48)
  call void @dict_add(ptr @wn_i32fetch,  i64 49)
  call void @dict_add(ptr @wn_i32store,  i64 50)
  call void @dict_add(ptr @wn_cmove,     i64 51)
  call void @dict_add(ptr @wn_zero,      i64 52)
  call void @dict_add(ptr @wn_memcmp,    i64 53)
  call void @dict_add(ptr @wn_dot,       i64 54)
  call void @dict_add(ptr @wn_emit,      i64 55)
  call void @dict_add(ptr @wn_cr,        i64 56)
  call void @dict_add(ptr @wn_nowns,     i64 57)
  call void @dict_add(ptr @wn_modelptr,  i64 60)
  call void @dict_add(ptr @wn_scratch,   i64 61)
  call void @dict_add(ptr @wn_promptptr, i64 62)
  call void @dict_add(ptr @wn_promptlen, i64 63)
  call void @dict_add(ptr @wn_maxtoks,   i64 64)
  call void @dict_add(ptr @wn_nthreads,  i64 65)
  call void @dict_add(ptr @wn_vq8v2mv,   i64 80)
  call void @dict_add(ptr @wn_vq8v2mv2,  i64 91)
  call void @dict_add(ptr @wn_vq8v2mv3,  i64 92)
  call void @dict_add(ptr @wn_vq8v2gemm, i64 93)
  call void @dict_add(ptr @wn_vq8v2gemm2,i64 94)
  call void @dict_add(ptr @wn_vq8v2gemm3,i64 95)
  call void @dict_add(ptr @wn_vrmsnormb, i64 96)
  call void @dict_add(ptr @wn_vq8v2emb,  i64 81)
  call void @dict_add(ptr @wn_vrmsnorm,  i64 82)
  call void @dict_add(ptr @wn_vqknrope,  i64 83)
  call void @dict_add(ptr @wn_vgqa,      i64 84)
  call void @dict_add(ptr @wn_vswiglu,   i64 85)
  call void @dict_add(ptr @wn_vvadd,     i64 86)
  call void @dict_add(ptr @wn_vargmax,   i64 87)
  call void @dict_add(ptr @wn_vbpeenc,   i64 88)
  call void @dict_add(ptr @wn_vtokprt,   i64 89)
  call void @dict_add(ptr @wn_rep06b,    i64 90)
  ret void
}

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

; ============================================================================
; SECTION 5: Program Entrypoint (@main in Pure LLVM IR)
; ============================================================================
define i32 @main(i32 %argc, ptr %argv) {
entry:
  %ok_args = icmp sge i32 %argc, 3
  br i1 %ok_args, label %load_args, label %bad_args

bad_args:
  %ign_u = call i32 (ptr, ...) @printf(ptr @str_err_use)
  ret i32 2

load_args:
  %p_a1 = getelementptr inbounds ptr, ptr %argv, i64 1
  %p_a2 = getelementptr inbounds ptr, ptr %argv, i64 2
  %script_path = load ptr, ptr %p_a1, align 8
  %model_path  = load ptr, ptr %p_a2, align 8

  ; Optional argv[3]: prompt string
  %has_p = icmp sge i32 %argc, 4
  br i1 %has_p, label %use_arg_p, label %use_def_p

use_arg_p:
  %p_a3 = getelementptr inbounds ptr, ptr %argv, i64 3
  %arg_p = load ptr, ptr %p_a3, align 8
  br label %set_p

use_def_p:
  br label %set_p

set_p:
  %prm = phi ptr [ %arg_p, %use_arg_p ], [ @str_def_prm, %use_def_p ]
  %prm_len = call i64 @strlen(ptr %prm)
  %prm_i = ptrtoint ptr %prm to i64
  store i64 %prm_i, ptr @g_prompt_ptr, align 8
  store i64 %prm_len, ptr @g_prompt_len, align 8

  ; Optional argv[4]: max_tokens
  %has_mt = icmp sge i32 %argc, 5
  br i1 %has_mt, label %parse_mt, label %chk_nt

parse_mt:
  %p_a4 = getelementptr inbounds ptr, ptr %argv, i64 4
  %mt_s = load ptr, ptr %p_a4, align 8
  %mt32 = call i32 @atoi(ptr %mt_s)
  %mt64 = sext i32 %mt32 to i64
  store i64 %mt64, ptr @g_max_toks, align 8
  br label %chk_nt

chk_nt:
  ; Optional argv[5]: nthreads (1..32)
  %has_nt = icmp sge i32 %argc, 6
  br i1 %has_nt, label %parse_nt, label %map_model

parse_nt:
  %p_a5 = getelementptr inbounds ptr, ptr %argv, i64 5
  %nt_s = load ptr, ptr %p_a5, align 8
  %nt32 = call i32 @atoi(ptr %nt_s)
  %nt64 = sext i32 %nt32 to i64
  %nt_lo = icmp slt i64 %nt64, 1
  %nt_c1 = select i1 %nt_lo, i64 1, i64 %nt64
  %nt_hi = icmp sgt i64 %nt_c1, 32
  %nt_c2 = select i1 %nt_hi, i64 32, i64 %nt_c1
  store i64 %nt_c2, ptr @g_nthreads, align 8
  br label %map_model

map_model:
  %fd = call i32 @open(ptr %model_path, i32 0) ; O_RDONLY
  %fd_ok = icmp sge i32 %fd, 0
  br i1 %fd_ok, label %do_mmap, label %io_err_model

io_err_model:
  %ign_em = call i32 (ptr, ...) @printf(ptr @str_err_io, ptr %model_path)
  ret i32 2

do_mmap:
  %msz = call i64 @lseek(i32 %fd, i64 0, i32 2) ; SEEK_END
  %mp = call ptr @mmap(ptr null, i64 %msz, i32 1, i32 32770, i32 %fd, i64 0) ; PROT_READ, MAP_PRIVATE
  %ign_cl = call i32 @close(i32 %fd)
  %mp_i = ptrtoint ptr %mp to i64
  store i64 %mp_i, ptr @g_model_ptr, align 8

  ; Allocate 120 MiB scratch + KV cache (28L x 512 x 1024 x 4 x 2 + activations)
  %scratch_buf = call ptr @calloc(i64 1, i64 167772160)
  %scratch_i = ptrtoint ptr %scratch_buf to i64
  store i64 %scratch_i, ptr @g_scratch_ptr, align 8

  ; Spawn persistent worker threads if nthreads > 1
  %nt_v = load i64, ptr @g_nthreads, align 8
  %need_pool = icmp sgt i64 %nt_v, 1
  br i1 %need_pool, label %spawn_loop, label %read_script_open

spawn_loop:
  %ti = phi i64 [ 1, %do_mmap ], [ %tin, %spawn_loop ]
  %tidp = getelementptr inbounds [32 x i64], ptr @g_tids, i64 0, i64 %ti
  %argp = inttoptr i64 %ti to ptr
  %ign_pt = call i32 @pthread_create(ptr %tidp, ptr null, ptr @pool_worker, ptr %argp)
  %tin = add nuw nsw i64 %ti, 1
  %sp_done = icmp eq i64 %tin, %nt_v
  br i1 %sp_done, label %read_script_open, label %spawn_loop

read_script_open:
  %fs = call ptr @fopen(ptr %script_path, ptr @str_rb)
  %fs_ok = icmp ne ptr %fs, null
  br i1 %fs_ok, label %read_script, label %io_err_script

io_err_script:
  %ign_es = call i32 (ptr, ...) @printf(ptr @str_err_io, ptr %script_path)
  ret i32 2

read_script:
  %ign_s1 = call i32 @fseek(ptr %fs, i64 0, i32 2)
  %slen = call i64 @ftell(ptr %fs)
  %ign_s2 = call i32 @fseek(ptr %fs, i64 0, i32 0)
  %slen1 = add i64 %slen, 1
  %sbuf = call ptr @calloc(i64 1, i64 %slen1)
  %ign_rs = call i64 @fread(ptr %sbuf, i64 1, i64 %slen, ptr %fs)
  %ign_cs = call i32 @fclose(ptr %fs)

  call void @init_dict()
  call void @forth_eval(ptr %sbuf, i64 %slen)

  ; Stop worker pool cleanly
  %nt_end = load i64, ptr @g_nthreads, align 8
  %had_pool = icmp sgt i64 %nt_end, 1
  br i1 %had_pool, label %stop_pool, label %cleanup

stop_pool:
  store atomic i64 1, ptr @g_pool_stop release, align 64
  %ign_sg = atomicrmw add ptr @g_pool_gen, i64 1 release, align 64
  br label %cleanup

cleanup:
  call void @free(ptr %sbuf)
  call void @free(ptr %scratch_buf)
  %ign_um = call i32 @munmap(ptr %mp, i64 %msz)
  ret i32 0
}
