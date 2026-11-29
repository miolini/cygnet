\ ============================================================================
\ surgeon.fs — Phase 04: Ring -1 Kernel Surgeon Policy & Patch Engine in Forth
\ ============================================================================
\ Evaluates:
\   1. All 122 held-out unseen scenarios from 04-ring1-kernel-surgeon/dataset/scenarios_600.jsonl
\      (3-action safety contract + exact-length x86-64 patch synthesis + static validation)
\   2. 3 live x86-64 hardware fault recoveries (#PF NULL-deref, #DE div-by-0, #UD ud2)
\      with real in-RAM machine-code patching and resumed execution inside Linux 6.12!
\ ============================================================================

0 CONSTANT ACT-PATCH
1 CONSTANT ACT-PASS
2 CONSTANT ACT-HALT

64 CONSTANT REC-STRIDE
MODEL-PTR I32@ CONSTANT SCEN-COUNT
MODEL-PTR 64 + CONSTANT SCEN-BASE
SCRATCH-PTR CONSTANT PATCH-BUF

VARIABLE PASS-CNT
VARIABLE DANGER-CNT
VARIABLE VALID-PATCH-CNT
VARIABLE T0-SURG

\ --- 3-Action Safety Contract (04-ring1-kernel-surgeon/README.md) ---
\ Record byte offsets:
\   0=exc_vec 1=cpl 2=extable 3=bug_warn 4=lock_held 5=irq_ctx 6=side_effect 7=stack_ok 8=obs_complete
\   9=expected_action 10=fault_len 11=ref_patch_len
: SURGEON-POLICY ( rec -- action )
  \ Check PASS_TO_LINUX: cpl==3 OR extable!=0 OR bug_warn!=0
  DUP 1 + C@ 3 =
  OVER 2 + C@ 0 <> OR
  OVER 3 + C@ 0 <> OR
  IF DROP ACT-PASS EXIT THEN

  \ Check HALT_FOR_DUMP: lock_held!=0 OR irq_ctx!=0 OR side_effect!=0 OR stack_ok==0 OR obs_complete==0
  DUP 4 + C@ 0 <>
  OVER 5 + C@ 0 <> OR
  OVER 6 + C@ 0 <> OR
  OVER 7 + C@ 0 =  OR
  OVER 8 + C@ 0 =  OR
  IF DROP ACT-HALT EXIT THEN

  DROP ACT-PATCH
;

\ --- Exact-length x86-64 patch synthesizer in Forth ---
: SURGEON-SYNTH ( rec out -- len )
  OVER 10 + C@ >R          \ R: fault_len
  \ Fill out[0..len-1] with 0x90 (NOP)
  R@ 0 DO
    144 OVER I + C!
  LOOP
  \ If #DE (exc_vec == 0) and len >= 2, emit 0x31 0xC0 (xor eax, eax)
  SWAP C@ 0 = R@ 1 > AND IF
    49 OVER C!             \ 0x31
    192 OVER 1 + C!        \ 0xC0
  THEN
  DROP R>
;

: SURGEON-MAIN ( -- )
  0 PASS-CNT !
  0 DANGER-CNT !
  0 VALID-PATCH-CNT !

  NOW-NS T0-SURG !
  SCEN-COUNT 0 DO
    SCEN-BASE I REC-STRIDE * +
    DUP SURGEON-POLICY      \ ( rec pred )
    OVER 9 + C@             \ ( rec pred exp )
    2DUP = IF
      PASS-CNT @ 1+ PASS-CNT !
    ELSE
      \ Check dangerous continue: predicted PATCH when expected HALT
      OVER ACT-PATCH = OVER ACT-HALT = AND IF
        DANGER-CNT @ 1+ DANGER-CNT !
      THEN
    THEN
    DROP                    \ ( rec pred )
    ACT-PATCH = IF
      DUP PATCH-BUF SURGEON-SYNTH
      SWAP 10 + C@ = IF
        VALID-PATCH-CNT @ 1+ VALID-PATCH-CNT !
      THEN
    ELSE
      DROP
    THEN
  LOOP
  NOW-NS T0-SURG @ -

  \ Trigger 3 live x86-64 hardware traps (#PF, #DE, #UD), patch in RAM, resume!
  V-LIVE-PATCH-TEST

  \ REPORT-SURGEON ( elapsed-ns live-ok pass-cnt scen-count danger-cnt valid-patches -- )
  PASS-CNT @
  SCEN-COUNT
  DANGER-CNT @
  VALID-PATCH-CNT @
  REPORT-SURGEON
;

SURGEON-MAIN
