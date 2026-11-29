/* Multiboot 1 32-bit -> 64-bit Long Mode trampoline (2 MiB identity paging, AVX2 enabled) */
.section .multiboot, "a"
.align 4
.long 0x1BADB002        /* magic */
.long 0x00000000        /* flags */
.long -(0x1BADB002)     /* checksum */

.section .bss
.align 4096
pml4: .skip 4096
pdpt: .skip 4096
pd:   .skip 4096
.align 16
stack_bottom: .skip 65536
stack_top:

.section .rodata
.align 8
gdt64:
    .quad 0x0000000000000000
    .quad 0x00AF9A000000FFFF  /* 64-bit code */
    .quad 0x00AF92000000FFFF  /* 64-bit data */
gdt64_ptr:
    .word (gdt64_ptr - gdt64 - 1)
    .quad gdt64

.section .text
.code32
.global _start
.extern kmain
_start:
    cli
    /* Identity-map first 1 GiB using 512 x 2 MiB huge pages */
    movl $pdpt, %eax
    orl  $0x03, %eax
    movl %eax, pml4

    movl $pd, %eax
    orl  $0x03, %eax
    movl %eax, pdpt

    xorl %ecx, %ecx
1:  movl %ecx, %eax
    shll $21, %eax
    orl  $0x83, %eax          /* Present | RW | 2MiB PS */
    movl %eax, pd(,%ecx,8)
    movl $0,   pd+4(,%ecx,8)
    incl %ecx
    cmpl $512, %ecx
    jne  1b

    /* Load PML4 into CR3 */
    movl $pml4, %eax
    movl %eax, %cr3

    /* Enable PAE + OSFXSR + OSXMMEXCPT in CR4 */
    movl %cr4, %eax
    orl  $(1 << 5) | (1 << 9) | (1 << 10), %eax
    movl %eax, %cr4

    /* Enable Long Mode (EFER.LME) */
    movl $0xC0000080, %ecx
    rdmsr
    orl  $(1 << 8), %eax
    wrmsr

    /* Enable Paging + SSE (CR0.PG=1, CR0.MP=1, CR0.EM=0) */
    movl %cr0, %eax
    andl $~(1 << 2), %eax
    orl  $(1 << 31) | (1 << 1), %eax
    movl %eax, %cr0

    lgdt gdt64_ptr
    ljmp $0x08, $long_mode_start

.code64
long_mode_start:
    movw $0x10, %ax
    movw %ax, %ds
    movw %ax, %es
    movw %ax, %ss
    movw %ax, %fs
    movw %ax, %gs
    lea  stack_top(%rip), %rsp
    call kmain
2:  hlt
    jmp 2b
