LLVM_BIN ?= /opt/homebrew/opt/llvm/bin
OPT      := $(LLVM_BIN)/opt
LLC      := $(LLVM_BIN)/llc
CLANG    := $(LLVM_BIN)/clang
OBJCOPY  := $(LLVM_BIN)/llvm-objcopy

SYSROOT  := qemu_x86/sysroot
LIBDIR   := $(SYSROOT)/usr/lib/x86_64-linux-gnu
X86_LD   := ld.lld -m elf_x86_64 -s --gc-sections --dynamic-linker=/lib64/ld-linux-x86-64.so.2 -L$(LIBDIR) $(LIBDIR)/crt1.o $(LIBDIR)/crti.o
X86_LLC  := $(LLC) -mtriple=x86_64-unknown-linux-gnu -mcpu=x86-64-v3 -O3 -function-sections -data-sections -filetype=obj
X86_INC  := -isystem $(SYSROOT)/usr/include -isystem $(SYSROOT)/usr/include/x86_64-linux-gnu

MODEL    := reference/llm.asm/05-ebpf-jev/ml/out/ebpf_jev_model.bin
VECS     := data/parity_vectors.bin
ITERS    ?= 200

.PHONY: all bench bench-qemu bench-all-qemu phases-x86 verify-ir clean

all: $(VECS) bench/ref_jev_O2 bench/ref_jev_O3 phases/05_ebpf_jev/forth_jev

$(VECS): scripts/pack_vectors.py reference/llm.asm/05-ebpf-jev/ml/out/parity_vectors.json
	python3 scripts/pack_vectors.py

bench/ref_jev_O2: bench/ref_jev.c reference/llm.asm/05-ebpf-jev/bpf/ebpf_jev_common.h
	$(CLANG) -O2 bench/ref_jev.c -o $@

bench/ref_jev_O3: bench/ref_jev.c reference/llm.asm/05-ebpf-jev/bpf/ebpf_jev_common.h
	$(CLANG) -O3 -mcpu=apple-m2 bench/ref_jev.c -o $@

phases/05_ebpf_jev/forth_vm.bc: phases/05_ebpf_jev/forth_vm.ll
	$(OPT) -O3 $< -o $@

phases/05_ebpf_jev/forth_vm.o: phases/05_ebpf_jev/forth_vm.bc
	$(LLC) -mcpu=apple-m2 -O3 -function-sections -data-sections -filetype=obj $< -o $@

phases/05_ebpf_jev/forth_jev: phases/05_ebpf_jev/forth_vm.o
	$(CLANG) -Wl,-dead_strip $< -o $@ && strip $@

bench: all
	python3 bench/run_benchmark.py --iters $(ITERS)

verify-ir:
	@for f in phases/05_ebpf_jev/forth_vm.ll phases/05_ebpf_jev/forth_vm_x86_64.ll phases/01_qwen3/qwen3_vm.ll phases/01_qwen3/qwen3_06b_vm.ll phases/02_baremetal_os/kernel.ll phases/03_minigpt_train/train_vm.ll phases/04_ring1_surgeon/surgeon_vm.ll; do \
		$(OPT) -passes=verify -disable-output "$$f" && echo "VERIFY OK: $$f"; \
	done

# Zero-Docker QEMU x86_64 Linux 6.12 + Bare-Metal build for all 5 phases
phases-x86: $(VECS)
	python3 qemu_x86/fetch_and_build_vm.py
	python3 phases/01_qwen3/gen_qwen3.py
	python3 phases/04_ring1_surgeon/pack_scenarios.py
	# Minify Forth programs (strip comments + extra whitespace) for compact deployment
	python3 scripts/minify_forth.py phases/01_qwen3/qwen3.fs data/min/qwen3.fs
	python3 scripts/minify_forth.py phases/01_qwen3/qwen3_06b.fs data/min/qwen3_06b.fs
	python3 scripts/minify_forth.py phases/03_minigpt_train/train.fs data/min/train.fs
	python3 scripts/minify_forth.py phases/04_ring1_surgeon/surgeon.fs data/min/surgeon.fs
	python3 scripts/minify_forth.py phases/05_ebpf_jev/jev.fs data/min/jev.fs
	# Phase 01: Qwen3 Q8_0 (Pure LLVM IR + Forth vs Ref C -O2/-O3) + Real Qwen3-0.6B (.asmbin v2)
	$(OPT) -O3 phases/01_qwen3/qwen3_vm.ll -o phases/01_qwen3/qwen3_vm.bc
	$(X86_LLC) phases/01_qwen3/qwen3_vm.bc -o phases/01_qwen3/qwen3_vm.o
	$(X86_LD) phases/01_qwen3/qwen3_vm.o -lm -lc $(LIBDIR)/crtn.o -o phases/01_qwen3/qwen3_forth_x86_64
	$(OPT) -O3 phases/01_qwen3/qwen3_06b_vm.ll -o phases/01_qwen3/qwen3_06b_vm.bc
	$(X86_LLC) phases/01_qwen3/qwen3_06b_vm.bc -o phases/01_qwen3/qwen3_06b_vm.o
	$(X86_LD) phases/01_qwen3/qwen3_06b_vm.o -lm -lc $(LIBDIR)/crtn.o -o phases/01_qwen3/qwen3_06b_x86_64
	$(CLANG) --target=x86_64-linux-gnu -O2 -fno-pie $(X86_INC) -c phases/01_qwen3/ref_qwen3.c -o phases/01_qwen3/ref_qwen3_O2.o
	$(X86_LD) phases/01_qwen3/ref_qwen3_O2.o -lm -lc $(LIBDIR)/crtn.o -o phases/01_qwen3/ref_qwen3_O2
	$(CLANG) --target=x86_64-linux-gnu -O3 -march=x86-64-v3 -fno-pie $(X86_INC) -c phases/01_qwen3/ref_qwen3.c -o phases/01_qwen3/ref_qwen3_O3.o
	$(X86_LD) phases/01_qwen3/ref_qwen3_O3.o -lm -lc $(LIBDIR)/crtn.o -o phases/01_qwen3/ref_qwen3_O3
	# Phase 02: Bare-Metal Multiboot 1 x86-64 Forth OS (zero Linux, zero libc)
	$(CLANG) --target=x86_64-none-elf -c phases/02_baremetal_os/boot.s -o phases/02_baremetal_os/boot.o
	$(OPT) -O2 phases/02_baremetal_os/kernel.ll -o phases/02_baremetal_os/kernel.bc
	$(LLC) -mtriple=x86_64-unknown-none-elf -mcpu=x86-64 -O3 -function-sections -data-sections -filetype=obj phases/02_baremetal_os/kernel.bc -o phases/02_baremetal_os/kernel.o
	ld.lld --gc-sections -T phases/02_baremetal_os/linker.ld -o phases/02_baremetal_os/forth_os64.elf phases/02_baremetal_os/boot.o phases/02_baremetal_os/kernel.o
	$(OBJCOPY) -O elf32-i386 --strip-all phases/02_baremetal_os/forth_os64.elf phases/02_baremetal_os/forth_os.elf
	# Phase 03: Mini-GPT Trainer + Braille TUI (Pure LLVM IR + Forth)
	$(OPT) -O3 phases/03_minigpt_train/train_vm.ll -o phases/03_minigpt_train/train_vm.bc
	$(X86_LLC) phases/03_minigpt_train/train_vm.bc -o phases/03_minigpt_train/train_vm.o
	$(X86_LD) phases/03_minigpt_train/train_vm.o -lm -lc $(LIBDIR)/crtn.o -o phases/03_minigpt_train/train_forth_x86_64
	# Phase 04: Ring -1 Kernel Surgeon + Live #PF/#DE/#UD Patching (Pure LLVM IR + Forth)
	$(OPT) -O3 phases/04_ring1_surgeon/surgeon_vm.ll -o phases/04_ring1_surgeon/surgeon_vm.bc
	$(X86_LLC) phases/04_ring1_surgeon/surgeon_vm.bc -o phases/04_ring1_surgeon/surgeon_vm.o
	$(X86_LD) phases/04_ring1_surgeon/surgeon_vm.o -lc $(LIBDIR)/crtn.o -o phases/04_ring1_surgeon/surgeon_forth_x86_64
	# Phase 05: Linux 6.12 eBPF-Jev 21 KB INT8 RNN (Pure LLVM IR + Forth vs Ref C -O2/-O3)
	$(CLANG) --target=x86_64-linux-gnu -O2 -fno-pie $(X86_INC) -c bench/ref_jev.c -o qemu_x86/ref_jev_O2.o
	$(X86_LD) qemu_x86/ref_jev_O2.o -lc $(LIBDIR)/crtn.o -o qemu_x86/ref_jev_O2
	$(CLANG) --target=x86_64-linux-gnu -O3 -march=x86-64-v3 -fno-pie $(X86_INC) -c bench/ref_jev.c -o qemu_x86/ref_jev_O3.o
	$(X86_LD) qemu_x86/ref_jev_O3.o -lc $(LIBDIR)/crtn.o -o qemu_x86/ref_jev_O3
	$(OPT) -O3 phases/05_ebpf_jev/forth_vm_x86_64.ll -o qemu_x86/forth_vm_x86_64.bc
	$(X86_LLC) qemu_x86/forth_vm_x86_64.bc -o qemu_x86/forth_vm_x86_64.o
	$(X86_LD) qemu_x86/forth_vm_x86_64.o -lc $(LIBDIR)/crtn.o -o qemu_x86/forth_jev_x86_64

bench-qemu: phases-x86
	printf "/bench\n/halt\n" | qemu-system-x86_64 -machine pc -cpu max -m 128M -no-reboot -nographic -monitor none -nic none -kernel phases/02_baremetal_os/forth_os.elf
	qemu-system-x86_64 -machine q35 -cpu max -m 1024 -smp 2 -no-reboot -nographic -monitor none -nic none \
	  -virtfs local,path="$$PWD",mount_tag=workspace,security_model=none,id=jev \
	  -kernel qemu_x86/vmlinuz -initrd qemu_x86/initramfs.cpio.gz \
	  -append "console=ttyS0 panic=1 quiet lsm=lockdown,capability,landlock,yama,apparmor,bpf"

bench-all-qemu: bench-qemu

clean:
	rm -f bench/ref_jev_O2 bench/ref_jev_O3 phases/05_ebpf_jev/*.bc phases/05_ebpf_jev/*.o phases/05_ebpf_jev/forth_jev \
	      phases/01_qwen3/*.bc phases/01_qwen3/*.o phases/01_qwen3/qwen3_forth_x86_64 phases/01_qwen3/qwen3_06b_x86_64 phases/01_qwen3/ref_qwen3_O2 phases/01_qwen3/ref_qwen3_O3 \
	      phases/02_baremetal_os/*.bc phases/02_baremetal_os/*.o phases/02_baremetal_os/*.elf \
	      phases/03_minigpt_train/*.bc phases/03_minigpt_train/*.o phases/03_minigpt_train/train_forth_x86_64 \
	      phases/04_ring1_surgeon/*.bc phases/04_ring1_surgeon/*.o phases/04_ring1_surgeon/surgeon_forth_x86_64 \
	      qemu_x86/*.bc qemu_x86/*.o qemu_x86/ref_jev_O2 qemu_x86/ref_jev_O3 qemu_x86/forth_jev_x86_64
