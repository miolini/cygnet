#!/usr/bin/env python3
"""
Zero-Docker Debian trixie (Linux 6.12 amd64) kernel + sysroot + initramfs builder for native macOS QEMU x86_64.
Downloads official Debian trixie .deb packages directly from deb.debian.org.
"""
import glob
import gzip
import os
import shutil
import subprocess
import urllib.request

BASE_URL = "https://deb.debian.org/debian/"
PKGS = {
    "kernel":  "pool/main/l/linux-signed-amd64/linux-image-6.12.117+deb13-amd64_6.12.117-1_amd64.deb",
    "busybox": "pool/main/b/busybox/busybox-static_1.37.0-6+b9_amd64.deb",
    "libc6":   "pool/main/g/glibc/libc6_2.41-12+deb13u5_amd64.deb",
    "libc6dev":"pool/main/g/glibc/libc6-dev_2.41-12+deb13u5_amd64.deb",
    "linhdr":  "pool/main/l/linux/linux-libc-dev_6.12.117-1_all.deb",
}

ROOT = os.path.abspath("qemu_x86")
CACHE = os.path.join(ROOT, "cache")
SYSROOT = os.path.join(ROOT, "sysroot")
INITRD_DIR = os.path.join(ROOT, "initrd_tree")

os.makedirs(CACHE, exist_ok=True)

def download(name, rel):
    dst = os.path.join(CACHE, os.path.basename(rel))
    if not os.path.exists(dst):
        print(f"Downloading {name}: {BASE_URL + rel}")
        urllib.request.urlretrieve(BASE_URL + rel, dst)
    else:
        print(f"Cached {name}: {dst}")
    return dst

def extract_deb(deb_path, dst_dir):
    os.makedirs(dst_dir, exist_ok=True)
    tmp = os.path.join(CACHE, "ar_tmp")
    if os.path.exists(tmp):
        shutil.rmtree(tmp)
    os.makedirs(tmp)
    subprocess.check_call(["ar", "x", deb_path], cwd=tmp)
    data_tars = glob.glob(os.path.join(tmp, "data.tar.*"))
    assert data_tars, f"No data.tar.* in {deb_path}"
    tar_file = data_tars[0]
    if tar_file.endswith(".xz"):
        cmd = f"xz -dc '{tar_file}' | tar -xf - -C '{dst_dir}'"
    elif tar_file.endswith(".zst"):
        cmd = f"zstd -dc '{tar_file}' | tar -xf - -C '{dst_dir}'"
    else:
        cmd = f"tar -xf '{tar_file}' -C '{dst_dir}'"
    subprocess.check_call(["sh", "-c", cmd])
    shutil.rmtree(tmp)

def main():
    debs = {k: download(k, v) for k, v in PKGS.items()}

    # 1. Extract kernel + check BPF_LSM config
    kdir = os.path.join(ROOT, "kernel_pkg")
    if not os.path.exists(os.path.join(ROOT, "vmlinuz")):
        print("Extracting Linux 6.12 amd64 kernel...")
        extract_deb(debs["kernel"], kdir)
        vmlinuz = glob.glob(os.path.join(kdir, "boot", "vmlinuz-6.12*"))[0]
        cfg = glob.glob(os.path.join(kdir, "boot", "config-6.12*"))[0]
        shutil.copy2(vmlinuz, os.path.join(ROOT, "vmlinuz"))
        shutil.copy2(cfg, os.path.join(ROOT, "config"))
        with open(cfg) as f:
            txt = f.read()
        for opt in ("CONFIG_BPF_LSM=y", "CONFIG_DEBUG_INFO_BTF=y", "CONFIG_BPF_JIT=y", "CONFIG_CGROUPS=y"):
            assert opt in txt, f"Missing {opt}"
        print(f"Verified kernel config: {os.path.basename(vmlinuz)} (BPF_LSM=y, DEBUG_INFO_BTF=y, BPF_JIT=y)")

    # 2. Extract x86_64-linux-gnu sysroot (libc6 + libc6-dev + linux-libc-dev)
    if not os.path.exists(os.path.join(SYSROOT, "usr", "include", "stdio.h")):
        print("Extracting Debian trixie x86_64-linux-gnu sysroot...")
        for k in ("libc6", "libc6dev", "linhdr"):
            extract_deb(debs[k], SYSROOT)
        # Fix absolute paths in GNU ld scripts (libc.so and libm.so) for cross-linking with ld.lld
        libdir = os.path.join(SYSROOT, "usr", "lib", "x86_64-linux-gnu")
        with open(os.path.join(libdir, "libc.so"), "w") as f:
            f.write("/* GNU ld script */\nOUTPUT_FORMAT(elf64-x86-64)\nGROUP ( libc.so.6 libc_nonshared.a AS_NEEDED ( ld-linux-x86-64.so.2 ) )\n")
        with open(os.path.join(libdir, "libm.so"), "w") as f:
            f.write("/* GNU ld script */\nOUTPUT_FORMAT(elf64-x86-64)\nGROUP ( libm.so.6 )\n")

    # 3. Build minimal initramfs with busybox-static, glibc runtime, and 9p/virtio kernel modules
    if os.path.exists(INITRD_DIR):
        shutil.rmtree(INITRD_DIR)
    for d in ("bin", "sbin", "usr/bin", "usr/sbin", "lib/x86_64-linux-gnu", "lib64", "proc", "sys", "dev", "work", "tmp", "run", "modules"):
        os.makedirs(os.path.join(INITRD_DIR, d), exist_ok=True)

    bb_tmp = os.path.join(CACHE, "bb_tmp")
    extract_deb(debs["busybox"], bb_tmp)
    bb_bin = glob.glob(os.path.join(bb_tmp, "**", "busybox"), recursive=True)[0]
    shutil.copy2(bb_bin, os.path.join(INITRD_DIR, "bin", "busybox"))
    os.chmod(os.path.join(INITRD_DIR, "bin", "busybox"), 0o755)
    for app in ("sh", "mount", "mkdir", "insmod", "ls", "cat", "grep", "echo", "uname", "poweroff", "sleep", "chmod", "cp"):
        os.symlink("busybox", os.path.join(INITRD_DIR, "bin", app))
    shutil.rmtree(bb_tmp)

    # Copy glibc runtime dynamic loader + libc + libm
    src_lib = os.path.join(SYSROOT, "usr", "lib", "x86_64-linux-gnu")
    for libname in ("ld-linux-x86-64.so.2", "libc.so.6", "libm.so.6"):
        src = os.path.join(src_lib, libname)
        shutil.copy2(src, os.path.join(INITRD_DIR, "lib", "x86_64-linux-gnu", libname))
    os.symlink("../lib/x86_64-linux-gnu/ld-linux-x86-64.so.2", os.path.join(INITRD_DIR, "lib64", "ld-linux-x86-64.so.2"))

    # Copy required 9p + virtio modules (decompress .xz -> .ko so busybox insmod loads them directly)
    mod_base = glob.glob(os.path.join(kdir, "usr", "lib", "modules", "6.12*"))
    if not mod_base:
        mod_base = glob.glob(os.path.join(kdir, "lib", "modules", "6.12*"))
    mod_root = mod_base[0]
    wanted_mods = [
        "virtio_pci_legacy_dev.ko",
        "virtio_pci_modern_dev.ko",
        "virtio_pci.ko",
        "netfs.ko",
        "9pnet.ko",
        "9pnet_virtio.ko",
        "9p.ko",
    ]
    copied = []
    for want in wanted_mods:
        matches = glob.glob(os.path.join(mod_root, "**", want + "*"), recursive=True)
        if matches:
            src = matches[0]
            dst = os.path.join(INITRD_DIR, "modules", want)
            if src.endswith(".xz"):
                with open(dst, "wb") as out:
                    subprocess.check_call(["xz", "-dc", src], stdout=out)
            elif src.endswith(".zst"):
                with open(dst, "wb") as out:
                    subprocess.check_call(["zstd", "-dc", src], stdout=out)
            else:
                shutil.copy2(src, dst)
            copied.append(want)
    print("Bundled kernel modules:", copied)

    # Write /init
    init_sh = os.path.join(INITRD_DIR, "init")
    with open(init_sh, "w") as f:
        f.write("""#!/bin/sh
export PATH=/bin:/sbin:/usr/bin:/usr/sbin
mount -t proc proc /proc
mount -t sysfs sysfs /sys
mount -t devtmpfs dev /dev 2>/dev/null || true
mkdir -p /sys/fs/cgroup /sys/kernel/security /work
mount -t securityfs securityfs /sys/kernel/security
mount -t cgroup2 cgroup2 /sys/fs/cgroup

for m in virtio_pci_legacy_dev.ko virtio_pci_modern_dev.ko virtio_pci.ko netfs.ko 9pnet.ko 9pnet_virtio.ko 9p.ko; do
    [ -f "/modules/$m" ] && insmod "/modules/$m" 2>/dev/null || true
done

mount -t 9p -o trans=virtio,version=9p2000.L,msize=1048576 workspace /work
echo "=== QEMU x86_64 Guest Ready ==="
echo "KERNEL: $(uname -r) $(uname -m)"
echo "LSM: $(cat /sys/kernel/security/lsm)"
grep -m1 "model name\\|flags" /proc/cpuinfo || true

if [ -x /work/qemu_x86/guest_bench.sh ]; then
    /work/qemu_x86/guest_bench.sh
    echo "QEMU_BENCH_DONE"
else
    echo "No /work/qemu_x86/guest_bench.sh found"
fi
poweroff -f
""")
    os.chmod(init_sh, 0o755)

    # Pack initramfs.cpio.gz
    initrd_out = os.path.join(ROOT, "initramfs.cpio.gz")
    subprocess.check_call(
        ["sh", "-c", f"find . | cpio -H newc -o --quiet | gzip -1 > '{initrd_out}'"],
        cwd=INITRD_DIR,
    )
    print(f"Built {initrd_out} ({os.path.getsize(initrd_out):,} bytes)")

if __name__ == "__main__":
    main()
