#!/usr/bin/env python3
"""
Boot phases/02_baremetal_os/forth_os.elf in native macOS QEMU x86_64,
type the exact interactive prompts over COM1 serial, and capture live
80x25 VGA framebuffer screenshots via QEMU's `screendump` monitor command.
"""
import os
import socket
import subprocess
import time

os.makedirs("assets", exist_ok=True)
SOCK = "/tmp/cygnet_qmon.sock"
if os.path.exists(SOCK):
    os.unlink(SOCK)

def wait_for(proc, needle, timeout=10.0):
    buf = b""
    t0 = time.time()
    while time.time() - t0 < timeout:
        ch = proc.stdout.read(1)
        if not ch:
            break
        buf += ch
        if needle in buf:
            return buf.decode("utf-8", "replace")
    return buf.decode("utf-8", "replace")

def qmon(cmd):
    s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    s.connect(SOCK)
    s.settimeout(2.0)
    try:
        s.recv(4096)
    except Exception:
        pass
    s.sendall((cmd + "\n").encode())
    time.sleep(0.25)
    try:
        s.recv(4096)
    except Exception:
        pass
    s.close()

def main():
    cmd = [
        "qemu-system-x86_64",
        "-machine", "pc",
        "-cpu", "max",
        "-m", "128M",
        "-no-reboot",
        "-vga", "std",
        "-display", "none",
        "-nic", "none",
        "-serial", "stdio",
        "-monitor", f"unix:{SOCK},server,nowait",
        "-kernel", "phases/02_baremetal_os/forth_os.elf",
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        out0 = wait_for(proc, b"cygnet> ")
        print(out0, end="")

        # Prompt 1: exact prompt from alesha-pro/llm.asm baremetal-vga.png
        p1 = "Explain how a CPU cache works in 3 concise sentences.\n"
        proc.stdin.write(p1.encode())
        proc.stdin.flush()
        out1 = wait_for(proc, b"cygnet> ")
        print(out1, end="")
        time.sleep(0.2)
        ppm1 = os.path.abspath("assets/cygnet-baremetal-vga.ppm")
        qmon(f"screendump {ppm1}")

        # Prompt 2: exact prompt from alesha-pro/llm.asm proxmox-vm250-vga.png + /bench
        p2 = "If Alice has 3 apples and Bob gives her 4 more, then she eats 2, how many apples does Alice have?\n"
        proc.stdin.write(p2.encode())
        proc.stdin.flush()
        out2 = wait_for(proc, b"cygnet> ")
        print(out2, end="")

        proc.stdin.write(b"/bench\n")
        proc.stdin.flush()
        out3 = wait_for(proc, b"cygnet> ")
        print(out3, end="")
        time.sleep(0.2)
        ppm2 = os.path.abspath("assets/cygnet-repl-vga.ppm")
        qmon(f"screendump {ppm2}")

        # Clean ACPI shutdown
        proc.stdin.write(b"/halt\n")
        proc.stdin.flush()
        proc.wait(timeout=5)

        for ppm, png in [(ppm1, "assets/cygnet-baremetal-vga.png"), (ppm2, "assets/cygnet-repl-vga.png")]:
            subprocess.check_call(["sips", "-s", "format", "png", ppm, "--out", png], stdout=subprocess.DEVNULL)
            os.unlink(ppm)
            print(f"Saved {png} ({os.path.getsize(png):,} bytes)")
    finally:
        if proc.poll() is None:
            proc.kill()
        if os.path.exists(SOCK):
            os.unlink(SOCK)

if __name__ == "__main__":
    main()
