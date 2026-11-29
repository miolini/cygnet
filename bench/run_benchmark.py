#!/usr/bin/env python3
"""Comparative interleaved benchmark: alesha-pro/llm.asm 05-ebpf-jev (C baseline) and Cygnet (Pure LLVM IR + Forth)."""
import argparse
import os
import re
import statistics
import subprocess
import sys

MODEL = "reference/llm.asm/05-ebpf-jev/ml/out/ebpf_jev_model.bin"
VECS = "data/parity_vectors.bin"
SCRIPT = "phases/05_ebpf_jev/jev.fs"

LINE_RE = re.compile(
    r"^(?P<tag>\S+)\s+parity=(?P<parity>\S+)\s+total_inferences=(?P<n>\d+)\s+"
    r"batch_avg_ns=(?P<avg>[0-9.]+)\s+p50_ns=(?P<p50>\d+)\s+p95_ns=(?P<p95>\d+)\s+"
    r"p99_ns=(?P<p99>\d+)\s+throughput_ips=(?P<tput>[0-9.]+)\s+sink=(?P<sink>\d+)"
)

def run_one(cmd):
    out = subprocess.check_output(cmd, text=True).strip()
    m = LINE_RE.match(out)
    if not m:
        raise RuntimeError(f"Unexpected output from {cmd}: {out}")
    return {
        "parity": m.group("parity"),
        "n": int(m.group("n")),
        "avg": float(m.group("avg")),
        "p50": int(m.group("p50")),
        "p95": int(m.group("p95")),
        "p99": int(m.group("p99")),
        "tput": float(m.group("tput")),
        "sink": int(m.group("sink")),
    }

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--iters", type=int, default=200)
    args = ap.parse_args()

    targets = [
        ("Ref C (-O2, upstream Makefile)", ["./bench/ref_jev_O2", MODEL, VECS, str(args.iters)], "bench/ref_jev_O2"),
        ("Ref C (-O3 -mcpu=apple-m2)",     ["./bench/ref_jev_O3", MODEL, VECS, str(args.iters)], "bench/ref_jev_O3"),
        ("Cygnet: Pure LLVM IR + Forth",   ["./phases/05_ebpf_jev/forth_jev", SCRIPT, MODEL, VECS, str(args.iters)], "phases/05_ebpf_jev/forth_jev"),
    ]

    results = {name: [] for name, _, _ in targets}
    for t in range(args.trials):
        for name, cmd, _ in targets:
            res = run_one(cmd)
            results[name].append(res)

    # Verify parity and identical sink across all runs
    sinks = set()
    for name, runs in results.items():
        for r in runs:
            assert r["parity"] == "500/500", f"{name} parity failed: {r['parity']}"
            sinks.add(r["sink"])
    assert len(sinks) == 1, f"Anti-DCE sink mismatch across implementations: {sinks}"
    sink_val = next(iter(sinks))

    print(f"Comparative Benchmark ({args.trials} interleaved trials x {args.iters * 500:,} inferences = {args.trials * args.iters * 500:,} total/impl)")
    print(f"Parity: 500/500 (0-LSB bit-exact) | Shared anti-DCE sink: {sink_val}\n")

    summary = {}
    for name, _, bin_path in targets:
        runs = results[name]
        summary[name] = {
            "avg_med": statistics.median(r["avg"] for r in runs),
            "avg_min": min(r["avg"] for r in runs),
            "p50_med": statistics.median(r["p50"] for r in runs),
            "p95_med": statistics.median(r["p95"] for r in runs),
            "p99_med": statistics.median(r["p99"] for r in runs),
            "tput_med": statistics.median(r["tput"] for r in runs),
            "bin_bytes": os.path.getsize(bin_path),
        }

    ref_o2 = summary["Ref C (-O2, upstream Makefile)"]["avg_med"]
    ref_o3 = summary["Ref C (-O3 -mcpu=apple-m2)"]["avg_med"]

    print(f"{'Implementation':<34} | {'Avg (ns)':>9} | {'p50 (ns)':>8} | {'p95 (ns)':>8} | {'p99 (ns)':>8} | {'Throughput':>14} | {'vs C -O2':>8} | {'vs C -O3':>8} | {'Bin (B)':>8}")
    print("-" * 130)
    for name, _, _ in targets:
        s = summary[name]
        sp_o2 = ref_o2 / s["avg_med"]
        sp_o3 = ref_o3 / s["avg_med"]
        print(
            f"{name:<34} | {s['avg_med']:>9.2f} | {s['p50_med']:>8.0f} | {s['p95_med']:>8.0f} | {s['p99_med']:>8.0f} | "
            f"{s['tput_med']:>10,.0f} /s | {sp_o2:>7.2f}x | {sp_o3:>7.2f}x | {s['bin_bytes']:>8,d}"
        )

if __name__ == "__main__":
    main()
