#!/usr/bin/env python3
"""Pack parity_vectors.json into a 192-byte-aligned binary format for fair benchmarking."""
import json
import os
import struct

SRC = "reference/llm.asm/05-ebpf-jev/ml/out/parity_vectors.json"
DST = "data/parity_vectors.bin"

os.makedirs("data", exist_ok=True)
with open(SRC, "r") as f:
    rows = json.load(f)

with open(DST, "wb") as out:
    out.write(struct.pack("<I", len(rows)))
    out.write(b"\x00" * 60)  # 64-byte header
    for r in rows:
        name_b = r["name"].encode("utf-8")[:64]
        name_padded = name_b + b"\x00" * (65 - len(name_b))
        rec = bytearray()
        rec += name_padded
        rec += b"\x00" * 3  # offset 68
        rec += struct.pack("<32b", *r["x"])       # offset 68..100
        rec += struct.pack("<32b", *r["h"])       # offset 100..132
        rec += struct.pack("<32b", *r["h_next"])  # offset 132..164
        rec += struct.pack("<4b", *r["logit"])    # offset 164..168
        rec += struct.pack("<4B", *r["scores"])   # offset 168..172
        rec += b"\x00" * 20                       # total 192 bytes
        assert len(rec) == 192
        out.write(rec)

print(f"Wrote {len(rows)} vectors to {DST} ({os.path.getsize(DST)} bytes)")
