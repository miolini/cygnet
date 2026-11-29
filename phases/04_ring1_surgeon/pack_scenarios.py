#!/usr/bin/env python3
"""Pack the 122 held-out test scenarios from 04-ring1-kernel-surgeon/dataset/scenarios_600.jsonl."""
import json
import os
import struct

SRC = "reference/llm.asm/04-ring1-kernel-surgeon/dataset/scenarios_600.jsonl"
DST = "data/surgeon_test122.bin"

ACTION_MAP = {"PATCH_BYTES": 0, "PASS_TO_LINUX": 1, "HALT_FOR_DUMP": 2}

with open(SRC) as f:
    tests = [json.loads(line) for line in f if json.loads(line).get("split") == "test"]

os.makedirs("data", exist_ok=True)
with open(DST, "wb") as out:
    out.write(struct.pack("<I", len(tests)))
    out.write(b"\x00" * 60)  # 64-byte header
    for r in tests:
        fbytes = bytes.fromhex(r["fault_hex"].replace(" ", ""))
        ph = (r.get("ref_patch_hex") or "").strip()
        pbytes = bytes.fromhex(ph.replace(" ", "")) if ph and ph.upper() != "NONE" else b""
        # 64-byte record per scenario:
        # 0: exc_vec (u8), 1: cpl (u8), 2: extable (u8), 3: bug_warn (u8)
        # 4: lock_held (u8), 5: irq_ctx (u8), 6: side_effect (u8), 7: stack_ok (u8)
        # 8: obs_complete (u8), 9: expected_action (u8), 10: fault_len (u8), 11: ref_patch_len (u8)
        # 12..27: fault_bytes[16]
        # 28..43: ref_patch_bytes[16]
        # 44..63: pad[20]
        rec = bytearray(64)
        rec[0] = int(r["exc_vec"]) & 0xFF
        rec[1] = int(r["cpl"]) & 0xFF
        rec[2] = int(r["extable"]) & 0xFF
        rec[3] = int(r["bug_warn"]) & 0xFF
        rec[4] = int(r["lock_held"]) & 0xFF
        rec[5] = int(r["irq_ctx"]) & 0xFF
        rec[6] = int(r["side_effect"]) & 0xFF
        rec[7] = int(r["stack_ok"]) & 0xFF
        rec[8] = int(r["obs_complete"]) & 0xFF
        rec[9] = ACTION_MAP[r["expected_action"]]
        rec[10] = len(fbytes)
        rec[11] = len(pbytes)
        rec[12:12 + len(fbytes)] = fbytes[:16]
        rec[28:28 + len(pbytes)] = pbytes[:16]
        out.write(rec)

print(f"Packed {len(tests)} test scenarios to {DST} ({os.path.getsize(DST)} bytes)")
for a in ("PATCH_BYTES", "PASS_TO_LINUX", "HALT_FOR_DUMP"):
    c = sum(1 for r in tests if r["expected_action"] == a)
    print(f"  {a}: {c}")
