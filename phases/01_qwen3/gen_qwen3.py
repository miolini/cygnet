#!/usr/bin/env python3
"""
Pure-stdlib Python generator for a deterministic Qwen3-architecture Q8_0 binary model
+ exact FP32/Q8_0 reference (GQA 4Q/2KV, per-head QK-Norm, NeoX RoPE theta=1e6, SwiGLU, tied LM head).
"""
import array
import math
import os
import random
import struct

L, D, NQ, NKV, HD, FF, V = 4, 128, 4, 2, 32, 256, 256
KV_DIM = NKV * HD
ROPE_THETA = 1e6
RMS_EPS = 1e-6
GEN_STEPS = 16
PROMPT_TOK = 42

def rand_f32_list(rng, n, std, mean=0.0):
    return [mean + rng.gauss(0.0, std) for _ in range(n)]

def quantize_q8_0(w, rows, cols):
    nb = cols // 32
    q = array.array("b", [0] * (rows * cols))
    s = array.array("f", [0.0] * (rows * nb))
    for r in range(rows):
        row_off = r * cols
        s_off = r * nb
        for b in range(nb):
            bo = row_off + b * 32
            amax = max(abs(w[bo + i]) for i in range(32))
            sc = (amax / 127.0) if amax > 0.0 else 1.0
            s[s_off + b] = sc
            inv = 1.0 / sc
            for i in range(32):
                v = int(round(w[bo + i] * inv))
                if v < -127: v = -127
                elif v > 127: v = 127
                q[bo + i] = v
    return q, s

def dequant_matvec(x, q, s, rows, cols):
    nb = cols // 32
    out = [0.0] * rows
    for r in range(rows):
        row_off = r * cols
        s_off = r * nb
        acc = 0.0
        for b in range(nb):
            bo = row_off + b * 32
            sc = s[s_off + b]
            dot = 0.0
            for i in range(32):
                dot += q[bo + i] * x[b * 32 + i]
            acc += dot * sc
        out[r] = acc
    return out

def rmsnorm(x, w):
    n = len(x)
    ms = sum(v * v for v in x) / n
    inv = 1.0 / math.sqrt(ms + RMS_EPS)
    return [x[i] * inv * w[i] for i in range(n)]

def qknorm_rope(x, w_norm, pos, nheads, hd):
    out = [0.0] * (nheads * hd)
    half = hd // 2
    for h in range(nheads):
        v = rmsnorm(x[h*hd:(h+1)*hd], w_norm)
        for i in range(half):
            freq = 1.0 / (ROPE_THETA ** (2.0 * i / hd))
            ang = pos * freq
            c, sn = math.cos(ang), math.sin(ang)
            x0, x1 = v[i], v[i + half]
            out[h*hd + i]        = x0 * c - x1 * sn
            out[h*hd + i + half] = x0 * sn + x1 * c
    return out

def main():
    rng = random.Random(2026)
    tok_emb = array.array("f", rand_f32_list(rng, V * D, 0.15))
    rms_final = array.array("f", rand_f32_list(rng, D, 0.05, 1.0))

    layers = []
    for _ in range(L):
        lay = {
            "rms_att": array.array("f", rand_f32_list(rng, D, 0.05, 1.0)),
            "wq": quantize_q8_0(rand_f32_list(rng, D * D, 0.08), D, D),
            "wk": quantize_q8_0(rand_f32_list(rng, KV_DIM * D, 0.08), KV_DIM, D),
            "wv": quantize_q8_0(rand_f32_list(rng, KV_DIM * D, 0.08), KV_DIM, D),
            "wo": quantize_q8_0(rand_f32_list(rng, D * D, 0.08), D, D),
            "q_norm": array.array("f", rand_f32_list(rng, HD, 0.05, 1.0)),
            "k_norm": array.array("f", rand_f32_list(rng, HD, 0.05, 1.0)),
            "rms_ffn": array.array("f", rand_f32_list(rng, D, 0.05, 1.0)),
            "w1": quantize_q8_0(rand_f32_list(rng, FF * D, 0.08), FF, D),
            "w3": quantize_q8_0(rand_f32_list(rng, FF * D, 0.08), FF, D),
            "w2": quantize_q8_0(rand_f32_list(rng, D * FF, 0.08), D, FF),
        }
        layers.append(lay)

    kcache = [[[0.0] * KV_DIM for _ in range(64)] for _ in range(L)]
    vcache = [[[0.0] * KV_DIM for _ in range(64)] for _ in range(L)]
    tok = PROMPT_TOK
    ref_tokens = []
    last_logits = None
    inv_sqrt = 1.0 / math.sqrt(HD)

    for pos in range(GEN_STEPS):
        x = list(tok_emb[tok * D:(tok + 1) * D])
        for li, lay in enumerate(layers):
            xn = rmsnorm(x, lay["rms_att"])
            q = qknorm_rope(dequant_matvec(xn, *lay["wq"], D, D), lay["q_norm"], pos, NQ, HD)
            k = qknorm_rope(dequant_matvec(xn, *lay["wk"], KV_DIM, D), lay["k_norm"], pos, NKV, HD)
            v = dequant_matvec(xn, *lay["wv"], KV_DIM, D)
            kcache[li][pos] = k
            vcache[li][pos] = v
            att = [0.0] * D
            for h in range(NQ):
                kvh = h // (NQ // NKV)
                qh = q[h*HD:(h+1)*HD]
                scores = []
                for t in range(pos + 1):
                    kh = kcache[li][t][kvh*HD:(kvh+1)*HD]
                    scores.append(sum(qh[j] * kh[j] for j in range(HD)) * inv_sqrt)
                mx = max(scores)
                exps = [math.exp(sc - mx) for sc in scores]
                sm = sum(exps)
                probs = [e / sm for e in exps]
                for j in range(HD):
                    att[h*HD + j] = sum(probs[t] * vcache[li][t][kvh*HD + j] for t in range(pos + 1))
            wo_out = dequant_matvec(att, *lay["wo"], D, D)
            x = [x[i] + wo_out[i] for i in range(D)]
            xn2 = rmsnorm(x, lay["rms_ffn"])
            g = dequant_matvec(xn2, *lay["w1"], FF, D)
            u = dequant_matvec(xn2, *lay["w3"], FF, D)
            ff = [(g[i] / (1.0 + math.exp(-g[i]))) * u[i] for i in range(FF)]
            w2_out = dequant_matvec(ff, *lay["w2"], D, FF)
            x = [x[i] + w2_out[i] for i in range(D)]
        xf = rmsnorm(x, rms_final)
        logits = [sum(tok_emb[r * D + j] * xf[j] for j in range(D)) for r in range(V)]
        tok = max(range(V), key=lambda i: logits[i])
        ref_tokens.append(tok)
        last_logits = logits

    os.makedirs("data", exist_ok=True)
    buf = bytearray()
    buf += struct.pack("<16I", 0x334E5751, L, D, NQ, NKV, HD, FF, V, GEN_STEPS, PROMPT_TOK, 0, 0, 0, 0, 0, 0)
    buf += tok_emb.tobytes()
    buf += rms_final.tobytes()
    layer_offsets = []
    for lay in layers:
        layer_offsets.append(len(buf))
        buf += lay["rms_att"].tobytes()
        for name in ("wq", "wk", "wv", "wo"):
            q, s = lay[name]
            buf += q.tobytes()
            buf += s.tobytes()
        buf += lay["q_norm"].tobytes()
        buf += lay["k_norm"].tobytes()
        buf += lay["rms_ffn"].tobytes()
        for name in ("w1", "w3", "w2"):
            q, s = lay[name]
            buf += q.tobytes()
            buf += s.tobytes()
    layer_stride = layer_offsets[1] - layer_offsets[0]
    ref_offset = len(buf)
    buf += struct.pack(f"<{GEN_STEPS}i", *ref_tokens)
    buf += array.array("f", last_logits).tobytes()
    struct.pack_into("<I", buf, 40, ref_offset)
    struct.pack_into("<I", buf, 44, layer_offsets[0])
    struct.pack_into("<I", buf, 48, layer_stride)

    out_path = "data/qwen3_q8.bin"
    with open(out_path, "wb") as f:
        f.write(buf)
    print(f"Wrote {out_path} ({len(buf):,} bytes, layer0={layer_offsets[0]}, stride={layer_stride}, ref_offset={ref_offset})")
    print(f"Reference 16 greedy tokens: {ref_tokens}")

if __name__ == "__main__":
    main()
