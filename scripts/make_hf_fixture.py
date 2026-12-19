#!/usr/bin/env python3
"""Крихітні чекпойнти у форматі Hugging Face для тесту tests/hf.rs.

Еталонний прохід написано на numpy рядок у рядок за transformers 5.x:
models/bitnet/modeling_bitnet.py, models/llama/modeling_llama.py, integrations/bitnet.py
(pack_weights, BitLinear, AutoBitLinear). Запуск: python3 scripts/make_hf_fixture.py tests/fixtures
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

VOCAB, H, I, L, NH, NKV = 96, 64, 128, 2, 4, 2
HD = H // NH
TOKENS = [1, 17, 42, 5, 88, 3, 64, 9, 31, 2, 77, 50]


def pack_weights(q):
    """integrations/bitnet.py::pack_weights: 4 рядки в байт уздовж осі 0, код = w + 1."""
    out = q.shape[0]
    row_dim = (out + 3) // 4
    u = (q + 1).astype(np.uint8)
    packed = np.zeros((row_dim, q.shape[1]), dtype=np.uint8)
    for i in range(min(4, out // row_dim + 1)):
        start, end = i * row_dim, min((i + 1) * row_dim, out)
        packed[: end - start] |= u[start:end] << (2 * i)
    return packed


def save_safetensors(path, tensors):
    header, blobs, off = {}, [], 0
    for name, arr in tensors.items():
        dt = {np.float32: "F32", np.uint8: "U8"}[arr.dtype.type]
        b = np.ascontiguousarray(arr).tobytes()
        header[name] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for b in blobs:
            f.write(b)


def rms(x, w, eps):
    return w * (x / np.sqrt((x * x).mean(-1, keepdims=True) + eps))


def act_quant(x):
    # BitLinear.activation_quant / ActQuant: int8 на токен (absmax).
    s = 127.0 / np.maximum(np.abs(x).max(-1, keepdims=True), 1e-5)
    return np.clip(np.round(x * s), -128, 127), s


def rope(x, pos, theta):
    inv = 1.0 / theta ** (np.arange(0, HD, 2, dtype=np.float64) / HD)
    ang = np.outer(pos, inv)
    cos = np.concatenate([np.cos(ang)] * 2, -1)[:, None, :]
    sin = np.concatenate([np.sin(ang)] * 2, -1)[:, None, :]
    x1, x2 = x[..., : HD // 2], x[..., HD // 2 :]
    return x * cos + np.concatenate([-x2, x1], -1) * sin


def build(kind, out_dir, seed):
    """kind: bitnet (BitNetForCausalLM, AutoBitLinear, множить масштаб),
    falcon (LlamaForCausalLM + bitnet, BitLinear, ділить масштаб), llama (звичайні f32-ваги)."""
    rng = np.random.default_rng(seed)
    theta = 500000.0 if kind == "bitnet" else 10000.0
    eps = 1e-5
    t = {"model.embed_tokens.weight": rng.normal(0, 1, (VOCAB, H)).astype(np.float32)}
    W = {}  # ефективні ваги для еталону: (тернарні, масштаб) або float

    def linear(name, o, i):
        if kind == "llama":
            w = rng.normal(0, 0.1, (o, i)).astype(np.float32)
            t[name + ".weight"] = w
            W[name] = ("float", w)
            return
        q = rng.integers(-1, 2, (o, i)).astype(np.int8)
        t[name + ".weight"] = pack_weights(q)
        if kind == "bitnet":
            ws = np.float32(rng.uniform(0.02, 0.06))  # AutoBitLinear: y · weight_scale
            W[name] = ("tern", q.astype(np.float64), float(ws))
        else:
            ws = np.float32(rng.uniform(15, 40))  # BitLinear: y / weight_scale
            W[name] = ("tern", q.astype(np.float64), 1.0 / float(ws))
        t[name + ".weight_scale"] = np.array([ws], dtype=np.float32)

    for l in range(L):
        p = f"model.layers.{l}"
        t[p + ".input_layernorm.weight"] = rng.uniform(0.5, 1.5, H).astype(np.float32)
        t[p + ".post_attention_layernorm.weight"] = rng.uniform(0.5, 1.5, H).astype(np.float32)
        linear(p + ".self_attn.q_proj", NH * HD, H)
        linear(p + ".self_attn.k_proj", NKV * HD, H)
        linear(p + ".self_attn.v_proj", NKV * HD, H)
        linear(p + ".self_attn.o_proj", H, NH * HD)
        linear(p + ".mlp.gate_proj", I, H)
        linear(p + ".mlp.up_proj", I, H)
        linear(p + ".mlp.down_proj", H, I)
        if kind == "bitnet":
            t[p + ".self_attn.attn_sub_norm.weight"] = rng.uniform(0.5, 1.5, H).astype(np.float32)
            t[p + ".mlp.ffn_sub_norm.weight"] = rng.uniform(0.5, 1.5, I).astype(np.float32)
    t["model.norm.weight"] = rng.uniform(0.5, 1.5, H).astype(np.float32)
    t["lm_head.weight"] = rng.normal(0, 0.1, (VOCAB, H)).astype(np.float32)

    def lin(name, x):
        w = W[name]
        if w[0] == "float":
            return x @ w[1].T.astype(np.float64)
        xq, s = act_quant(x)
        return (xq @ w[1].T) / s * w[2]

    # еталонний прохід (float64)
    x = t["model.embed_tokens.weight"][TOKENS].astype(np.float64)
    T = len(TOKENS)
    pos = np.arange(T)
    act = (lambda v: np.maximum(v, 0) ** 2) if kind == "bitnet" else (lambda v: v / (1 + np.exp(-v)))
    for l in range(L):
        p = f"model.layers.{l}"
        h = rms(x, t[p + ".input_layernorm.weight"], eps)
        q = lin(p + ".self_attn.q_proj", h).reshape(T, NH, HD)
        k = lin(p + ".self_attn.k_proj", h).reshape(T, NKV, HD)
        v = lin(p + ".self_attn.v_proj", h).reshape(T, NKV, HD)
        q, k = rope(q, pos, theta), rope(k, pos, theta)
        k = np.repeat(k, NH // NKV, axis=1)
        v = np.repeat(v, NH // NKV, axis=1)
        sc = np.einsum("thd,shd->hts", q, k) / np.sqrt(HD)
        sc = np.where(np.tril(np.ones((T, T)))[None] > 0, sc, -np.inf)
        sc = np.exp(sc - sc.max(-1, keepdims=True))
        sc /= sc.sum(-1, keepdims=True)
        a = np.einsum("hts,shd->thd", sc, v).reshape(T, H)
        if kind == "bitnet":
            a = rms(a, t[p + ".self_attn.attn_sub_norm.weight"], eps)
        x = x + lin(p + ".self_attn.o_proj", a)
        h = rms(x, t[p + ".post_attention_layernorm.weight"], eps)
        m = act(lin(p + ".mlp.gate_proj", h)) * lin(p + ".mlp.up_proj", h)
        if kind == "bitnet":
            m = rms(m, t[p + ".mlp.ffn_sub_norm.weight"], eps)
        x = x + lin(p + ".mlp.down_proj", m)
    logits = rms(x, t["model.norm.weight"], eps) @ t["lm_head.weight"].T

    out = Path(out_dir) / f"hf-{kind}"
    out.mkdir(parents=True, exist_ok=True)
    # Ваги в двох файлах, як у великих моделей (model-0000X-of-00002.safetensors).
    names = sorted(t)
    save_safetensors(out / "model-00001-of-00002.safetensors", {n: t[n] for n in names[: len(names) // 2]})
    save_safetensors(out / "model-00002-of-00002.safetensors", {n: t[n] for n in names[len(names) // 2 :]})
    cfg = {
        "architectures": ["BitNetForCausalLM" if kind == "bitnet" else "LlamaForCausalLM"],
        "model_type": "bitnet" if kind == "bitnet" else "llama",
        "vocab_size": VOCAB, "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "rms_norm_eps": eps,
        "rope_theta": theta, "hidden_act": "relu2" if kind == "bitnet" else "silu",
        "max_position_embeddings": 128, "tie_word_embeddings": False,
        "bos_token_id": 1, "eos_token_id": 2,
    }
    if kind == "bitnet":
        cfg["quantization_config"] = {"quant_method": "bitnet", "linear_class": "autobitlinear",
                                      "quantization_mode": "offline"}
    elif kind == "falcon":
        cfg["quantization_config"] = {"quant_method": "bitnet"}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    (out / "expected.json").write_text(json.dumps({"tokens": TOKENS, "logits": logits.round(6).tolist()}))


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures"
    for n, kind in enumerate(["bitnet", "falcon", "llama"]):
        build(kind, d, 100 + n)
    print("готово:", d)
