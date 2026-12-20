#!/usr/bin/env python3
"""Повнорозмірні моделі з випадковими вагами для замірів швидкості (examples/hf_bench.rs).

Геометрія і формат файлів як у справжніх моделей з Hugging Face, але ваги випадкові, тож
текст вони не пишуть. Для швидкості це не важливо: читається й множиться стільки ж байтів.

    python3 scripts/make_bench_model.py bitnet2b /tmp/bench/bitnet2b
    python3 scripts/make_bench_model.py falcon7b /tmp/bench/falcon7b
    python3 scripts/make_bench_model.py falcon1b /tmp/bench/falcon7b/draft   # draft-модель
    python3 scripts/make_bench_model.py qwen1.5b /tmp/bench/qwen1.5b   # bf16, для --hf-quant int8/int4
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np

GEOMETRY = {
    # microsoft/bitnet-b1.58-2B-4T-bf16 (packed-варіант має ту саму геометрію)
    "bitnet2b": dict(kind="bitnet", vocab=128256, h=2560, i=6912, l=30, nh=20, nkv=5, hd=128, tied=True),
    # tiiuae/Falcon3-7B-Instruct-1.58bit
    "falcon7b": dict(kind="falcon", vocab=131072, h=3072, i=23040, l=28, nh=12, nkv=4, hd=256, tied=False),
    # tiiuae/Falcon3-3B-Instruct-1.58bit (draft-модель для 7B; той самий токенізатор)
    "falcon3b": dict(kind="falcon", vocab=131072, h=3072, i=9216, l=22, nh=12, nkv=4, hd=256, tied=False),
    # tiiuae/Falcon3-1B-Instruct-1.58bit (draft-модель для 7B)
    "falcon1b": dict(kind="falcon", vocab=131072, h=2048, i=8192, l=18, nh=8, nkv=4, hd=256, tied=False),
    # Qwen/Qwen2.5-1.5B-Instruct (bf16)
    "qwen1.5b": dict(kind="qwen", vocab=151936, h=1536, i=8960, l=28, nh=12, nkv=2, hd=128, tied=True),
}


def bf16(a):
    return (np.asarray(a, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


def main():
    name, out = sys.argv[1], Path(sys.argv[2])
    g = GEOMETRY[name]
    kind, V, H, I, L, NH, NKV, HD = (g[k] for k in ("kind", "vocab", "h", "i", "l", "nh", "nkv", "hd"))
    rng = np.random.default_rng(1)
    specs = []  # (ім'я, dtype, форма, генератор)

    def tern(o, i):
        # pack_weights: 4 рядки в байт уздовж осі 0
        def gen():
            u = rng.integers(0, 3, (o, i), dtype=np.uint8)
            r = o // 4
            return u[:r] | (u[r : 2 * r] << 2) | (u[2 * r : 3 * r] << 4) | (u[3 * r :] << 6)
        return gen

    def normal(shape, std):
        def gen():
            rows = [bf16(rng.standard_normal((min(8192, shape[0] - s),) + tuple(shape[1:]), dtype=np.float32) * std)
                    for s in range(0, shape[0], 8192)]
            return np.concatenate(rows)
        return gen

    def lin(n, o, i):
        if kind == "qwen":
            specs.append((n + ".weight", "BF16", [o, i], normal([o, i], 0.02)))
            if n.endswith(("q_proj", "k_proj", "v_proj")):
                specs.append((n + ".bias", "BF16", [o], normal([o], 0.02)))
        else:
            specs.append((n + ".weight", "U8", [o // 4, i], tern(o, i)))
            ws = 0.04 if kind == "bitnet" else 25.0
            specs.append((n + ".weight_scale", "BF16", [1], lambda ws=ws: bf16([ws])))

    ones = lambda n: (lambda: bf16(np.ones(n)))
    specs.append(("model.embed_tokens.weight", "BF16", [V, H], normal([V, H], 1.0)))
    for li in range(L):
        p = f"model.layers.{li}"
        specs.append((p + ".input_layernorm.weight", "BF16", [H], ones(H)))
        specs.append((p + ".post_attention_layernorm.weight", "BF16", [H], ones(H)))
        lin(p + ".self_attn.q_proj", NH * HD, H)
        lin(p + ".self_attn.k_proj", NKV * HD, H)
        lin(p + ".self_attn.v_proj", NKV * HD, H)
        lin(p + ".self_attn.o_proj", H, NH * HD)
        lin(p + ".mlp.gate_proj", I, H)
        lin(p + ".mlp.up_proj", I, H)
        lin(p + ".mlp.down_proj", H, I)
        if kind == "bitnet":
            specs.append((p + ".self_attn.attn_sub_norm.weight", "BF16", [H], ones(H)))
            specs.append((p + ".mlp.ffn_sub_norm.weight", "BF16", [I], ones(I)))
    specs.append(("model.norm.weight", "BF16", [H], ones(H)))
    if not g["tied"]:
        specs.append(("lm_head.weight", "BF16", [V, H], normal([V, H], 0.02)))

    out.mkdir(parents=True, exist_ok=True)
    header, off = {}, 0
    for n, dt, shape, _ in specs:
        size = int(np.prod(shape)) * (1 if dt == "U8" else 2)
        header[n] = {"dtype": dt, "shape": shape, "data_offsets": [off, off + size]}
        off += size
    h = json.dumps(header).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    with open(out / "model.safetensors", "wb") as f:
        f.write(struct.pack("<Q", len(h)))
        f.write(h)
        for n, dt, shape, gen in specs:
            a = gen()
            assert a.nbytes == header[n]["data_offsets"][1] - header[n]["data_offsets"][0], n
            f.write(np.ascontiguousarray(a).tobytes())

    arch = {"bitnet": "BitNetForCausalLM", "falcon": "LlamaForCausalLM", "qwen": "Qwen2ForCausalLM"}[kind]
    cfg = {
        "architectures": [arch], "model_type": {"bitnet": "bitnet", "falcon": "llama", "qwen": "qwen2"}[kind],
        "vocab_size": V, "hidden_size": H, "intermediate_size": I, "num_hidden_layers": L,
        "num_attention_heads": NH, "num_key_value_heads": NKV, "head_dim": HD, "rms_norm_eps": 1e-5,
        "rope_theta": 500000.0 if kind == "bitnet" else 1000042.0 if kind == "falcon" else 1000000.0,
        "hidden_act": "relu2" if kind == "bitnet" else "silu",
        "max_position_embeddings": 4096, "tie_word_embeddings": g["tied"],
        "bos_token_id": 1, "eos_token_id": 2, "torch_dtype": "bfloat16",
    }
    if kind == "bitnet":
        cfg["quantization_config"] = {"quant_method": "bitnet", "linear_class": "autobitlinear",
                                      "quantization_mode": "offline"}
    elif kind == "falcon":
        cfg["quantization_config"] = {"quant_method": "bitnet", "linear_class": "bitlinear",
                                      "quantization_mode": "offline"}
    (out / "config.json").write_text(json.dumps(cfg, indent=1))
    print(f"{out}: {off / 1e9:.2f} ГБ")


if __name__ == "__main__":
    main()
