#!/usr/bin/env python3
"""Крихітні моделі Qwen2/Qwen3/Gemma/Gemma2/Gemma3/Mistral/Llama 3 з випадковими вагами,
створені самим transformers, і їхні логіти — еталон для tests/hf_families.rs.

Потрібні torch і transformers (перевірено з transformers 5.x):
    python3 scripts/make_hf_fixtures_tf.py tests/fixtures
"""
import json
import sys
from pathlib import Path

import torch
import transformers as tf

TOKENS = [1, 17, 42, 5, 88, 3, 64, 9, 31, 2, 77, 50, 11, 90]
COMMON = dict(vocab_size=96, hidden_size=64, intermediate_size=128, num_hidden_layers=3,
              num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128)


def make(kind):
    torch.manual_seed(0)
    if kind == "qwen2":
        cfg = tf.Qwen2Config(**COMMON, rope_theta=1e6, tie_word_embeddings=False)
        m = tf.Qwen2ForCausalLM(cfg)
    elif kind == "qwen3":
        cfg = tf.Qwen3Config(**COMMON, head_dim=32, rope_theta=1e6, tie_word_embeddings=True)
        m = tf.Qwen3ForCausalLM(cfg)
    elif kind == "gemma":
        cfg = tf.GemmaConfig(**COMMON, head_dim=16)
        m = tf.GemmaForCausalLM(cfg)
    elif kind == "gemma2":
        cfg = tf.Gemma2Config(**COMMON, head_dim=32, query_pre_attn_scalar=24, sliding_window=5,
                              attn_logit_softcapping=2.0, final_logit_softcapping=3.0)
        m = tf.Gemma2ForCausalLM(cfg)
    elif kind == "gemma3":
        cfg = tf.Gemma3TextConfig(**COMMON, head_dim=32, query_pre_attn_scalar=32, sliding_window=4,
                                  layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                                  rope_scaling={"rope_type": "linear", "factor": 8.0})
        m = tf.Gemma3ForCausalLM(cfg)
    elif kind == "gemma3mm":
        text = tf.Gemma3TextConfig(**COMMON, head_dim=32, sliding_window=4,
                                   layer_types=["sliding_attention", "full_attention", "sliding_attention"],
                                   rope_scaling={"rope_type": "linear", "factor": 8.0})
        vision = tf.SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                       num_attention_heads=2, image_size=32, patch_size=8)
        cfg = tf.Gemma3Config(text_config=text.to_dict(), vision_config=vision.to_dict(),
                              mm_tokens_per_image=4, image_token_index=95, boi_token_index=93, eoi_token_index=94)
        m = tf.Gemma3ForConditionalGeneration(cfg)
    elif kind == "mistral":
        cfg = tf.MistralConfig(**COMMON, sliding_window=6)
        m = tf.MistralForCausalLM(cfg)
    elif kind == "llama3":
        cfg = tf.LlamaConfig(**COMMON, rope_theta=500000.0,
                             rope_scaling={"rope_type": "llama3", "factor": 8.0, "low_freq_factor": 1.0,
                                           "high_freq_factor": 4.0, "original_max_position_embeddings": 32})
        m = tf.LlamaForCausalLM(cfg)
    else:
        raise SystemExit(kind)
    # Ненульові ваги норм, щоб перевірити (1 + w) у Gemma.
    with torch.no_grad():
        for n, p in m.named_parameters():
            if "norm" in n:
                p.add_(0.3 * torch.randn_like(p))
    return m.float().eval()


def image_case(m):
    """Зображення всередині тексту: вхід, вектори проєктора й логіти (src/vision.rs)."""
    torch.manual_seed(1)
    pixels = torch.rand(1, 3, 32, 32) * 2 - 1
    ids = [2, 17, 42, 93, 95, 95, 95, 95, 94, 5, 88, 3]
    with torch.no_grad():
        features = m.get_image_features(pixels).pooler_output[0]
        logits = m(input_ids=torch.tensor([ids]), pixel_values=pixels,
                   token_type_ids=torch.tensor([[int(t == 95) for t in ids]])).logits[0]
    return {"tokens": ids, "pixels": [round(float(v), 6) for v in pixels[0].permute(1, 2, 0).flatten()],
            "features": [[round(float(v), 6) for v in r] for r in features],
            "logits": [[round(float(v), 6) for v in r] for r in logits]}


def main(out):
    for kind in ["qwen2", "qwen3", "gemma", "gemma2", "gemma3", "gemma3mm", "mistral", "llama3"]:
        m = make(kind)
        d = Path(out) / f"hf-{kind}"
        d.mkdir(parents=True, exist_ok=True)
        m.config._attn_implementation = "eager"
        m.save_pretrained(d, safe_serialization=True)
        with torch.no_grad():
            ids = torch.tensor([TOKENS])
            logits = m(input_ids=ids).logits[0]
        (d / "expected.json").write_text(json.dumps(
            {"tokens": TOKENS, "logits": [[round(float(v), 6) for v in r] for r in logits]}))
        if kind == "gemma3mm":
            (d / "image.json").write_text(json.dumps(image_case(m)))
        print(kind, "ok", sorted(p.name for p in d.iterdir()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures")
