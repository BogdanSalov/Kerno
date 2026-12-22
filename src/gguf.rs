//! GGUF v2/v3 header and tokenizer. Tensor payloads remain in a read-only mapping.

use std::{collections::HashMap, fs::File, path::Path, sync::Arc};

use anyhow::{bail, ensure, Context, Result};
use memmap2::Mmap;
use serde_json::{json, Map, Value};

use crate::quant::GgufQuant;

pub(crate) fn is_path(path: &Path) -> bool {
    path.extension().and_then(|s| s.to_str()).is_some_and(|s| s.eq_ignore_ascii_case("gguf"))
}

#[derive(Clone, Copy)]
pub(crate) enum Encoding {
    F32,
    F16,
    Bf16,
    Quant(GgufQuant),
}

impl Encoding {
    fn parse(id: u32) -> Result<Self> {
        Ok(match id {
            0 => Self::F32,
            1 => Self::F16,
            2 => Self::Quant(GgufQuant::Q4_0),
            8 => Self::Quant(GgufQuant::Q8_0),
            12 => Self::Quant(GgufQuant::Q4K),
            13 => Self::Quant(GgufQuant::Q5K),
            14 => Self::Quant(GgufQuant::Q6K),
            30 => Self::Bf16,
            _ => bail!("GGUF: непідтримуваний тип тензора GGML {id}"),
        })
    }

    fn layout(self) -> (usize, usize) {
        match self {
            Self::F32 => (1, 4),
            Self::F16 | Self::Bf16 => (1, 2),
            Self::Quant(q) => q.layout(),
        }
    }
}

pub(crate) struct Tensor {
    pub shape: Vec<usize>,
    pub encoding: Encoding,
    pub offset: usize,
    pub len: usize,
}

pub(crate) struct Gguf {
    pub map: Arc<Mmap>,
    pub metadata: Map<String, Value>,
    pub tensors: HashMap<String, Tensor>,
}

struct Header<'a>(&'a [u8]);

impl<'a> Header<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let (value, tail) = self.0.split_at_checked(n).context("обрізаний GGUF-заголовок")?;
        self.0 = tail;
        Ok(value)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        Ok(self.take(N)?.try_into().unwrap())
    }

    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array()?))
    }

    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array()?))
    }

    fn size(&mut self) -> Result<usize> {
        Ok(usize::try_from(self.u64()?)?)
    }

    fn string(&mut self) -> Result<&'a str> {
        let len = self.size()?;
        Ok(std::str::from_utf8(self.take(len)?)?)
    }

    fn value(&mut self, kind: u32) -> Result<Value> {
        Ok(match kind {
            0 => json!(u8::from_le_bytes(self.array()?)),
            1 => json!(i8::from_le_bytes(self.array()?)),
            2 => json!(u16::from_le_bytes(self.array()?)),
            3 => json!(i16::from_le_bytes(self.array()?)),
            4 => json!(self.u32()?),
            5 => json!(i32::from_le_bytes(self.array()?)),
            6 => json!(f32::from_le_bytes(self.array()?)),
            7 => json!(self.take(1)?[0] != 0),
            8 => json!(self.string()?),
            9 => {
                let elem = self.u32()?;
                let len = self.size()?;
                ensure!(elem != 9 && len <= self.0.len() && len <= 2_000_000, "некоректний масив GGUF");
                Value::Array((0..len).map(|_| self.value(elem)).collect::<Result<_>>()?)
            }
            10 => json!(self.u64()?),
            11 => json!(i64::from_le_bytes(self.array()?)),
            12 => json!(f64::from_le_bytes(self.array()?)),
            _ => bail!("GGUF: невідомий тип метаданих {kind}"),
        })
    }
}

impl Gguf {
    pub fn open(path: &Path) -> Result<Self> {
        let file = File::open(path).with_context(|| format!("GGUF {}", path.display()))?;
        ensure!(file.metadata()?.is_file(), "GGUF має бути звичайним файлом");
        // SAFETY: the file is mapped read-only. As with safetensors, the caller must
        // keep the model file unchanged while the engine holds its mapping.
        let map = Arc::new(unsafe { Mmap::map(&file)? });
        let mut header = Header(&map);
        ensure!(header.take(4)? == b"GGUF", "некоректна сигнатура GGUF");
        let version = header.u32()?;
        ensure!(matches!(version, 2 | 3), "підтримуються GGUF v2/v3 little-endian, отримано {version}");
        let count = header.size()?;
        let kv = header.size()?;
        ensure!(count <= 100_000 && kv <= 100_000, "завеликий GGUF-заголовок");
        let mut metadata = Map::new();
        for _ in 0..kv {
            let key = header.string()?;
            let kind = header.u32()?;
            ensure!(metadata.insert(key.into(), header.value(kind)?).is_none(), "повторний ключ GGUF {key}");
        }
        ensure!(metadata.get("split.count").and_then(Value::as_u64).unwrap_or(1) < 2,
            "GGUF з кількох файлів поки не підтримується");
        let alignment = match metadata.get("general.alignment") {
            Some(value) => usize::try_from(value.as_u64().context("некоректний general.alignment")?)?,
            None => 32,
        };
        ensure!(alignment >= 4 && alignment.is_power_of_two(), "некоректне вирівнювання GGUF");
        let mut tensors = HashMap::new();
        for _ in 0..count {
            let name = header.string()?;
            let rank = header.u32()?;
            ensure!((1..=4).contains(&rank), "{name}: некоректний ранг GGUF");
            let mut shape = (0..rank).map(|_| header.size()).collect::<Result<Vec<_>>>()?;
            let encoding = Encoding::parse(header.u32()?).with_context(|| name.to_owned())?;
            let offset = header.size()?;
            let (block, bytes) = encoding.layout();
            ensure!(offset % alignment == 0 && shape[0] % block == 0, "{name}: некоректне вирівнювання тензора GGUF");
            let len = shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d))
                .filter(|&n| n > 0).and_then(|n| (n / block).checked_mul(bytes))
                .with_context(|| format!("{name}: некоректний розмір GGUF"))?;
            shape.reverse();
            ensure!(tensors.insert(name.into(), Tensor { shape, encoding, offset, len }).is_none(),
                "повторний тензор GGUF {name}");
        }
        let start = (map.len() - header.0.len()).checked_next_multiple_of(alignment)
            .context("некоректний зсув даних GGUF")?;
        let mut ranges = Vec::with_capacity(tensors.len());
        for (name, tensor) in &mut tensors {
            tensor.offset = start.checked_add(tensor.offset).context("некоректний зсув тензора GGUF")?;
            let end = tensor.offset.checked_add(tensor.len).filter(|&end| end <= map.len())
                .with_context(|| format!("{name}: дані тензора виходять за межі файлу GGUF"))?;
            ranges.push((tensor.offset, end));
        }
        ranges.sort_unstable();
        ensure!(ranges.windows(2).all(|r| r[0].1 <= r[1].0), "тензори GGUF перекриваються");
        Ok(Self { metadata, tensors, map })
    }
}

pub(crate) fn tokenizer(meta: &Map<String, Value>) -> Result<tokenizers::Tokenizer> {
    let tokens = meta.get("tokenizer.ggml.tokens").and_then(Value::as_array)
        .context("GGUF: немає вбудованого словника")?;
    let model = meta.get("tokenizer.ggml.model").and_then(Value::as_str).unwrap_or_default();
    let types = meta.get("tokenizer.ggml.token_type").and_then(Value::as_array);
    let id = |key: &str| meta.get(key).and_then(Value::as_u64).and_then(|n| usize::try_from(n).ok());
    let special_ids = ["tokenizer.ggml.bos_token_id", "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.eot_token_id", "tokenizer.ggml.eom_token_id"].map(id);
    let mut vocab = HashMap::with_capacity(tokens.len());
    let mut added = Vec::new();
    let mut pieces = Vec::with_capacity(tokens.len());
    for (i, value) in tokens.iter().enumerate() {
        let token = value.as_str().context("некоректний токен GGUF")?;
        let ty = types.and_then(|a| a.get(i)).and_then(Value::as_i64);
        // llama.cpp can pad vocabularies with duplicate UNUSED tokens. Keep their IDs distinct.
        let placeholder;
        let piece = if vocab.contains_key(token) && ty == Some(5) {
            placeholder = format!("<|kerno_unused_{i}|>");
            placeholder.as_str()
        } else if ty == Some(4) && model == "llama" && token.contains('▁') {
            // Старі конвертації Gemma 3 записують пробіли в user-defined токенах як ▁,
            // а додані токени порівнюються з текстом до заміни пробілів.
            placeholder = token.replace('▁', " ");
            placeholder.as_str()
        } else {
            token
        };
        ensure!(vocab.insert(piece.to_owned(), i).is_none(), "GGUF: повторний токен {piece:?}");
        pieces.push(piece.to_owned());
        let special = matches!(ty, Some(2 | 3 | 5))
            || special_ids.contains(&Some(i));
        if special || ty == Some(4) {
            added.push(json!({"id":i, "content":piece, "special":special, "normalized":false,
                "single_word":false, "lstrip":false, "rstrip":false}));
        }
    }
    let (merges, pre, dec, unk, fallback) = match model {
        "gpt2" => {
            let merges = meta.get("tokenizer.ggml.merges").and_then(Value::as_array)
                .context("GGUF: немає BPE merges")?;
            let merges = merges.iter().map(|m| {
                let (a, b) = m.as_str().and_then(|s| s.split_once(' ')).context("некоректний BPE merge")?;
                Ok(json!([a, b]))
            }).collect::<Result<Vec<_>>>()?;
            let pre = meta.get("tokenizer.ggml.pre").and_then(Value::as_str).unwrap_or("gpt-2");
            let split = match pre {
                "gpt-2" => None,
                "llama-bpe" => Some(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
                "qwen2" => Some(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"),
                _ => bail!("GGUF: BPE pre-tokenizer {pre:?} потребує tokenizer.json"),
            };
            let byte = json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":split.is_none()});
            let pre = match split {
                Some(regex) => json!({"type":"Sequence","pretokenizers":[
                    {"type":"Split","pattern":{"Regex":regex},"behavior":"Isolated","invert":false}, byte]}),
                None => byte,
            };
            (merges, pre, json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":true,"use_regex":false}), None, false)
        }
        "llama" => {
            let scores = meta.get("tokenizer.ggml.scores").and_then(Value::as_array)
                .filter(|s| s.len() == tokens.len()).context("GGUF: немає оцінок SentencePiece")?;
            let normal = |i: usize| types.and_then(|a| a.get(i)).and_then(Value::as_i64).unwrap_or(1) == 1;
            let mut merges = Vec::new();
            for (i, piece) in pieces.iter().enumerate().filter(|(i, _)| normal(*i)) {
                for (at, _) in piece.char_indices().skip(1) {
                    let (left, right) = piece.split_at(at);
                    if let (Some(&a), Some(&b)) = (vocab.get(left), vocab.get(right)) {
                        if normal(a) && normal(b) {
                            merges.push((i, a, b));
                        }
                    }
                }
            }
            let score = |i: usize| scores[i].as_f64().unwrap_or(f64::NEG_INFINITY);
            merges.sort_unstable_by(|&(i, a, b), &(j, c, d)|
                score(j).total_cmp(&score(i)).then_with(|| (i, a, b).cmp(&(j, c, d))));
            let add_space = meta.get("tokenizer.ggml.add_space_prefix").and_then(Value::as_bool).unwrap_or(true);
            let mut dec = vec![json!({"type":"Replace","pattern":{"String":"▁"},"content":" "}),
                json!({"type":"ByteFallback"}), json!({"type":"Fuse"})];
            if add_space {
                dec.push(json!({"type":"Strip","content":" ","start":1,"stop":0}));
            }
            let unk = id("tokenizer.ggml.unknown_token_id").and_then(|i| pieces.get(i)).cloned();
            (merges.into_iter().map(|(_, a, b)| json!([pieces[a], pieces[b]])).collect(),
                json!({"type":"Metaspace","replacement":"▁","prepend_scheme":if add_space {"first"} else {"never"},"split":false}),
                json!({"type":"Sequence","decoders":dec}), unk, true)
        }
        _ => bail!("GGUF: tokenizer.ggml.model {model:?} потребує tokenizer.json"),
    };
    let value = json!({
        "version":"1.0","added_tokens":added,"pre_tokenizer":pre,"decoder":dec,
        "model":{"type":"BPE","vocab":vocab,"merges":merges,"unk_token":unk,
            "byte_fallback":fallback,"ignore_merges":model == "gpt2" && meta.get("tokenizer.ggml.pre").and_then(Value::as_str) == Some("llama-bpe")}
    });
    tokenizers::Tokenizer::from_bytes(serde_json::to_vec(&value)?).map_err(|e| anyhow::anyhow!("токенізатор GGUF: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::{HfModel, HfTokenizer, ScaleMode};
    use safetensors::SafeTensors;
    use std::io::Write;

    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }

    /// Назва й дані тензора так, як їх записує конвертер llama.cpp для Gemma 3.
    fn gemma_field(field: &str) -> &str {
        match field {
            "post_attention_layernorm.weight" => "post_attention_norm",
            "pre_feedforward_layernorm.weight" => "ffn_norm",
            "post_feedforward_layernorm.weight" => "post_ffw_norm",
            "self_attn.q_norm.weight" => "attn_q_norm",
            "self_attn.k_norm.weight" => "attn_k_norm",
            _ => "",
        }
    }

    fn fixture(path: &Path, source: &Path, q8: bool, metadata: &[(&str, Value)]) {
        let gemma = metadata[0].1 == "gemma3";
        let mut matrices = Vec::new();
        for entry in std::fs::read_dir(source).unwrap().flatten() {
            if entry.path().extension().is_none_or(|ext| ext != "safetensors") {
                continue;
            }
            let bytes = std::fs::read(entry.path()).unwrap();
            for (name, tensor) in SafeTensors::deserialize(&bytes).unwrap().tensors() {
                let mut data = tensor.data().to_vec();
                let name = match name.as_str() {
                    "model.embed_tokens.weight" => "token_embd.weight".into(),
                    "model.norm.weight" => "output_norm.weight".into(),
                    "lm_head.weight" => "output.weight".into(),
                    _ => {
                        let (layer, field) = name.strip_prefix("model.layers.").unwrap().split_once('.').unwrap();
                        let stem = match field {
                            _ if gemma && !gemma_field(field).is_empty() => gemma_field(field),
                            "input_layernorm.weight" => "attn_norm",
                            "post_attention_layernorm.weight" => "ffn_norm",
                            "self_attn.q_proj.weight" => "attn_q",
                            "self_attn.k_proj.weight" => "attn_k",
                            "self_attn.v_proj.weight" => "attn_v",
                            "self_attn.o_proj.weight" => "attn_output",
                            "mlp.gate_proj.weight" => "ffn_gate",
                            "mlp.up_proj.weight" => "ffn_up",
                            "mlp.down_proj.weight" => "ffn_down",
                            _ => panic!("{field}"),
                        };
                        format!("blk.{layer}.{stem}.weight")
                    }
                };
                if gemma && name.ends_with("norm.weight") {
                    for v in data.chunks_exact_mut(4) {
                        let one_plus = f32::from_le_bytes(v.try_into().unwrap()) + 1.0;
                        v.copy_from_slice(&one_plus.to_le_bytes());
                    }
                }
                if !gemma && (name.ends_with(".attn_q.weight") || name.ends_with(".attn_k.weight")) {
                    let row = tensor.shape()[1] * 4;
                    for (head, input) in data.chunks_exact_mut(16 * row).zip(tensor.data().chunks_exact(16 * row)) {
                        for r in 0..16 {
                            let from = (r / 2 + r % 2 * 8) * row;
                            head[r * row..(r + 1) * row].copy_from_slice(&input[from..from + row]);
                        }
                    }
                }
                let kind = if q8 && tensor.shape().len() == 2 {
                    let mut quant = Vec::new();
                    for block in data.chunks_exact(32 * 4) {
                        let vals: Vec<_> = block.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect();
                        let scale = vals.iter().map(|v| v.abs()).fold(0.0, f32::max) / 127.0;
                        quant.extend(half::f16::from_f32(scale).to_bits().to_le_bytes());
                        quant.extend(vals.iter().map(|v| (v / scale).round() as i8 as u8));
                    }
                    data = quant;
                    8u32
                } else {
                    0u32
                };
                matrices.push((name, tensor.shape().to_vec(), kind, data));
            }
        }
        let mut header = b"GGUF".to_vec();
        header.extend(3u32.to_le_bytes());
        header.extend((matrices.len() as u64).to_le_bytes());
        header.extend((metadata.len() as u64).to_le_bytes());
        for (key, value) in metadata {
            string(&mut header, key);
            match *value {
                Value::String(ref s) => {
                    header.extend(8u32.to_le_bytes());
                    string(&mut header, s);
                }
                Value::Array(ref values) => {
                    header.extend(9u32.to_le_bytes());
                    let kind = if values.iter().all(Value::is_i64) {
                        5u32
                    } else if values.iter().all(Value::is_f64) {
                        6
                    } else {
                        8
                    };
                    header.extend(kind.to_le_bytes());
                    header.extend((values.len() as u64).to_le_bytes());
                    for value in values {
                        match kind {
                            5 => header.extend((value.as_i64().unwrap() as i32).to_le_bytes()),
                            6 => header.extend((value.as_f64().unwrap() as f32).to_le_bytes()),
                            _ => string(&mut header, value.as_str().unwrap()),
                        }
                    }
                }
                Value::Bool(b) => {
                    header.extend(7u32.to_le_bytes());
                    header.push(b as u8);
                }
                _ if value.is_u64() => {
                    header.extend(4u32.to_le_bytes());
                    header.extend((value.as_u64().unwrap() as u32).to_le_bytes());
                }
                _ => {
                    header.extend(6u32.to_le_bytes());
                    header.extend((value.as_f64().unwrap() as f32).to_le_bytes());
                }
            }
        }
        let mut tensors = Vec::new();
        for (name, shape, kind, data) in matrices {
            tensors.resize(tensors.len().next_multiple_of(32), 0);
            string(&mut header, &name);
            header.extend((shape.len() as u32).to_le_bytes());
            for dim in shape.into_iter().rev() {
                header.extend((dim as u64).to_le_bytes());
            }
            header.extend(kind.to_le_bytes());
            header.extend((tensors.len() as u64).to_le_bytes());
            tensors.extend(data);
        }
        header.resize(header.len().next_multiple_of(32), 0);
        let mut file = std::fs::File::create(path).unwrap();
        file.write_all(&header).unwrap();
        file.write_all(&tensors).unwrap();
    }

    #[test]
    fn mapped_gguf_runs_with_embedded_tokenizer_and_matches_safetensors_logits() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf-llama");
        let dir = tempfile::tempdir().unwrap();
        let baseline = HfModel::load(&source, ScaleMode::Auto).unwrap();
        let metadata = [
            ("general.architecture", json!("llama")),
            ("llama.embedding_length", json!(64)),
            ("llama.attention.head_count", json!(4)),
            ("llama.attention.head_count_kv", json!(2)),
            ("llama.block_count", json!(2)),
            ("llama.feed_forward_length", json!(128)),
            ("llama.context_length", json!(128)),
            ("llama.attention.layer_norm_rms_epsilon", json!(1e-5)),
            ("tokenizer.ggml.model", json!("gpt2")),
            ("tokenizer.ggml.pre", json!("llama-bpe")),
            ("tokenizer.ggml.tokens", json!((33u8..=126).map(|c| (c as char).to_string()).chain(["Ġ".into(), "</s>".into()]).collect::<Vec<_>>())),
            ("tokenizer.ggml.merges", json!(Vec::<String>::new())),
            ("tokenizer.ggml.eos_token_id", json!(95)),
            ("tokenizer.chat_template", json!("{% for message in messages %}{{ message.content }}{% endfor %}")),
        ];
        // Q8: похибка ваг і активацій, округлених до int8.
        for (q8, tolerance) in [(false, 1e-5), (true, 0.05)] {
            let path = dir.path().join("tiny.gguf");
            fixture(&path, &source, q8, &metadata);
            let gguf = Gguf::open(&path).unwrap();
            let model = HfModel::load(&path, ScaleMode::Auto).unwrap();
            assert!(model.lm_head.is_mapped());
            assert!(model.layers.iter().all(|l| l.q.lin.is_mapped()));
            assert_eq!(crate::models::scan(Some(dir.path()))[1].name, "tiny.gguf");
            let tok = HfTokenizer::load(&path, &model.cfg).unwrap();
            let text = tok.render(&[("user".into(), "Hello GGUF!".into())]).unwrap();
            let tokens = tok.encode(&text).unwrap();
            assert_eq!(tok.decode(&tokens), "Hello GGUF!");
            assert_eq!(tok.stop, vec![95]);

            let expected = baseline.logits_all(&tokens);
            let actual = model.logits_all(&tokens);
            let max = actual.iter().flatten().zip(expected.iter().flatten())
                .map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(max < tolerance, "Q8 {q8}: {max}");
            let mut state = model.new_state();
            let batch = model.feed(&mut state, &tokens);
            assert!(batch.iter().zip(actual.last().unwrap()).all(|(a, b)| (a - b).abs() < 1e-3));
            drop(model);
            drop(gguf);
            let file = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
            file.set_len(file.metadata().unwrap().len() - 1).unwrap();
            assert!(Gguf::open(&path).is_err());
        }
    }

    #[test]
    fn gemma3_gguf_matches_safetensors_logits() {
        let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf-gemma3");
        let dir = tempfile::tempdir().unwrap();
        let baseline = HfModel::load(&source, ScaleMode::Auto).unwrap();
        let (tokens, scores, types) = gemma_vocab();
        let metadata = [
            ("general.architecture", json!("gemma3")),
            ("gemma3.embedding_length", json!(64)),
            ("gemma3.attention.head_count", json!(4)),
            ("gemma3.attention.head_count_kv", json!(2)),
            ("gemma3.attention.key_length", json!(32)),
            ("gemma3.attention.value_length", json!(32)),
            // Вікно 4 з глобальним останнім шаром, як у layer_types фікстури.
            ("gemma3.attention.sliding_window", json!(4)),
            ("gemma3.attention.sliding_window_pattern", json!(3)),
            ("gemma3.block_count", json!(3)),
            ("gemma3.feed_forward_length", json!(128)),
            ("gemma3.context_length", json!(128)),
            ("gemma3.attention.layer_norm_rms_epsilon", json!(1e-6)),
            ("gemma3.rope.freq_base", json!(1e6)),
            ("gemma3.rope.scaling.type", json!("linear")),
            ("gemma3.rope.scaling.factor", json!(8.0)),
            ("tokenizer.ggml.model", json!("llama")),
            ("tokenizer.ggml.tokens", json!(tokens)),
            ("tokenizer.ggml.scores", json!(scores)),
            ("tokenizer.ggml.token_type", json!(types)),
            ("tokenizer.ggml.bos_token_id", json!(2)),
            ("tokenizer.ggml.eos_token_id", json!(1)),
            ("tokenizer.ggml.unknown_token_id", json!(3)),
            ("tokenizer.ggml.add_space_prefix", json!(false)),
            ("tokenizer.chat_template", json!("{{ bos_token }}{% for message in messages %}<start_of_turn>{{ message.content }}<end_of_turn>{% endfor %}")),
        ];
        for (q8, tolerance) in [(false, 1e-5), (true, 0.03)] {
            let path = dir.path().join("gemma.gguf");
            fixture(&path, &source, q8, &metadata);
            let model = HfModel::load(&path, ScaleMode::Auto).unwrap();
            assert!(model.lm_head.is_mapped());
            assert_eq!(model.cfg.layer_sliding, baseline.cfg.layer_sliding);
            let tok = HfTokenizer::load(&path, &model.cfg).unwrap();
            let text = tok.render(&[("user".into(), "ab  ab\n\nab".into())]).unwrap();
            let tokens = tok.encode(&text).unwrap();
            assert_eq!(tokens, [2, 4, 12, 7, 12, 6, 12, 5]);
            assert_eq!(tok.decode(&tokens), "ab  ab\n\nab");
            assert_eq!(tok.stop, [1, 5]);

            // Довше за ковзне вікно, щоб локальні й глобальні шари розійшлися.
            let tokens: Vec<u32> = (0..24).map(|i| (i * 37 + 5) % 96).collect();
            let expected = baseline.logits_all(&tokens);
            let actual = model.logits_all(&tokens);
            let max = actual.iter().flatten().zip(expected.iter().flatten())
                .map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            assert!(max < tolerance, "Q8 {q8}: {max}");

            // Файл <модель>.tokenizer.json важливіший за вбудований словник: тут у ньому немає злиттів.
            let companion = path.with_extension("tokenizer.json");
            let mut other: Value = serde_json::from_str(&tok.tok.to_string(false).unwrap()).unwrap();
            other["model"]["merges"] = json!([]);
            std::fs::write(&companion, other.to_string()).unwrap();
            let tok = HfTokenizer::load(&path, &model.cfg).unwrap();
            assert_eq!(tok.encode("ab").unwrap(), [10, 11]);
            assert!(tok.has_template());
            // Чужий словник не приймається.
            other["model"]["vocab"] = json!({"<unk>": 3, "x": 12});
            std::fs::write(&companion, other.to_string()).unwrap();
            assert!(HfTokenizer::load(&path, &model.cfg).is_err());
            std::fs::remove_file(companion).unwrap();
        }
    }

    /// 96 токенів у стилі Gemma: службові, user-defined (пробіли як ▁) і звичайні.
    fn gemma_vocab() -> (Vec<String>, Vec<f64>, Vec<i32>) {
        let head = ["<pad>", "<eos>", "<bos>", "<unk>", "<start_of_turn>", "<end_of_turn>", "\n\n", "▁▁",
            "\n", "▁", "a", "b", "ab"];
        let tokens: Vec<String> = head.map(String::from).into_iter()
            .chain((13..96).map(|i| char::from_u32(0x400 + i).unwrap().to_string())).collect();
        let types = (0..96).map(|i| match i { 0..=5 => 3, 6 | 7 => 4, _ => 1 }).collect();
        let scores = (0..96).map(|i| if i < 8 { -1000.5 } else { -(i as f64) - 0.5 }).collect();
        (tokens, scores, types)
    }
}
