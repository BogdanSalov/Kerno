//! Зір Gemma 3 (MamayLM, Lapa та інші моделі на її основі): кодувальник SigLIP і проєктор, які
//! перетворюють зображення на 256 векторів у просторі ембедінгів мовної моделі.
//!
//! Ваги беруться з файлу `*mmproj*.gguf` поруч із моделлю або з `vision_tower.*` у теці
//! Hugging Face. Вони читаються з mmap по одному шару, тож у пам'яті не лишається нічого.
//! Паритет із transformers перевіряє тест нижче.

use std::io::Cursor;
use std::path::{Path, PathBuf};

use anyhow::{bail, ensure, Context, Result};
use image::{DynamicImage, ImageDecoder, ImageReader, RgbImage};
use rayon::prelude::*;
use serde_json::Value;

use crate::gguf::Gguf;
use crate::hf::{fast_exp, Shards};

/// Скільки запитів уваги рахує одна задача.
const QUERIES: usize = 256;

pub struct Vision {
    weights: Shards,
    width: usize,
    heads: usize,
    layers: usize,
    mlp: usize,
    patch: usize,
    /// Клаптиків на стороні зображення.
    grid: usize,
    /// Клаптиків на стороні одного токена.
    pool: usize,
    /// Розмір ембедінгу мовної моделі.
    hidden: usize,
    eps: f32,
    /// Доданок до ваг RMSNorm проєктора: у GGUF його вже враховано.
    norm_offset: f32,
}

/// Зображення з файлу, повернуте так, як його знімали. Прозорі місця стають білими.
pub fn open(bytes: &[u8]) -> Result<RgbImage> {
    let mut decoder = ImageReader::new(Cursor::new(bytes)).with_guessed_format()?.into_decoder().context("Kerno не може прочитати це зображення")?;
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder).context("зображення пошкоджене")?;
    image.apply_orientation(orientation);
    if !image.color().has_alpha() {
        return Ok(image.into_rgb8());
    }
    let rgba = image.into_rgba8();
    Ok(RgbImage::from_fn(rgba.width(), rgba.height(), |x, y| {
        let [r, g, b, a] = rgba.get_pixel(x, y).0.map(u32::from);
        image::Rgb([r, g, b].map(|c| ((c * a + 255 * (255 - a)) / 255) as u8))
    }))
}

/// Чи це файл зору, а не окрема модель.
pub(crate) fn is_projector(path: &Path) -> bool {
    crate::gguf::is_path(path) && path.file_name().is_some_and(|n| n.to_string_lossy().to_lowercase().contains("mmproj"))
}

/// Розмір ембедінгу моделі, якщо це Gemma 3. Саму модель не завантажує.
pub(crate) fn gemma_width(model: &Path) -> Option<usize> {
    if crate::gguf::is_path(model) {
        let meta = Gguf::open(model).ok()?.metadata;
        return (meta.get("general.architecture")? == "gemma3").then(|| meta.get("gemma3.embedding_length")?.as_u64()).flatten().map(|n| n as usize);
    }
    let raw = std::fs::read_to_string(model.join("config.json")).ok()?;
    let config = crate::hf::HfConfig::from_json(&serde_json::from_str(&raw).ok()?).ok()?;
    (config.family == "gemma3").then_some(config.hidden)
}

impl Vision {
    /// Зір для моделі з ембедінгами розміру `hidden`: її власний або файл mmproj поруч із нею.
    pub fn find(model: &Path, hidden: usize) -> Option<Self> {
        let folder = model.is_dir();
        if folder {
            match Self::from_folder(model) {
                Ok(vision) if vision.hidden == hidden => return Some(vision),
                Ok(_) => {}
                Err(error) => tracing::debug!("{}: власного зору немає: {error:#}", model.display()),
            }
        }
        let near = [folder.then_some(model), model.parent()];
        let mut files: Vec<PathBuf> = near.into_iter().flatten().filter_map(|dir| std::fs::read_dir(dir).ok())
            .flat_map(|entries| entries.flatten().map(|e| e.path())).filter(|p| is_projector(p)).collect();
        // Файл, названий як модель, важливіший за решту.
        let stem = model.file_stem().unwrap_or_default().to_string_lossy().to_lowercase();
        files.sort_by_key(|p| (!p.file_name().unwrap_or_default().to_string_lossy().to_lowercase().starts_with(&stem), p.clone()));
        files.iter().find_map(|path| match Self::from_gguf(path) {
            Ok(vision) if vision.hidden == hidden => Some(vision),
            Ok(vision) => {
                tracing::info!("{} не підходить: він для моделі з ембедінгами {}, а не {hidden}", path.display(), vision.hidden);
                None
            }
            Err(error) => {
                tracing::warn!("файл зору {}: {error:#}", path.display());
                None
            }
        })
    }

    pub fn from_gguf(path: &Path) -> Result<Self> {
        let gguf = Gguf::open(path)?;
        let text = |key: &str| gguf.metadata.get(key).and_then(Value::as_str);
        let kind = text("clip.projector_type").or_else(|| text("clip.vision.projector_type")).unwrap_or_default();
        ensure!(kind == "gemma3", "зір типу {kind:?} поки не підтримується, лише gemma3");
        let heads = gguf.metadata.get("clip.vision.attention.head_count").and_then(Value::as_u64).context("немає clip.vision.attention.head_count")?;
        let eps = gguf.metadata.get("clip.vision.attention.layer_norm_epsilon").and_then(Value::as_f64).unwrap_or(1e-6);
        Self::new(Shards::named(&gguf, gguf_name), heads as usize, eps as f32, 256, 0.0)
    }

    pub fn from_folder(dir: &Path) -> Result<Self> {
        let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
        let vision = config.get("vision_config").context("у config.json немає vision_config")?;
        let mut weights = Shards::open(dir)?;
        weights.rename(|name| {
            let name = name.strip_prefix("model.").unwrap_or(name);
            let tower = name.strip_prefix("vision_tower.");
            tower.map(|n| n.strip_prefix("vision_model.").unwrap_or(n).to_owned())
                .or_else(|| name.starts_with("multi_modal_projector.").then(|| name.to_owned()))
        });
        let heads = vision["num_attention_heads"].as_u64().unwrap_or(16) as usize;
        let eps = vision["layer_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
        Self::new(weights, heads, eps, config["mm_tokens_per_image"].as_u64().unwrap_or(256) as usize, 1.0)
    }

    fn new(weights: Shards, heads: usize, eps: f32, tokens: usize, norm_offset: f32) -> Result<Self> {
        let shape_in = |weights: &Shards, name: &str| -> Result<Vec<usize>> { Ok(weights.get(name)?.shape.clone()) };
        let shape = |name: &str| shape_in(&weights, name);
        let [width, 3, patch, same] = shape(PATCH)?[..] else { bail!("неочікувана форма {PATCH}") };
        let [positions, _] = shape(POSITION)?[..] else { bail!("неочікувана форма {POSITION}") };
        let [_, hidden] = shape(PROJECTION)?[..] else { bail!("неочікувана форма {PROJECTION}") };
        let mlp = shape("encoder.layers.0.mlp.fc1.weight")?[0];
        let layers = (0..).take_while(|i| weights.has(&format!("encoder.layers.{i}.mlp.fc1.weight"))).count();
        let (grid, side) = (positions.isqrt(), tokens.isqrt());
        ensure!(
            patch == same && grid * grid == positions && side * side == tokens && side > 0 && grid % side == 0
                && tokens <= crate::hf::IMAGE_TOKENS && heads > 0 && width % heads == 0,
            "непідтримувані розміри моделі зору"
        );
        let vision = Vision { weights, width, heads, layers, mlp, patch, grid, pool: grid / side, hidden, eps, norm_offset };
        let shape = |name: &str| shape_in(&vision.weights, name);
        // Форми решти тензорів перевіряються одразу, щоб помилка не з'явилася посеред відповіді.
        for i in 0..layers {
            for (name, output, input) in vision.matrices() {
                let weight = shape(&format!("encoder.layers.{i}.{name}.weight"))?;
                ensure!(weight == [output, input], "encoder.layers.{i}.{name}: форма {weight:?}, очікувалась [{output}, {input}]");
            }
        }
        for (name, len) in [("post_layernorm.weight", width), ("post_layernorm.bias", width), (NORM, width), (PROJECTION, width * hidden), (POSITION, positions * width)] {
            ensure!(shape(name)?.iter().product::<usize>() == len, "{name}: неочікувана форма");
        }
        Ok(vision)
    }

    fn matrices(&self) -> [(&'static str, usize, usize); 6] {
        let (w, m) = (self.width, self.mlp);
        [("self_attn.q_proj", w, w), ("self_attn.k_proj", w, w), ("self_attn.v_proj", w, w), ("self_attn.out_proj", w, w), ("mlp.fc1", m, w), ("mlp.fc2", w, m)]
    }

    /// Сторона квадрата, до якого зводиться зображення.
    pub fn side(&self) -> usize {
        self.grid * self.patch
    }

    /// Значення каналів −1…1, рядок за рядком: r, g, b.
    pub fn pixels(&self, image: &RgbImage) -> Vec<f32> {
        let side = self.side() as u32;
        let image = image::imageops::resize(image, side, side, image::imageops::FilterType::Triangle);
        image.as_raw().iter().map(|&v| v as f32 / 127.5 - 1.0).collect()
    }

    /// Вектори зображення. `check` отримує, скільки шарів готово і скільки їх усього.
    pub fn encode(&self, pixels: &[f32], check: impl Fn(usize, usize) -> Result<()>) -> Result<Vec<Vec<f32>>> {
        let (n, w) = (self.grid * self.grid, self.width);
        ensure!(pixels.len() == self.side() * self.side() * 3, "неочікуваний розмір зображення");
        let mut x = self.embed(pixels)?;
        for i in 0..self.layers {
            check(i, self.layers)?;
            let name = |part: &str| format!("encoder.layers.{i}.{part}");
            let mut h = x.clone();
            self.layer_norm(&mut h, &name("layer_norm1"))?;
            let [q, k, v] = ["q", "k", "v"].map(|p| self.linear(&h, &name(&format!("self_attn.{p}_proj")), w));
            let attended = self.attend(&q?, &k?, &v?);
            add(&mut x, &self.linear(&attended, &name("self_attn.out_proj"), w)?);
            h.copy_from_slice(&x);
            self.layer_norm(&mut h, &name("layer_norm2"))?;
            let mut m = self.linear(&h, &name("mlp.fc1"), self.mlp)?;
            // GELU (tanh), записаний через одну експоненту: такий цикл векторизується.
            m.par_chunks_mut(self.mlp).for_each(|row| row.iter_mut().for_each(|v| {
                let x = *v;
                *v = x / (1.0 + fast_exp(-1.595_769_2 * (x + 0.044_715 * x * x * x)));
            }));
            add(&mut x, &self.linear(&m, &name("mlp.fc2"), w)?);
        }
        check(self.layers, self.layers)?;
        self.layer_norm(&mut x, "post_layernorm")?;

        // Проєктор: середнє сусідніх клаптиків, RMSNorm і матриця до розміру мовної моделі.
        let side = self.grid / self.pool;
        let mut pooled = vec![0f32; side * side * w];
        for (i, row) in x.chunks_exact(w).enumerate().take(n) {
            let cell = i / self.grid / self.pool * side + i % self.grid / self.pool;
            add(&mut pooled[cell * w..(cell + 1) * w], row);
        }
        let scale: Vec<f32> = self.weights.f32_vec(NORM)?.iter().map(|v| v + self.norm_offset).collect();
        let mean = 1.0 / (self.pool * self.pool) as f32;
        for row in pooled.chunks_exact_mut(w) {
            row.iter_mut().for_each(|v| *v *= mean);
            let normed = crate::hf::rms_norm(row, &scale, self.eps);
            row.copy_from_slice(&normed);
        }
        let projection = self.weights.f32_vec(PROJECTION)?;
        let mut out = vec![0f32; side * side * self.hidden];
        multiply(&mut out, &pooled, w, w, &projection, (self.hidden, 1), self.hidden, threads());
        Ok(out.chunks_exact(self.hidden).map(<[f32]>::to_vec).collect())
    }

    /// Клаптики зображення (згортка з кроком у розмір ядра) разом із позиціями.
    fn embed(&self, pixels: &[f32]) -> Result<Vec<f32>> {
        let (p, side, w) = (self.patch, self.side(), self.width);
        let mut patches = vec![0f32; self.grid * self.grid * 3 * p * p];
        patches.par_chunks_exact_mut(3 * p * p).enumerate().for_each(|(i, out)| {
            let (top, left) = (i / self.grid * p, i % self.grid * p);
            for (j, v) in out.iter_mut().enumerate() {
                let (channel, y, x) = (j / (p * p), j / p % p, j % p);
                *v = pixels[((top + y) * side + left + x) * 3 + channel];
            }
        });
        let mut x = self.linear(&patches, "embeddings.patch_embedding", w)?;
        add(&mut x, &self.weights.f32_vec(POSITION)?);
        Ok(x)
    }

    /// y = x · Wᵀ + b; рядки `x` — окремі клаптики.
    fn linear(&self, x: &[f32], name: &str, output: usize) -> Result<Vec<f32>> {
        let w = self.weights.f32_vec(&format!("{name}.weight"))?;
        let bias = self.weights.f32_vec(&format!("{name}.bias"))?;
        ensure!(bias.len() == output, "{name}.bias: неочікувана форма");
        let input = w.len() / output;
        let mut y = vec![0f32; x.len() / input * output];
        multiply(&mut y, x, input, input, &w, (1, input), output, threads());
        y.par_chunks_exact_mut(output).for_each(|row| add(row, &bias));
        Ok(y)
    }

    fn layer_norm(&self, x: &mut [f32], name: &str) -> Result<()> {
        let w = self.weights.f32_vec(&format!("{name}.weight"))?;
        let b = self.weights.f32_vec(&format!("{name}.bias"))?;
        x.par_chunks_exact_mut(self.width).for_each(|row| {
            let n = row.len() as f32;
            let mean = row.iter().sum::<f32>() / n;
            let var = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
            let inv = 1.0 / (var + self.eps).sqrt();
            for ((v, w), b) in row.iter_mut().zip(&w).zip(&b) {
                *v = (*v - mean) * inv * w + b;
            }
        });
        Ok(())
    }

    /// Увага без маски: кожен клаптик бачить усі.
    fn attend(&self, q: &[f32], k: &[f32], v: &[f32]) -> Vec<f32> {
        let (w, hd) = (self.width, self.width / self.heads);
        let n = q.len() / w;
        let scale = (hd as f32).powf(-0.5);
        let mut out = vec![0f32; n * w];
        out.par_chunks_mut(QUERIES * w).enumerate().for_each(|(block, out)| {
            let rows = out.len() / w;
            let q = &q[block * QUERIES * w..];
            // Голови одного блоку пишуть у спільні рядки, тож паралельно рахуються лише їхні результати.
            let heads: Vec<Vec<f32>> = (0..self.heads).into_par_iter().map(|h| {
                let mut scores = vec![0f32; rows * n];
                multiply(&mut scores, &q[h * hd..], w, hd, &k[h * hd..], (1, w), n, gemm::Parallelism::None);
                for row in scores.chunks_exact_mut(n) {
                    let max = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                    row.iter_mut().for_each(|v| *v = fast_exp((*v - max) * scale));
                    let inv = 1.0 / row.iter().sum::<f32>();
                    row.iter_mut().for_each(|v| *v *= inv);
                }
                let mut mixed = vec![0f32; rows * hd];
                multiply(&mut mixed, &scores, n, n, &v[h * hd..], (w, 1), hd, gemm::Parallelism::None);
                mixed
            }).collect();
            for (h, mixed) in heads.iter().enumerate() {
                for (row, part) in out.chunks_exact_mut(w).zip(mixed.chunks_exact(hd)) {
                    row[h * hd..(h + 1) * hd].copy_from_slice(part);
                }
            }
        });
        out
    }
}

const PATCH: &str = "embeddings.patch_embedding.weight";
const POSITION: &str = "embeddings.position_embedding.weight";
const NORM: &str = "multi_modal_projector.mm_soft_emb_norm.weight";
const PROJECTION: &str = "multi_modal_projector.mm_input_projection_weight";

fn gguf_name(name: &str) -> Option<String> {
    let whole = match name {
        "v.patch_embd.weight" => PATCH,
        "v.patch_embd.bias" => "embeddings.patch_embedding.bias",
        "v.position_embd.weight" => POSITION,
        "v.post_ln.weight" => "post_layernorm.weight",
        "v.post_ln.bias" => "post_layernorm.bias",
        "mm.soft_emb_norm.weight" => NORM,
        "mm.input_projection.weight" => PROJECTION,
        _ => "",
    };
    if !whole.is_empty() {
        return Some(whole.into());
    }
    let (layer, tail) = name.strip_prefix("v.blk.")?.split_once('.')?;
    let (part, field) = tail.rsplit_once('.')?;
    let part = match part {
        "ln1" => "layer_norm1",
        "ln2" => "layer_norm2",
        "attn_q" => "self_attn.q_proj",
        "attn_k" => "self_attn.k_proj",
        "attn_v" => "self_attn.v_proj",
        "attn_out" => "self_attn.out_proj",
        // Конвертер llama.cpp називає першу матрицю FFN «down», а другу «up».
        "ffn_down" => "mlp.fc1",
        "ffn_up" => "mlp.fc2",
        _ => return None,
    };
    Some(format!("encoder.layers.{layer}.{part}.{field}"))
}

fn threads() -> gemm::Parallelism {
    gemm::Parallelism::Rayon(0)
}

fn add(x: &mut [f32], y: &[f32]) {
    x.iter_mut().zip(y).for_each(|(a, b)| *a += b);
}

/// out = a · b. Рядки `a` мають `inner` чисел і починаються через кожні `stride`;
/// `(row, column)` — кроки `b` між рядками й стовпцями; `out` лежить щільно, по `columns` у рядку.
#[allow(clippy::too_many_arguments)]
fn multiply(out: &mut [f32], a: &[f32], stride: usize, inner: usize, b: &[f32], (row, column): (usize, usize), columns: usize, threads: gemm::Parallelism) {
    let rows = out.len() / columns;
    assert!(rows > 0 && inner > 0 && out.len() == rows * columns);
    assert!(a.len() >= (rows - 1) * stride + inner && b.len() > (inner - 1) * row + (columns - 1) * column);
    // SAFETY: межі всіх трьох матриць перевірено вище, а `out` не перетинається з `a` і `b`.
    unsafe {
        gemm::gemm(
            rows, columns, inner,
            out.as_mut_ptr(), 1, columns as isize, false,
            a.as_ptr(), 1, stride as isize,
            b.as_ptr(), column as isize, row as isize,
            0.0, 1.0, false, false, false, threads,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hf::{HfModel, ScaleMode};

    fn close(got: &[f32], want: &Value, limit: f32) {
        let want: Vec<f32> = want.as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        assert_eq!(got.len(), want.len());
        let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(max < limit, "розбіжність {max}");
    }

    /// Еталон створює scripts/make_hf_fixtures_tf.py.
    #[test]
    fn picture_inside_text_matches_transformers() {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/hf-gemma3mm");
        let case: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("image.json")).unwrap()).unwrap();
        let model = HfModel::load(&dir, ScaleMode::Auto).unwrap();
        let vision = model.vision().unwrap();
        let pixels: Vec<f32> = case["pixels"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
        let rows = vision.encode(&pixels, |_, _| Ok(())).unwrap();
        for (got, want) in rows.iter().zip(case["features"].as_array().unwrap()) {
            close(got, want, 1e-4);
        }
        assert!(vision.encode(&pixels, |_, _| bail!("стоп")).is_err());

        let mut picture = model.keep_image([1; 32], rows).into_iter();
        let tokens: Vec<u32> = case["tokens"].as_array().unwrap().iter()
            .map(|t| if *t == 95 { picture.next().unwrap() } else { t.as_u64().unwrap() as u32 }).collect();
        let mut state = model.new_state();
        let (logits, _) = model.prefill(&mut state, &tokens, None);
        close(&logits, case["logits"].as_array().unwrap().last().unwrap(), 1e-3);

        // Той самий початок береться з кешу, а інше зображення на тому самому місці — ні.
        let mut longer = tokens.clone();
        longer.push(7);
        assert_eq!(model.prefill(&mut state, &longer, None).1, tokens.len());
        let other = model.keep_image([2; 32], vec![vec![0.5; model.cfg.hidden]; 4]);
        longer.splice(4..8, other);
        assert_eq!(model.prefill(&mut state, &longer, None).1, 4);
    }

    #[test]
    fn photos_are_turned_upright_and_transparency_is_white() {
        let mut png = Cursor::new(Vec::new());
        image::RgbaImage::from_pixel(3, 2, image::Rgba([0, 0, 0, 0])).write_to(&mut png, image::ImageFormat::Png).unwrap();
        assert!(open(png.get_ref()).unwrap().pixels().all(|p| p.0 == [255; 3]));

        // Телефон записує кадр, як його бачить матриця, а поворот — у EXIF.
        let mut jpeg = Cursor::new(Vec::new());
        RgbImage::new(16, 8).write_to(&mut jpeg, image::ImageFormat::Jpeg).unwrap();
        let exif = b"\xff\xe1\x00\x22Exif\0\0II*\0\x08\0\0\0\x01\0\x12\x01\x03\0\x01\0\0\0\x06\0\0\0\0\0\0\0";
        let mut bytes = jpeg.into_inner();
        bytes.splice(2..2, exif.iter().copied());
        assert_eq!(open(&bytes).unwrap().dimensions(), (8, 16));
        assert!(open(b"not an image").is_err());
    }
}
