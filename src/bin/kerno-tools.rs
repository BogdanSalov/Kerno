//! Допоміжні команди: пресети конфігів, квантизація чекпойнтів, випадкові моделі для замірів.
//!
//!   cargo run --release --bin kerno-tools -- presets --out configs
//!   cargo run --release --bin kerno-tools -- quantize --checkpoint runs/sft/best --quant int4 --out runs/sft-int4
//!   cargo run --release --bin kerno-tools -- random --preset base --quant int4 --out runs/random-base
//!   cargo run --release --bin kerno-tools -- info --preset xl-8b
//!   cargo run --release --bin kerno-tools -- hf-lora --model models/mamaylm-4b --user bogdan   # «нічне» донавчання
//!   cargo run --release --bin kerno-tools -- hf-lora-list --model mamaylm-4b --user bogdan
//!   cargo run --release --bin kerno-tools -- hf-lora-rollback --model mamaylm-4b --user bogdan --to 0
//!   ./kerno-tools market BTC --days 7    # прогноз ціни з перевіркою на історії; замість BTC можна файл CSV
//!   ./kerno-tools status                 # стан сервера, що працює на цьому комп'ютері (зручно через SSH)
//!   ./kerno-tools admin [номер]          # пристрої; з номером: дати права адміністратора (--revoke — забрати)

use std::path::PathBuf;
use std::time::Instant;

use anyhow::Result;
use clap::{Parser, Subcommand};

use kerno::checkpoint::{self, TOKENIZER_FILE};
use kerno::model::{layer_precision, Config, Model, PRESETS};
use kerno::quant::Precision;

#[derive(Parser)]
#[command(
    name = "kerno-tools",
    about = "Пресети, квантизація й заміри для Kerno"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Записати JSON-конфіги всіх пресетів розміру
    Presets {
        #[arg(long, default_value = "configs")]
        out: PathBuf,
        #[arg(long, default_value_t = 32000)]
        vocab: usize,
        #[arg(long, default_value_t = 256)]
        mem_dim: usize,
    },
    /// Квантизувати чекпойнт і зберегти (завантажується через mmap без перерахунку)
    Quantize {
        #[arg(long)]
        checkpoint: PathBuf,
        /// f64, f32, bf16, f16, int8, int4, ternary
        #[arg(long)]
        quant: Precision,
        #[arg(long)]
        out: PathBuf,
    },
    /// Прогноз ціни активу з перевіркою на історії (без моделі й без сервера)
    Market {
        /// Назва (біткоїн, золото, долар), позначення (AAPL, BTCUSDT) або файл CSV у поточній теці
        asset: String,
        #[arg(long, default_value_t = 7)]
        days: usize,
        /// Де зберігати ціни й записи прогнозів
        #[arg(long, default_value = "./data/market")]
        dir: PathBuf,
    },
    /// Створити випадкову модель заданого розміру (для перевірки швидкості й пам'яті)
    Random {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long, default_value = "int4")]
        quant: Precision,
        #[arg(long, default_value_t = 32000)]
        vocab: usize,
        #[arg(long)]
        out: PathBuf,
    },
    /// Параметри й розмір ваг у різних точностях
    Info {
        #[arg(long)]
        preset: Option<String>,
        #[arg(long)]
        config: Option<PathBuf>,
        #[arg(long)]
        checkpoint: Option<PathBuf>,
        #[arg(long, default_value_t = 32000)]
        vocab: usize,
    },
    /// Донавчити LoRA готової моделі (HF) на оцінених репліках користувача (для cron, без сервера)
    HfLora {
        /// Тека моделі (config.json, *.safetensors, tokenizer.json)
        #[arg(long)]
        model: PathBuf,
        #[arg(long, default_value = "default")]
        user: String,
        /// Ім'я моделі (як у models_dir); за замовчуванням — ім'я теки
        #[arg(long)]
        name: Option<String>,
        #[arg(long, default_value = "./data/sessions")]
        sessions_dir: PathBuf,
        /// Корінь адаптерів: адаптер ляже в <adapters-dir>/<ім'я моделі>/<user>/
        #[arg(long, default_value = "./data/adapters")]
        adapters_dir: PathBuf,
        /// Контрольний набір (JSONL у форматі SFT) — захист від забування
        #[arg(long)]
        control: Option<PathBuf>,
        #[arg(long, value_enum, default_value = "auto")]
        quant: kerno::hf::HfQuant,
        #[arg(long)]
        system: Option<String>,
        #[arg(long, default_value_t = 8)]
        rank: usize,
        /// Адаптери в останніх N шарах (0 — у всіх)
        #[arg(long, default_value_t = 8)]
        layers: usize,
        #[arg(long, default_value_t = 40)]
        steps: usize,
        #[arg(long, default_value_t = 2e-4)]
        lr: f32,
        #[arg(long, default_value_t = 384)]
        seq_len: usize,
        #[arg(long)]
        include_unrated: bool,
    },
    /// Версії LoRA-адаптерів готової моделі
    HfLoraList {
        /// Ім'я моделі (підтека в adapters-dir)
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "default")]
        user: String,
        #[arg(long, default_value = "./data/adapters")]
        adapters_dir: PathBuf,
    },
    /// Відкат адаптера готової моделі: --to N, --to 0 (база) або до попередньої прийнятої
    HfLoraRollback {
        #[arg(long)]
        model: String,
        #[arg(long, default_value = "default")]
        user: String,
        #[arg(long, default_value = "./data/adapters")]
        adapters_dir: PathBuf,
        #[arg(long)]
        to: Option<u32>,
    },
    /// Стан сервера Kerno, що працює на цьому комп'ютері
    Status {
        #[arg(short, long, default_value_t = 8080, env = "KERNO_PORT")]
        port: u16,
    },
    /// Пристрої, які мають доступ до сервера, і права адміністратора для них
    Admin {
        /// Номер зі списку; без нього команда лише показує пристрої
        device: Option<usize>,
        /// Забрати права
        #[arg(long, requires = "device")]
        revoke: bool,
        #[arg(short, long, default_value_t = 8080, env = "KERNO_PORT")]
        port: u16,
    },
}

/// Запит до сервера на цьому ж комп'ютері: код доступу для нього не потрібен.
fn ask_server(method: reqwest::Method, port: u16, path: &str, body: Option<serde_json::Value>) -> Result<serde_json::Value> {
    let client = reqwest::blocking::Client::builder().no_proxy().timeout(std::time::Duration::from_secs(10)).build()?;
    let mut request = client.request(method, format!("http://127.0.0.1:{port}{path}"));
    if let Some(body) = body {
        request = request.json(&body);
    }
    let response = request.send().map_err(|_| anyhow::anyhow!("Kerno не відповідає на порту {port}. Він ще завантажує модель або не запущений (./autostart.sh --status)"))?;
    let ok = response.status().is_success();
    let value: serde_json::Value = response.json()?;
    anyhow::ensure!(ok, "{}", value["error"].as_str().unwrap_or("сервер відмовив"));
    Ok(value)
}

fn show_status(port: u16) -> Result<()> {
    let s = ask_server(reqwest::Method::GET, port, "/api/admin/status", None)?;
    let system = &s["system"];
    let gb = |key: &str| system[key].as_u64().unwrap_or(0) as f64 / (1u64 << 30) as f64;
    let time = |v: &serde_json::Value| {
        let minutes = v.as_u64().unwrap_or(0) / 60;
        format!("{} дн {} год {} хв", minutes / 1440, minutes / 60 % 24, minutes % 60)
    };
    println!("{} · Kerno {} працює {}", s["name"].as_str().unwrap_or(""), s["version"].as_str().unwrap_or(""), time(&s["uptime"]));
    println!("Модель:     {}", s["model"].as_str().unwrap_or("—"));
    let cpu = system["cpu"].as_f64().map_or("—".into(), |c| format!("{c:.0}%"));
    println!("Процесор:   {cpu}{}", system["temp"].as_f64().map_or(String::new(), |t| format!(", {t:.0} °C")));
    println!("Пам'ять:    {:.1} з {:.1} ГБ, Kerno: {:.1} ГБ", gb("mem_total") - gb("mem_available"), gb("mem_total"), gb("process_mem"));
    println!("Диск:       вільно {:.1} з {:.1} ГБ", gb("disk_free"), gb("disk_total"));
    if let Some(percent) = system["battery"]["percent"].as_u64() {
        println!("Батарея:    {percent}%{}", if system["battery"]["on_battery"] == true { ", живлення немає" } else { "" });
    }
    println!("Комп'ютер:  увімкнено {}", time(&system["uptime"]));
    println!("Виконується: {}", s["jobs"].as_array().map_or(0, Vec::len));
    for warning in s["warnings"].as_array().into_iter().flatten().filter_map(|w| w.as_str()) {
        println!("⚠ {warning}");
    }
    Ok(())
}

fn admin(port: u16, number: Option<usize>, revoke: bool) -> Result<()> {
    let mut list = ask_server(reqwest::Method::GET, port, "/api/devices", None)?["devices"].as_array().cloned().unwrap_or_default();
    list.sort_by_key(|d| d["created"].as_i64());
    if let Some(number) = number {
        let device = number.checked_sub(1).and_then(|i| list.get_mut(i)).ok_or_else(|| anyhow::anyhow!("пристрою з номером {number} немає"))?;
        let path = format!("/api/devices/{}", device["id"].as_str().unwrap_or_default());
        ask_server(reqwest::Method::PATCH, port, &path, Some(serde_json::json!({ "admin": !revoke })))?;
        device["admin"] = (!revoke).into();
    }
    if list.is_empty() {
        println!("Жоден пристрій ще не входив. Відкрийте чат на телефоні, введіть код доступу й повторіть.");
    }
    for (i, d) in list.iter().enumerate() {
        println!("{:>3}  {}{}", i + 1, d["name"].as_str().unwrap_or(""), if d["admin"] == true { "  (адміністратор)" } else { "" });
    }
    if number.is_none() && !list.is_empty() {
        println!("Дати права адміністратора: ./kerno-tools admin НОМЕР. Забрати: додайте --revoke.");
    }
    Ok(())
}

fn hf_store(root: PathBuf, model: &str) -> kerno::adapters::AdapterStore {
    kerno::adapters::AdapterStore { root: root.join(kerno::pipeline::sanitize_user(model)) }
}

fn pick_config(preset: &Option<String>, config: &Option<PathBuf>, vocab: usize) -> Result<Config> {
    Ok(match (config, preset) {
        (Some(p), _) => serde_json::from_str(&std::fs::read_to_string(p)?)?,
        (None, Some(n)) => Config::preset(n, vocab, 256)
            .ok_or_else(|| anyhow::anyhow!("невідомий пресет {n}; є: {}", PRESETS.join(", ")))?,
        (None, None) => anyhow::bail!("вкажіть --preset або --config"),
    })
}

/// Розмір ваг для точності — аналітично, без створення моделі.
fn bytes_for(cfg: &Config, bulk: Precision) -> (usize, usize, usize) {
    let skel = Model::skeleton(cfg.clone());
    let mut total = 0;
    let mut bytes = cfg.vocab * cfg.d_model * 4; // ембедінги лишаються f32
    for (kind, l) in skel.linears() {
        let n = l.params();
        total += n;
        bytes += match layer_precision(kind, bulk) {
            Precision::F64 => n * 8,
            Precision::F32 => n * 4,
            Precision::Bf16 | Precision::F16 => n * 2,
            Precision::Int8 => n + l.out_dim * 4,
            Precision::Int4 => n / 2 + n.div_ceil(32) * 4,
            Precision::Ternary => n / 4 + l.out_dim * 4,
        };
    }
    let inactive: usize = skel
        .blocks
        .iter()
        .map(|b| b.moe.total_params() - b.moe.active_params())
        .sum();
    (total + cfg.vocab * cfg.d_model, total - inactive, bytes)
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Status { port } => show_status(port)?,
        Cmd::Admin { device, revoke, port } => admin(port, device, revoke)?,
        Cmd::Presets {
            out,
            vocab,
            mem_dim,
        } => {
            std::fs::create_dir_all(&out)?;
            for name in PRESETS {
                let cfg = Config::preset(name, vocab, mem_dim).unwrap();
                let p = out.join(format!("{name}.json"));
                std::fs::write(&p, serde_json::to_string_pretty(&cfg)? + "\n")?;
                let (total, active, _) = bytes_for(&cfg, Precision::F32);
                println!(
                    "{:<8} {:>14} параметрів, активних на токен {:>14} → {}",
                    name,
                    total,
                    active,
                    p.display()
                );
            }
        }
        Cmd::Quantize {
            checkpoint: dir,
            quant,
            out,
        } => {
            let t0 = Instant::now();
            let m = checkpoint::load_model_with(&dir, Some(quant))?;
            checkpoint::save_model(&m, &out)?;
            let tok = dir.join(TOKENIZER_FILE);
            if tok.exists() {
                std::fs::copy(&tok, out.join(TOKENIZER_FILE))?;
            }
            println!(
                "{} → {} ({:?}, {:.1} МБ, {:.1} с)",
                dir.display(),
                out.display(),
                quant,
                m.weight_bytes() as f64 / 1e6,
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Market { asset, days, dir } => {
            let web = kerno::web::WebClient::new(Default::default())?;
            let library = kerno::agent::docs::Library { uploads: std::path::Path::new("."), project: None };
            let desk = kerno::market::Desk { web: Some(&web), library, dir: &dir, now: chrono::Local::now() };
            println!("{}", kerno::market::run(&desk, "market_forecast", &serde_json::json!({"asset": asset, "days": days}))?);
        }
        Cmd::Random {
            preset,
            config,
            quant,
            vocab,
            out,
        } => {
            let cfg = pick_config(&preset, &config, vocab)?;
            let t0 = Instant::now();
            let m = Model::new_quantized(cfg, 42, quant);
            checkpoint::save_model(&m, &out)?;
            println!(
                "випадкова модель {} ({:?}, {:.1} МБ) → {} за {:.1} с",
                m.cfg.name,
                quant,
                m.weight_bytes() as f64 / 1e6,
                out.display(),
                t0.elapsed().as_secs_f64()
            );
        }
        Cmd::Info {
            preset,
            config,
            checkpoint: ckpt,
            vocab,
        } => {
            let cfg = match &ckpt {
                Some(d) => checkpoint::load_config(d)?,
                None => pick_config(&preset, &config, vocab)?,
            };
            let (total, active, _) = bytes_for(&cfg, Precision::F32);
            println!(
                "{}: d_model {}, шарів {} (увага кожен {}-й), експертів {} top-{}",
                cfg.name, cfg.d_model, cfg.n_layers, cfg.attn_every, cfg.n_experts, cfg.top_k
            );
            println!("параметрів {total}, активних на токен {active}");
            for p in [
                Precision::F32,
                Precision::Bf16,
                Precision::Int8,
                Precision::Int4,
                Precision::Ternary,
            ] {
                let (_, _, b) = bytes_for(&cfg, p);
                println!("  {:<8} {:>10.2} ГБ", format!("{p:?}"), b as f64 / 1e9);
            }
        }
        Cmd::HfLora {
            model,
            user,
            name,
            sessions_dir,
            adapters_dir,
            control,
            quant,
            system,
            rank,
            layers,
            steps,
            lr,
            seq_len,
            include_unrated,
        } => {
            use kerno::adapters::LoraOutcome;
            use kerno::hf_lora::{train_hf_adapter, HfLoraJob};
            let name = name.unwrap_or_else(|| model.file_name().map(|n| n.to_string_lossy().to_string()).unwrap_or_default());
            let opts = kerno::pipeline::HfOptions {
                dir: model,
                scale: kerno::hf::ScaleMode::Auto,
                sampling: Default::default(),
                system: system.clone(),
                max_new: 0,
                quant,
                max_ctx: 0,
                kv: Default::default(),
                draft: None,
            };
            let b = kerno::pool::load_bundle(&opts)?;
            let store = hf_store(adapters_dir, &name);
            let user = kerno::pipeline::sanitize_user(&user);
            let mut job = HfLoraJob::defaults(user, name, sessions_dir, store.root);
            job.control = control;
            job.system = system;
            job.lora.rank = rank;
            job.lora.alpha = 2.0 * rank as f64;
            job.lora.layers = layers;
            job.steps = steps;
            job.lr = lr;
            job.seq_len = seq_len;
            job.include_unrated = include_unrated;
            let t = Instant::now();
            match train_hf_adapter(&b.model, &b.tok, &job)? {
                LoraOutcome::Skipped { reason } => println!("пропущено: {reason}"),
                LoraOutcome::Trained(m) => println!(
                    "адаптер v{} за {:.0} с: {} — {}",
                    m.version,
                    t.elapsed().as_secs_f32(),
                    if m.accepted { "ПРИЙНЯТО й активовано" } else { "ВІДХИЛЕНО (активна версія не змінилась)" },
                    m.reason
                ),
            }
        }
        Cmd::HfLoraList { model, user, adapters_dir } => {
            let store = hf_store(adapters_dir, &model);
            let user = kerno::pipeline::sanitize_user(&user);
            println!("{}", store.summary(&user));
        }
        Cmd::HfLoraRollback { model, user, adapters_dir, to } => {
            let v = hf_store(adapters_dir, &model).rollback(&kerno::pipeline::sanitize_user(&user), to)?;
            println!("{}", kerno::adapters::active_line(v));
        }
    }
    Ok(())
}
