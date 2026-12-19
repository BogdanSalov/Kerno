# Kerno — гібридна модель на Rust: SSM + увага + MoE + зовнішня пам'ять

Навчальний прототип архітектури «Гібрид + зовнішня пам'ять». Невеликий, збирається й працює на CPU.
Кожен алгоритм написано явно, а для інфраструктури використано стандартні бібліотеки Rust.

> **Важливо.** Ваги ініціалізовані випадково й **не навчені**, тому текст відповіді поки що шум.
> Справжньо працюють архітектура й увесь конвеєр: роутер, пам'ять (запис, пошук, консолідація,
> забування), speculative decoding, early exit, MoE-маршрутизація, квантизація.

## Запуск

```bash
cargo run --release -- --host 127.0.0.1 --port 8080
# відкрити http://127.0.0.1:8080 у браузері
cargo test --release          # 10 тестів на всі компоненти
cargo run --release -- --help # усі параметри
```

Параметри: `--host`, `--port` (або змінні `KERNO_HOST`, `KERNO_PORT`), `--memory-dir`,
`--quant f64|f32|bf16|f16|int8|int4`, `--draft int4|small`, `--spec-k`, `--max-new`, `--max-new-complex`, `--seed`.

## HTTP API

| Метод | Шлях | Що робить |
|---|---|---|
| GET | `/` | веб-чат |
| GET | `/api/info` | параметри моделі, розмір ваг, стан проти KV-кешу Transformer |
| POST | `/api/chat` | `{"user_id": "...", "message": "..."}` → відповідь і діагностика |
| POST | `/api/session/end` | `{"user_id": "..."}` → консолідація пам'яті, скидання стану |
| GET / DELETE | `/api/memory?user_id=...` | переглянути або стерти пам'ять |

```bash
curl -s localhost:8080/api/chat -H 'content-type: application/json' \
  -d '{"user_id":"bogdan","message":"Мене звати Богдан. Я живу в Києві."}'
```

## Що де реалізовано

| Файл | Компонент |
|---|---|
| `src/ssm.rs` | Селективний SSM (Mamba-подібний): каузальна згортка, Δ залежить від входу, стан сталого розміру |
| `src/attention.rs` | GQA + sliding window + RoPE; cross-attention на memory tokens з gate |
| `src/moe.rs` | MoE: роутер top-k, SwiGLU-експерти, спільний експерт |
| `src/model.rs` | Ядро: 12 шарів (10 SSM + 2 уваги), MoE у кожному, early exit після 6-го шару |
| `src/memory.rs` | Пам'ять: екстракція фактів, ембедінги, top-k retrieval, заміна суперечливих фактів, консолідація («сон»), забування, JSON на диск |
| `src/speculative.rs` | Speculative decoding: draft пропонує k токенів, велика модель перевіряє; результат ідентичний жадібній генерації (є тест) |
| `src/router.rs` | Роутер складності: складні запити вмикають режим міркування й вимикають early exit |
| `src/quant.rs` | Точність ваг: f64, f32, bf16, f16 (крейт `half`), int8 по рядках, int4 по групах із 32 з підбором порогу відсікання |
| `src/pipeline.rs` | Повний цикл запиту + сесії користувачів |
| `src/main.rs`, `static/index.html` | Сервер axum/tokio, CLI clap, веб-чат |

Бібліотеки: `ndarray` (матриці), `half` (f16/bf16), `rand`/`rand_distr`, `serde`/`serde_json`, `axum`, `tokio`, `tower-http`,
`clap`, `tracing`, `anyhow`.

## Варіанти точності

`cargo run --release --example precision` порівнює всі варіанти на одній моделі (CPU, 69 токенів):

| Тип | Ваги | мс/токен | Відхилення від f32 | Збіг argmax |
|---|---|---|---|---|
| f64 | 24.6 МБ | 0.90 | 8e-7 | 69/69 |
| f32 | 12.4 МБ | 0.56 | 0 | 69/69 |
| bf16 | 6.3 МБ | 1.09 | 7e-2 | 65/69 |
| f16 | 6.3 МБ | 0.92 | 1e-2 | 68/69 |
| int8 | 3.4 МБ | 0.78 | 1.3e-1 | 60/69 |
| int4 | 2.1 МБ | 2.10 | 5.8e-1 | 23/69 |

Активації між шарами завжди f32; для f64 у double йдуть множення і накопичення суми. Ембедінги лишаються f32.
f64 потрібен хіба що для навчання або перевірки чисельної стабільності: для інференсу він удвічі збільшує
пам'ять і нічого не дає. На CPU без апаратної підтримки f16/bf16 повільніші за f32, бо розпаковуються програмно.

## Чесно про обмеження

- **Немає навчання.** Наступний крок: перенести шари на `candle` (Rust-фреймворк з autograd і CUDA) і навчити
  на корпусі або дистилювати з відкритої моделі.
- Екстрактор фактів і ембедінги зроблено на правилах і feature hashing, а не на нейромережах. Інтерфейс
  такий самий, тож їх можна замінити на малу модель і енкодер речень, а пошук на Qdrant чи HNSW.
- Speculative decoding перевіряє токени по одному; на GPU це був би один паралельний прохід.
- Невчена мережа хаотична, тому квантизовані копії розходяться з оригіналом сильніше, ніж у навченої
  моделі, і draft приймається рідко (≈10–25%). Після навчання й дистиляції draft ця цифра зазвичай 60–80%.

## Навчання (kerno-train)

Код навчання лежить за feature `train` (бібліотеки `candle` і `tokenizers`), тож звичайна збірка
сервера його не тягне. Модель на candle повторює серверну математику крок у крок: тест
`tests/parity.rs` перевіряє, що на тих самих вагах обидві дають однакові логіти (розбіжність ~6·10⁻⁶).

```bash
# збірка (CPU); для NVIDIA GPU: --features cuda і прапорець --cuda; для Intel MKL: --features mkl
cargo build --release --features train
T=target/release/kerno-train
```

### Крок 1. Токенізатор і корпус

```bash
# byte-level BPE (як у GPT-2/Llama 3), службові токени <pad> <bos> <eos> <|user|> <|assistant|> <think>
$T tokenizer corpus/*.txt --vocab-size 16000 --out runs/tokenizer.json
# .txt: документи розділені порожнім рядком; .jsonl: поле "text"
$T prepare corpus/*.txt corpus/*.jsonl --tokenizer runs/tokenizer.json \
   --out-train runs/data/train.bin --out-val runs/data/val.bin --val-fraction 0.01
```

### Крок 2. Архітектура

```bash
$T init-config --preset target --tokenizer runs/tokenizer.json --out runs/config.json
# відредагуйте runs/config.json: d_model, n_layers, attn_every, n_experts, top_k, window, …
```

### Крок 3. Претрейн і дистиляція

```bash
$T pretrain --config runs/config.json --tokenizer runs/tokenizer.json \
   --data runs/data/train.bin --val runs/data/val.bin --out runs/pretrain \
   --steps 20000 --batch 16 --seq-len 256 --lr 1e-3 --warmup 500

# дистиляція: більша навчена Kerno-модель (той самий токенізатор) вчить меншу
$T pretrain --config runs/config_small.json --teacher runs/pretrain \
   --kd-alpha 0.5 --kd-temperature 2 --data runs/data/train.bin --out runs/student
# так само вчиться draft-модель для speculative decoding: --preset draft --teacher runs/pretrain
```

Втрати: CE наступного токена + `--exit-weight` × CE early-exit голови + `--aux-weight` × aux-loss
балансування MoE (+ KL до вчителя). Оптимізатор AdamW (β = 0.9/0.95), warmup + cosine, обрізання
градієнта `--grad-clip`. Кожні `--save-every` кроків пишеться чекпойнт у `--out`, найкращий за
валідацією — у `--out/best`. `--resume` продовжує з останнього (стан AdamW починається заново).

Щоб дистилювати з чужої відкритої моделі з іншим токенізатором, згенеруйте нею тексти чи діалоги
й додайте їх у корпус (sequence-level distillation).

### Крок 4. SFT

`dialogs.jsonl`, по діалогу на рядок; `memory` — факти, які модель бачить через cross-attention
(так навчається використовувати пам'ять), `think` — відповідь у режимі міркування:

```json
{"messages":[{"role":"user","content":"Як мене звати?"},{"role":"assistant","content":"Вас звати Богдан."}],"memory":["Мене звати Богдан"]}
```

```bash
$T sft --init runs/pretrain/best --tokenizer runs/tokenizer.json \
   --data dialogs.jsonl --val dialogs_val.jsonl --out runs/sft --steps 3000 --lr 3e-4 --warmup 100
```

Втрати рахуються лише на відповідях асистента.

### Перевірка й запуск

```bash
$T sample --checkpoint runs/sft/best --prompt "Привіт! Як справи?" --chat
cargo run --release -- --checkpoint runs/sft/best --draft-checkpoint runs/draft/best --port 8080
```

## Онлайн-донавчання LoRA

Ваги моделі під час розмови не змінюються. Після сесії з журналу діалогів можна донавчити маленький
LoRA-адаптер (W' = W + α/r · B·A), основні ваги лишаються недоторканими.

1. Кожна репліка пишеться в `data/sessions/<user>.jsonl`. У чаті під відповіддю є 👍, 👎 і «Виправити».
2. **Фільтр якості** (`src/sessions.rs`): 👍 — вчимося на відповіді; виправлення — вчимося на ньому;
   👎 без виправлення і репліки без оцінки (якщо не задано `--lora-include-unrated`) відкидаються;
   також відкидаються «сміттєві» тексти, зациклення й дублікати.
3. **Навчання** (`src/train/lora.rs`): адаптери на шарах `attn, cross, ssm` (налаштовується), AdamW,
   втрати лише на відповідях. Продовжує активний адаптер, якщо налаштування ті самі.
4. **Перевірка**: адаптер приймається, тільки якщо втрати на даних сесії впали, а на контрольному
   наборі (`--lora-control`, загальні діалоги) зросли не більше ніж на 2%. Інакше версія зберігається
   як відхилена, і активна не змінюється. Так модель не забуває загальне й не вчить сміття.
5. **Відкат**: кожна версія лежить у `data/adapters/<user>/vN.safetensors` з метаданими в `vN.json`.
   Відкотити можна кнопкою в чаті, через API або CLI.

```bash
# сервер сам донавчає адаптер після «Завершити сесію» (потрібна збірка з train і навчена модель)
cargo run --release --features train -- --checkpoint runs/sft/best --online-lora \
  --lora-control control.jsonl --lora-steps 100 --lora-rank 8

# або вручну / за розкладом (наприклад, щоночі через cron — «сон» моделі)
$T lora --base runs/sft/best --user bogdan --control control.jsonl --steps 100
$T lora-list --user bogdan
$T lora-rollback --user bogdan            # до попередньої прийнятої версії
$T lora-rollback --user bogdan --to 0     # до базової моделі
```

Під час інференсу активний адаптер вливається в копію f32-ваг користувача, після чого модель
квантизується як звичайно, тож швидкість відповіді не падає.
