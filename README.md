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
cargo test --release --features train   # усі тести, включно з паритетом candle ↔ сервер
cargo run --release -- --help           # усі параметри
```

Завжди збирайте з `--release`: debug-збірка повільніша в 20–50 разів. `.cargo/config.toml` вмикає
`target-cpu=native`, тож компілятор використовує AVX2/AVX-512 вашого процесора.

Основні параметри:

| Параметр | Що робить |
|---|---|
| `--host`, `--port` | адреса й порт (або змінні `KERNO_HOST`, `KERNO_PORT`) |
| `--preset tiny\|small\|draft\|base\|medium\|large\|xl-8b` | розмір моделі з вбудованих пресетів |
| `--config configs/base.json` | архітектура з файлу (перекриває `--preset`) |
| `--checkpoint DIR`, `--draft-checkpoint DIR` | навчені ваги (`config.json`, `model.safetensors`, `tokenizer.json`) |
| `--quant f64\|f32\|bf16\|f16\|int8\|int4\|ternary` | точність ваг (за замовчуванням int8) |
| `--threads N` | скільки ядер CPU використовувати (за замовчуванням усі) |
| `--draft int4\|small`, `--spec-k` | draft-модель і довжина припущення для speculative decoding |
| `--max-new`, `--max-new-complex` | ліміт токенів для простих і складних запитів |
| `--memory-dir`, `--sessions-dir`, `--adapters-dir` | де лежать пам'ять, журнали сесій і LoRA-адаптери |
| `--online-lora` та `--lora-*` | онлайн-донавчання (див. нижче) |
| `--web` та `--searxng-url`, `--web-*` | доступ до інтернету через SearXNG (див. нижче) |

## Десктоп-чат без браузера (kerno-gui)

Окрема програма на egui/eframe (OpenGL, працює й на вбудованій графіці) у крейті `kerno-gui/`.
Уміє те саме, що веб-чат: діалог, діагностика під кожною відповіддю (роутер, пам'ять, speculative
decoding, early exit, MoE, стан), «Завершити сесію», «Стерти пам'ять», 👍/👎 і виправлення,
довготривала пам'ять, LoRA-адаптери з відкатом і параметри моделі.

```bash
cargo run --release -- --port 8080                 # сервер
cargo run --release -p kerno-gui                   # чат (за замовчуванням http://127.0.0.1:8080)
cargo run --release -p kerno-gui -- --server http://192.168.1.10:8080 --user bogdan
```

Адреса сервера, користувач, тайм-аут і тема задаються в «⚙ Налаштування» й зберігаються між запусками
(також `--server` або змінна `KERNO_SERVER`). Enter надсилає, Shift+Enter робить новий рядок.
На Linux потрібні системні `libxkbcommon-x11` і `libGL` (на звичайному робочому столі вони вже є).

## HTTP API

| Метод | Шлях | Що робить |
|---|---|---|
| GET | `/` | веб-чат |
| GET | `/api/info` | параметри моделі, розмір ваг, стан проти KV-кешу Transformer |
| POST | `/api/chat` | `{"user_id": "...", "message": "..."}` → відповідь і діагностика |
| POST | `/api/session/end` | `{"user_id": "..."}` → консолідація пам'яті, скидання стану |
| GET / DELETE | `/api/memory?user_id=...` | переглянути або стерти пам'ять |
| POST | `/api/feedback` | `{"user_id","turn_id","rating":1\|-1,"correction"?}` → оцінка відповіді |
| GET | `/api/adapters?user_id=...` | версії LoRA-адаптера користувача |
| POST | `/api/adapters/rollback` | відкат адаптера на попередню версію |
| POST | `/api/adapters/train` | запустити донавчання вручну |

Якщо запит пішов в інтернет, відповідь `/api/chat` містить поле `web` із запитом, знайденими сторінками
(`hits`) і використаними уривками (`passages`).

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
| `src/quant.rs` | Точність ваг: f64, f32, bf16, f16 (крейт `half`), int8 по рядках, int4 по групах із 32 з підбором порогу відсікання, тернарні {-1,0,+1} по 2 біти; SIMD-дружні ядра + `rayon` |
| `src/buf.rs`, `src/checkpoint.rs` | Ваги через mmap (`memmap2` + `bytemuck`) із safetensors, збереження квантизованих чекпойнтів |
| `src/hf.rs` | Transformer-ядро для готових моделей з Hugging Face: BitNet b1.58, Falcon3-1.58bit, Llama; шаблон чату, семплінг |
| `src/web.rs` | Пошук через SearXNG (`reqwest`), завантаження сторінок, HTML → текст (`scraper`), захист від SSRF |
| `src/sessions.rs`, `src/adapters.rs` | Журнали сесій, фільтр якості, версії LoRA-адаптерів і відкат |
| `src/train/` | Навчання на `candle`: BPE, претрейн, дистиляція, SFT, LoRA, тернарний STE |
| `src/pipeline.rs` | Повний цикл запиту + сесії користувачів |
| `src/main.rs`, `static/index.html` | Сервер axum/tokio, CLI clap, веб-чат |

Бібліотеки: `half` (f16/bf16), `rayon`, `memmap2`, `bytemuck`, `safetensors`, `tokenizers`, `candle` (навчання),
`reqwest`, `scraper`, `url`, `minijinja`, `rand`/`rand_distr`, `serde`/`serde_json`, `axum`, `tokio`, `tower-http`, `clap`, `tracing`, `anyhow`.

## Варіанти точності

`cargo run --release --example precision` порівнює всі варіанти на одній моделі (CPU, 69 токенів):

| Тип | Ваги | мс/токен | Відхилення від f32 | Збіг argmax |
|---|---|---|---|---|
| f64 | 24.6 МБ | 0.57 | 8e-7 | 69/69 |
| f32 | 12.4 МБ | 0.41 | 0 | 69/69 |
| bf16 | 6.3 МБ | 0.33 | 7e-2 | 65/69 |
| f16 | 6.3 МБ | 0.33 | 1e-2 | 68/69 |
| int8 | 3.4 МБ | 0.31 | 1.3e-1 | 58/69 |
| int4 | 2.1 МБ | 0.46 | 5.8e-1 | 22/69 |
| ternary | 1.1 МБ | 0.45 | 1.15 | 1/69 |

Тернарні ваги не можна отримати квантизацією звичайної моделі: її треба вчити одразу тернарною (див. нижче),
тому на цій невченій f32-моделі вони дають шум.

Активації між шарами завжди f32; для f64 у double йдуть множення і накопичення суми. Ембедінги лишаються f32.
f64 потрібен хіба що для навчання або перевірки чисельної стабільності: для інференсу він удвічі збільшує
пам'ять і нічого не дає. Генерація на CPU впирається в пропускну здатність пам'яті, тому менші ваги (bf16, f16, int8)
працюють швидше за f32, хоча розпаковуються програмно.

## Швидкість

- Ядра множення написано з 16 незалежними акумуляторами, тож компілятор векторизує їх у AVX2/AVX-512.
- Великі матриці рахуються паралельно по рядках через `rayon` (`--threads N`); дрібні лишаються в одному потоці.
- Speculative decoding адаптивний: якщо draft приймається рідше ніж у 30% випадків, він вимикається.
- `cargo run --release --example bench` міряє генерацію для всіх точностей.

Модель `small`, генерація, мс/токен, до і після оптимізацій: f64 0.90 → 0.75, f32 0.81 → 0.45, bf16 1.09 → 0.36,
f16 0.94 → 0.37, int8 0.94 → 0.34, int4 2.42 → 0.49, ternary 0.47. Повна відповідь у чаті: 547 → 86 мс.
Пресет `base` (148M параметрів) на 4 ядрах: 70–110 токенів/с.

GPU не потрібен: інференс і навчання розраховані на CPU. Збірка `--features cuda` існує лише для NVIDIA.

## Пресети, конфіги й mmap

```bash
cargo run --release --bin kerno-tools -- presets            # таблиця пресетів: параметри всього / активних
cargo run --release --bin kerno-tools -- info runs/sft      # що лежить у чекпойнті
cargo run --release --bin kerno-tools -- quantize runs/sft runs/sft-int8 --quant int8
cargo run --release -- --config configs/base.json           # архітектура з файлу
```

Готові конфіги лежать у `configs/*.json` (tiny … xl-8b, словник 32000). `xl-8b` має 7.7B параметрів, з яких
3.4B активні на токен.

Ваги читаються з `model.safetensors` через `mmap`: файл не копіюється в RAM, ОС підвантажує сторінки на вимогу,
а кілька процесів ділять одну копію. Якщо чекпойнт уже квантизований (`kerno-tools quantize`), сервер
використовує його без перерахунку. Імена тензорів: `.weight` (float), `.q8`/`.q8_scale`, `.q4`/`.q4_scale`,
`.t2`/`.t2_scale` (тернарні).

## Тернарні ваги (BitNet b1.58)

`--quant ternary` зберігає ваги SSM, експертів і уваги як {-1, 0, +1} по 2 біти плюс один масштаб на рядок.
Множення не потрібні: ядро лише додає й віднімає активації за бітовими масками. Роутер лишається f32,
голова й пам'ять int8.

Щоб тернарна модель була якісною, її треба вчити тернарною з самого початку. Для цього додайте
`"ternary": true` у `config.json` перед `kerno-train pretrain`: під час навчання ваги квантизуються на льоту,
а градієнти проходять крізь квантизацію через straight-through estimator (STE). Тест `tests/parity.rs`
перевіряє, що candle і сервер дають однакові логіти й для цього режиму.

## Готові моделі з Hugging Face (BitNet b1.58, Falcon3-1.58bit, Llama)

Поруч із гібридом є Transformer-ядро (`src/hf.rs`), яке запускає готові навчені моделі:

| Модель | Архітектура | Що особливого |
|---|---|---|
| `microsoft/bitnet-b1.58-2B-4T` | `BitNetForCausalLM` | тернарні ваги, ReLU², sub-norm перед `o_proj` і `down_proj` |
| `tiiuae/Falcon3-1B/3B/7B/10B-Instruct-1.58bit` | `LlamaForCausalLM` + `quant_method: bitnet` | тернарні ваги, SiLU |
| будь-яка Llama-подібна модель у bf16/f16/f32 | `LlamaForCausalLM` | без квантизації (звичайний RoPE, без rope_scaling) |

```bash
pip install -U huggingface_hub
hf download microsoft/bitnet-b1.58-2B-4T --local-dir models/bitnet-2b   # ~1.2 ГБ
cargo run --release -- --hf-model models/bitnet-2b --system "Ти корисний помічник."
```

Сервер, чат, пам'ять, SearXNG і журнал оцінок працюють так само. Факти з пам'яті та знайдені в
інтернеті уривки додаються текстом до запиту (у Transformer немає cross-attention на memory tokens).
K/V попередніх реплік беруться з кешу, тож модель перераховує лише нове повідомлення.
LoRA-донавчання, speculative decoding і early exit у цьому режимі вимкнені: вони є лише в гібриді.

Як і в `transformers`, ваги шарів тернарні {-1, 0, +1} з одним масштабом на тензор, а активації перед
кожним лінійним шаром квантизуються до int8 на токен. Тому множення цілочисельне: AVX2-ядро
розпаковує 2-бітові коди зсувом і маскою та обробляє 32 ваги за інструкцію (без AVX2 працює
скалярне ядро). Упаковані ваги один раз перепаковуються при завантаженні (~0.5 ГБ для 2B),
а ембедінги й `lm_head` читаються прямо з файлу через mmap.

| Параметр | За замовчуванням | Що робить |
|---|---|---|
| `--hf-model DIR` | | тека з `config.json`, `*.safetensors`, `tokenizer.json` (або `KERNO_HF_MODEL`; `--checkpoint` з HF-текою теж працює) |
| `--system "…"` | немає | системний промпт |
| `--temperature`, `--top-p`, `--top-k` | 0.6, 0.9, 40 | семплінг (`--temperature 0` — жадібно) |
| `--repetition-penalty` | 1.1 | штраф за повтори останніх 64 токенів |
| `--hf-max-new` | 512 | максимум токенів у відповіді |
| `--hf-scale auto\|multiply\|divide` | auto | як читати `weight_scale` (у `transformers` BitLinear ділить на нього, AutoBitLinear множить) |

Шаблон чату береться з `tokenizer_config.json` і рендериться `minijinja`, як `apply_chat_template`.

Швидкість на модельному чекпойнті розміру bitnet-b1.58-2B (2.2B параметрів, випадкові ваги того ж
формату; `cargo run --release --example hf_bench -- models/bitnet-2b`), 4 ядра Xeon з AVX2:
генерація 11–12 токенів/с (80–90 мс/токен), prefill 40–50 токенів/с. Генерація впирається в пропускну
здатність пам'яті: 0.5 ГБ ваг на кожен токен. На десктопі з DDR5 вона буде вищою.

Правильність перевіряє `tests/hf.rs`: крихітні чекпойнти у форматі HF (BitNet, Llama + bitnet як у
Falcon3, звичайна Llama) порівнюються з еталоном на numpy, написаним рядок у рядок за кодом
`transformers` (`scripts/make_hf_fixture.py`). Розбіжність логітів ~1e-6. На справжніх вагах з
Hugging Face я модель не запускав: із середовища розробки huggingface.co недоступний.

## Доступ до інтернету (SearXNG)

Роутер визначає, коли потрібен пошук: слова «знайди», «в інтернеті», «новини», «курс», «погода» тощо, або
посилання в повідомленні. Тоді сервер шукає через SearXNG, завантажує перші сторінки, витягує текст,
вибирає найближчі до запиту уривки й подає їх моделі як memory tokens. Джерела показуються в чаті під відповіддю.

SearXNG — це локальний метапошук, який сам опитує Google, Bing, DuckDuckGo та інші. Ключі API не потрібні.

**1. Підняти SearXNG у Docker.** Створіть `searxng/settings.yml`:

```yaml
use_default_settings:
  engines:
    keep_only: [google, bing, duckduckgo, wikipedia]
search:
  formats: [html, json]      # json обов'язковий, інакше SearXNG відповідає 403
server:
  secret_key: "змініть-на-випадковий-рядок"   # наприклад: openssl rand -hex 32
  limiter: false             # локальний доступ без обмеження частоти
```

```bash
docker run -d --name searxng --restart unless-stopped \
  -p 127.0.0.1:8888:8080 -v "$PWD/searxng:/etc/searxng" searxng/searxng
curl -s 'http://127.0.0.1:8888/search?q=rust&format=json' | head -c 300   # перевірка
```

Google іноді показує капчу при частих запитах; тоді результати приходять з інших рушіїв, а пошук не ламається.

**2. Запустити Kerno з доступом до інтернету:**

```bash
cargo run --release -- --web --searxng-url http://127.0.0.1:8888
```

| Параметр | За замовчуванням | Що робить |
|---|---|---|
| `--searxng-url` | `http://127.0.0.1:8888` | адреса SearXNG (або `KERNO_SEARXNG_URL`) |
| `--web-results` | 5 | скільки результатів пошуку брати |
| `--web-pages` | 2 | скільки сторінок завантажувати повністю |
| `--web-timeout` | 10 | тайм-аут, секунди |
| `--web-language` | uk | мова пошуку |
| `--web-engines` | (усі з settings.yml) | наприклад `google,wikipedia` |
| `--web-allow-private` | вимкнено | дозволити адреси локальної мережі (за замовчуванням блокуються від SSRF) |

Сторінки обмежені 2 МБ і лише текстовими типами. Модель не навчена, тому поки що вона не переказує знайдене
зв'язним текстом, але уривки й джерела видно в чаті та у відповіді API.

## Чесно про обмеження

- **Модель не навчена.** Увесь код навчання є (`kerno-train`, див. нижче), але саме навчання треба запустити
  на своєму корпусі.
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
