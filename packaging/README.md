# Kerno — готова програма

У цій теці все, що потрібно для роботи, крім моделей.

```
kerno           сервер (модель, пам'ять, агент, пошук в інтернеті, веб-чат)
kerno-gui       вікно чату
kerno-tools     службові команди (квантизація, перевірка чекпойнтів)
kerno.toml      налаштування
configs/        архітектури моделей Kerno
models/         сюди кладуть моделі (порожня)
projects/       проєкти: у чаті вводять назву, а теку тут створює сервер
data/           пам'ять, сесії, адаптери, SearXNG (створюється сама)
start.sh        запуск сервера й вікна чату
install-shortcut.sh  додає Kerno з іконкою до меню програм
server.sh       лише сервер (чат у браузері на http://127.0.0.1:8080)
kerno-android.apk  додаток для телефону (якщо під час збірки була Android Studio)
```

## 1. Моделі

Кожна модель — окрема підтека `models/`:

- модель з Hugging Face (тека з `config.json`, `*.safetensors`, `tokenizer.json`), наприклад
  `models/bitnet-b1.58-2B-4T/`;
- чекпойнт Kerno від `kerno-train` (`config.json` + `model.safetensors`).

Модель вибирається у вікні чату, а щоб вона вантажилась одразу, впишіть у `kerno.toml`:
`default_model = "bitnet-b1.58-2B-4T"`.

## 2. Запуск

```bash
./start.sh                # сервер + вікно чату; закрили вікно — все зупинилось
./server.sh               # лише сервер; Ctrl+C зупиняє його разом із SearXNG
./install-shortcut.sh     # додати Kerno до меню програм (--remove — прибрати)
./start.sh --lan          # відкрити й для телефона в тій самій мережі: наведіть камеру на QR-код
./start.sh --threads 6    # будь-які параметри сервера (./kerno --help)
```

## 3. Пошук в інтернеті

Увімкнено в `kerno.toml` (`[web] enabled = true`). Сервер сам запускає SearXNG і зупиняє його на виході:

- при першому запуску SearXNG ставиться в `data/searxng/venv` (1–3 хвилини, потрібен інтернет);
  чат працює й у цей час, а пошук запрацює, щойно в журналі з'явиться «SearXNG: готовий»;
- потрібні `python3` і модуль `venv`: `sudo apt install python3 python3-venv` (Debian/Ubuntu),
  `sudo dnf install python3` (Fedora), `sudo pacman -S python` (Arch);
- якщо Python не підійшов, а Docker є, SearXNG запуститься в Docker;
- конфіг `data/searxng/settings.yml` генерується сам (Google, Bing, DuckDuckGo, Вікіпедія, JSON);
  рушії змінюються в `kerno.toml`: `engines = ["google", "wikipedia"]`;
- журнали: `data/searxng/install.log` (встановлення) і `data/searxng/searxng.log` (робота);
- перевстановити SearXNG: видаліть `data/searxng/venv` і запустіть сервер знову;
- щоб використовувати власний SearXNG, задайте `searxng = "off"` і його адресу в `searxng_url`.

Google іноді показує капчу при частих запитах; тоді результати приходять з інших рушіїв.

## 4. Оновлення

Нову версію збирають у репозиторії командою `cargo dist` і копіюють бінарники поверх цієї теки.
`kerno.toml`, `models/`, `data/` і `projects/` при цьому не змінюються.
