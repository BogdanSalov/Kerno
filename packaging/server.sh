#!/usr/bin/env bash
# Лише сервер Kerno. Чат: http://127.0.0.1:8080 у браузері або ./kerno-gui.
# Налаштування — у kerno.toml поруч; додаткові параметри передаються далі: ./server.sh --threads 6
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
. ./common.sh

# Другий сервер завантажив би ще одну копію моделі й лише тоді виявив би, що порт зайнято.
if service_active; then
    echo "Kerno вже працює через автозапуск. Стан: ./autostart.sh --status, вимкнути: ./autostart.sh --remove" >&2
    exit 1
fi
exec ./kerno --settings kerno.toml "$@"
