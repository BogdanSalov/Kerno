#!/usr/bin/env bash
# Лише сервер Kerno. Чат: http://127.0.0.1:8080 у браузері або ./kerno-gui.
# Налаштування — у kerno.toml поруч; додаткові параметри передаються далі: ./server.sh --threads 6
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
exec ./kerno --settings kerno.toml "$@"
