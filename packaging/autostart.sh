#!/usr/bin/env bash
# Сервер Kerno працює завжди: стартує разом із комп'ютером, ще до входу в систему, і перезапускається після збою.
#   ./autostart.sh             увімкнути (або застосувати зміни в kerno.toml)
#   ./autostart.sh --lan       те саме з параметрами сервера; вони збережуться
#   ./autostart.sh --status    чи працює, адреса й код для телефона
#   ./autostart.sh --remove    вимкнути
# Якщо перенесли теку Kerno, запустіть ще раз. Інший порт: KERNO_PORT=8081 ./autostart.sh
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
. ./common.sh

fail() { echo "$*" >&2; exit 1; }

show_address() {
    local info urls code remote
    info=$(kerno_get /api/pairing || true)
    urls=$(grep -o '"http://[^"]*"' <<< "$info" | tr -d '"' || true)
    code=$(sed -n 's/.*"code":"\([^"]*\)".*/\1/p' <<< "$info")
    echo "На цьому комп'ютері: http://127.0.0.1:$PORT"
    remote=$(sed -n 's/.*"remote":{[^}]*"url":"\([^"]*\)".*/\1/p' <<< "$info")
    if [ -n "$code" ]; then
        [ -z "$remote" ] || echo "З інтернету: $remote"
        [ -z "$urls" ] || echo "З телефона: ${urls//$'\n'/, }"
        echo "Код доступу: $code (QR-код: у вебчаті кнопка «Телефон»)"
    else
        echo "Телефон не під'єднається: мережевий режим вимкнено. Увімкнути: ./autostart.sh --lan"
    fi
}

command -v systemctl >/dev/null || fail "Автозапуск працює через systemd, а його в цій системі немає."
systemctl --user show-environment >/dev/null 2>&1 ||
    fail "Служби користувача systemd недоступні. Запустіть цю команду зі свого облікового запису, без sudo."
USER_NAME=$(id -un)
LINGER_MARK="# linger увімкнув autostart.sh"

case "${1:-}" in
--remove)
    linger_ours=$(grep -cxF "$LINGER_MARK" "$UNIT" 2>/dev/null || true)
    systemctl --user disable --now "$SERVICE" 2>/dev/null || true
    rm -f "$UNIT"
    systemctl --user daemon-reload
    [ "${linger_ours:-0}" = 0 ] || loginctl disable-linger "$USER_NAME" 2>/dev/null || true
    echo "Автозапуск вимкнено, сервер зупинено. Запускати вручну: ./start.sh або ./server.sh"
    exit 0
    ;;
--status)
    if ! [ -f "$UNIT" ]; then
        echo "Автозапуск не налаштовано. Увімкнути: ./autostart.sh"
    elif ! service_active; then
        echo "Автозапуск налаштовано, але сервер не працює. Останні записи журналу:"
        service_log
        exit 1
    elif kerno_running; then
        echo "Kerno працює."
        show_address
    else
        echo "Kerno завантажує модель. Журнал: journalctl --user -u kerno -f"
    fi
    exit 0
    ;;
esac

for arg in "$@"; do
    case "$arg" in
    -p* | --port | --port=*) fail "Порт задають так: KERNO_PORT=8081 ./autostart.sh" ;;
    --new-access-code) fail "Код змінився б після кожного запуску. Створіть його один раз: ./autostart.sh --remove, потім ./server.sh --lan --new-access-code" ;;
    *$'\n'*) fail "Параметри не можуть містити перенесення рядка." ;;
    esac
done
if ! service_active && kerno_running; then
    fail "Kerno вже запущено вручну. Закрийте його вікно або зупиніть server.sh (Ctrl+C) і повторіть."
fi

# Символи, особливі для systemd: % усюди, а в аргументах у лапках ще й \ " $.
percent() { printf '%s' "${1//%/%%}"; }
quote() { printf '"%s"' "$(percent "$1" | sed 's/[\\"]/\\&/g')"; }
exec_start="$(quote "$PWD/kerno") --settings kerno.toml"
for arg in "$@"; do
    arg=$(quote "$arg")
    exec_start+=" ${arg//\$/\$\$}"
done

mark=""
if grep -qxF "$LINGER_MARK" "$UNIT" 2>/dev/null; then
    mark=$LINGER_MARK
fi
# Linger запускає служби користувача разом із системою, а не після входу.
if [ "$(loginctl show-user "$USER_NAME" -p Linger --value 2>/dev/null)" != yes ]; then
    if loginctl enable-linger "$USER_NAME" 2>/dev/null; then
        mark=$LINGER_MARK
    else
        echo "Увага: сервер стартуватиме лише після входу в систему. Щоб стартував одразу: sudo loginctl enable-linger $USER_NAME" >&2
    fi
fi

mkdir -p "$(dirname "$UNIT")"
# PATH зберігаємо, бо служби його не успадковують, а агент запускає cargo, python та інші програми користувача.
# OOMPolicy: якщо пам'яті забракло збірці, яку запустив агент, сервер має працювати далі.
# KillMode=mixed: сервер сам зупиняє SearXNG.
cat > "$UNIT" <<UNIT_END
# Створив autostart.sh; повторний запуск перезапише цей файл.
$mark
[Unit]
Description=Kerno
StartLimitIntervalSec=600
StartLimitBurst=4

[Service]
Type=exec
WorkingDirectory=$(percent "$PWD")
ExecStart=$exec_start
Environment=KERNO_PORT=$PORT
Environment=NO_COLOR=1
Environment=$(quote "PATH=$PATH")
Restart=on-failure
RestartSec=5
KillMode=mixed
TimeoutStopSec=30
OOMPolicy=continue

[Install]
WantedBy=default.target
UNIT_END

systemctl --user daemon-reload
systemctl --user enable --quiet "$SERVICE"
systemctl --user reset-failed "$SERVICE" 2>/dev/null || true
systemctl --user restart "$SERVICE" || { service_log >&2; fail "Не вдалося запустити службу Kerno."; }
echo "Автозапуск увімкнено. Чекаю, поки сервер завантажить модель…"
if ! wait_for_service; then
    service_log >&2
    fail "Сервер завершився з помилкою (журнал вище). Виправте її й повторіть або вимкніть автозапуск: ./autostart.sh --remove"
fi
echo "Kerno працює."
show_address
