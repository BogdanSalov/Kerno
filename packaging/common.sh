# Спільне для start.sh, server.sh, autostart.sh і update.sh; окремо не запускається.
# shellcheck shell=bash

SERVICE=kerno.service
UNIT="${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user/$SERVICE"

# Порт: KERNO_PORT, інакше той, з яким налаштовано автозапуск, інакше 8080.
PORT="${KERNO_PORT:-}"
if [ -z "$PORT" ] && [ -f "$UNIT" ]; then
    PORT=$(sed -n 's/^Environment=KERNO_PORT=//p' "$UNIT")
fi
PORT="${PORT:-8080}"

service_active() {
    systemctl --user is-active --quiet "$SERVICE" 2>/dev/null
}

# Тіло відповіді сервера на GET. Без curl: в Ubuntu його за замовчуванням немає.
kerno_get() {
    (
        exec 3<>"/dev/tcp/127.0.0.1/$PORT"
        printf 'GET %s HTTP/1.1\r\nHost: 127.0.0.1:%s\r\nConnection: close\r\n\r\n' "$1" "$PORT" >&3
        timeout 5 cat <&3 | sed '1,/^\r$/d'
    ) 2>/dev/null
}

# Чи відповідає на порту саме Kerno.
kerno_running() {
    [[ "$(kerno_get /api/hello)" == *'"app":"kerno"'* ]]
}

# Чекає, поки сервер завантажить модель; помилка, якщо служба за цей час зупинилась.
wait_for_service() {
    until kerno_running; do
        service_active || return 1
        sleep 0.5
    done
}

service_log() {
    journalctl --user -u "$SERVICE" -n "${1:-20}" --no-pager -o cat 2>/dev/null
}
