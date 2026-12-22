#!/usr/bin/env bash
# Оновлення однією командою: git pull, збірка й перезапуск сервера.
# kerno.toml, models/, data/ і projects/ не змінюються. Поки триває збірка, Kerno працює; якщо вона не вдалася,
# лишається стара версія. Параметри передаються cargo dist і запам'ятовуються: ./update.sh --no-android
set -euo pipefail

fail() { echo "$*" >&2; exit 1; }

# Усе у функції, щоб bash прочитав скрипт до того, як збірка замінить цей файл.
main() {
    cd "$(dirname "$(readlink -f "$0")")"
    . ./common.sh

    local source=()
    [ ! -f .source ] || mapfile -t source < .source
    local repo="${source[0]:-}" built="${source[1]:-}"
    [ -n "$repo" ] && [ -f "$repo/packaging/update.sh" ] ||
        fail "Не знайдено репозиторій Kerno${repo:+ ($repo)}. Зберіть один раз із нього: cargo dist --out \"$PWD\""
    command -v cargo >/dev/null || PATH="$HOME/.cargo/bin:$PATH"
    command -v cargo >/dev/null || fail "Не знайдено cargo. Встановіть Rust: https://rustup.rs"

    echo "Завантажую зміни в $repo…"
    git -C "$repo" pull --ff-only ||
        fail "git pull не вдався, причина вище. Kerno не змінено. Якщо гілку вже видалено: git -C \"$repo\" switch main"

    local now
    now=$(git -C "$repo" describe --always --dirty --abbrev=40 '--exclude=*')
    if [ $# -eq 0 ] && [ "$now" = "$built" ] && [[ "$now" != *-dirty ]]; then
        echo "Встановлено останню версію."
    else
        [[ ! "$built" =~ ^[0-9a-f]{40}$ ]] || git -C "$repo" log --oneline --no-merges --max-count=20 "$built..HEAD" 2>/dev/null || true
        # Каталог важливий: псевдонім dist і прапорці збірки cargo бере з .cargo/config.toml репозиторію.
        (cd "$repo" && cargo dist --out "$OLDPWD" "${source[@]:2}" "$@") ||
            fail "Збірка не вдалася, причина вище. Сервер працює, як і раніше."
    fi

    # Оновлення зі сторінки керування: сервер перезапуститься сам і повернеться до старої версії, якщо нова не працює.
    [ -z "${KERNO_NO_RESTART:-}" ] || return 0

    if ! service_active; then
        if kerno_running; then
            echo "Kerno запущено вручну: закрийте й відкрийте його знову, щоб запрацювала нова версія."
        fi
        return
    fi
    # Збірка замінює файл, тож у старого процесу він позначений як видалений.
    local pid
    pid=$(systemctl --user show "$SERVICE" -p MainPID --value)
    if [[ "$(readlink "/proc/$pid/exe")" != *" (deleted)" ]]; then
        return
    fi
    if busy; then
        echo "Kerno саме відповідає. Перезапущу, щойно закінчить (не чекати: Ctrl+C, потім systemctl --user restart kerno)…"
        while busy; do sleep 2; done
    fi
    echo "Перезапускаю сервер…"
    systemctl --user restart "$SERVICE"
    if ! wait_for_service; then
        service_log >&2
        fail "Нова версія не запустилася, журнал вище."
    fi
    echo "Готово: Kerno оновлено, сервер працює. Відкрите вікно Kerno перезапустіть."
}

busy() {
    [[ "$(kerno_get /api/activity)" =~ \"active\":[1-9] ]]
}

main "$@"; exit
