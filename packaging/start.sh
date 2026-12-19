#!/usr/bin/env bash
# Запуск Kerno: сервер у фоні + вікно чату. Закрили вікно — сервер (і SearXNG) зупиняються.
# Параметри передаються серверу: ./start.sh --threads 6
set -uo pipefail
cd "$(dirname "$(readlink -f "$0")")"

PORT="${KERNO_PORT:-8080}"
mkdir -p data
./kerno --settings kerno.toml --port "$PORT" "$@" > >(tee -a data/server.log) 2>&1 &
SERVER=$!
stop() { kill "$SERVER" 2>/dev/null && wait "$SERVER" 2>/dev/null; }
trap stop EXIT INT TERM

echo "Чекаю, поки сервер завантажить модель (журнал: data/server.log)…"
for _ in $(seq 1 600); do
    if ! kill -0 "$SERVER" 2>/dev/null; then
        echo "Сервер завершився з помилкою, подивіться data/server.log" >&2
        exit 1
    fi
    if (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; then
        break
    fi
    sleep 0.5
done

./kerno-gui --server "http://127.0.0.1:$PORT"
