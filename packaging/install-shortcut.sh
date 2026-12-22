#!/usr/bin/env bash
# Додає Kerno з іконкою до меню програм (Linux). Якщо перенесли теку Kerno, запустіть ще раз.
# Прибрати з меню: ./install-shortcut.sh --remove
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

APPS="${XDG_DATA_HOME:-$HOME/.local/share}/applications"
# Ім'я файлу збігається з app_id вікна kerno-gui: за ним Wayland знаходить іконку вікна.
FILE="$APPS/kerno-gui.desktop"

if [ "${1:-}" = "--remove" ]; then
    rm -f "$FILE"
    echo "Kerno прибрано з меню програм."
    exit 0
fi

# Спецсимволи в шляху екрануються двічі: для аргументу Exec у лапках і для самого файлу .desktop.
exec_path=$(printf '%s' "$PWD/start.sh" | sed -e 's/[\\"`$]/\\&/g' -e 's/\\/\\\\/g' -e 's/%/%%/g')
icon_path=$(printf '%s' "$PWD/kerno.png" | sed 's/\\/\\\\/g')

mkdir -p "$APPS"
cat > "$FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Kerno
Comment=Чат і агент Kerno
Exec="$exec_path"
Icon=$icon_path
Terminal=false
Categories=Utility;
StartupWMClass=kerno-gui
EOF
echo "Kerno додано до меню програм."
