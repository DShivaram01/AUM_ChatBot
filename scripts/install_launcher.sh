#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
APP_ID=AUM_Chatbot.desktop
APPS_DIR="${XDG_DATA_HOME:-$HOME/.local/share}/applications"

mkdir -p "$APPS_DIR"
cat > "$APPS_DIR/$APP_ID" <<EOF
[Desktop Entry]
Type=Application
Name=AUM Chatbot
Comment=AUM Research + Housing Chatbot
Exec=bash "$ROOT/scripts/launch_chatbot.sh"
Icon=$ROOT/desktop/client/aum_chatbot_final_logo.png
Terminal=false
Categories=Education;
StartupWMClass=aum-chatbot-client
EOF
chmod +x "$APPS_DIR/$APP_ID"
command -v update-desktop-database >/dev/null && update-desktop-database "$APPS_DIR" 2>/dev/null || true
echo "Installed $APPS_DIR/$APP_ID -> $ROOT"

if command -v gsettings >/dev/null && favorites=$(gsettings get org.gnome.shell favorite-apps 2>/dev/null); then
  case "$favorites" in
    *"'$APP_ID'"*) echo "Already pinned to the dock." ;;
    "@as []"|"[]") gsettings set org.gnome.shell favorite-apps "['$APP_ID']" && echo "Pinned to the dock." ;;
    *) gsettings set org.gnome.shell favorite-apps "${favorites%]}, '$APP_ID']" && echo "Pinned to the dock." ;;
  esac
else
  echo "No GNOME dock found; open 'AUM Chatbot' from the applications menu instead."
fi

ENV_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/aum-chatbot/env"
[ -f "$ENV_FILE" ] || echo "Optional: put GOOGLE_SHEETS_WEBHOOK_URL=... in $ENV_FILE so feedback reaches the Google Sheet (see README)."
