#!/usr/bin/env bash
# ==============================================================================
# Configure Optional X11 Boot Autostart (10s Boot Delay) for Rosmaster M1 Workbench
# Usage: ./setup_autostart.sh [enable|disable|status]
# ==============================================================================
set -e

WS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
AUTO_DIR="$HOME/.config/autostart"
DESKTOP_FILE="$AUTO_DIR/m1_web_exhibition.desktop"
ACTION="${1:-enable}"

case "$ACTION" in
  enable)
    mkdir -p "$AUTO_DIR"
    cat > "$DESKTOP_FILE" <<EOF
[Desktop Entry]
Type=Application
Name=Rosmaster M1 Exhibition Workbench
Comment=Auto-start Plan A Workbench 10s after boot
Exec=bash -c 'BOOT_DELAY_SEC=10 exec "$WS_DIR/start_web_exhibition.sh" > /tmp/web_exhibition.log 2>&1'
Terminal=false
Hidden=false
X-GNOME-Autostart-enabled=true
EOF
    chmod 644 "$DESKTOP_FILE"
    echo "[Autostart] ENABLED -> $DESKTOP_FILE (BOOT_DELAY_SEC=10)"
    ;;
  disable)
    rm -f "$DESKTOP_FILE"
    echo "[Autostart] DISABLED (removed $DESKTOP_FILE)"
    ;;
  status)
    if [ -f "$DESKTOP_FILE" ]; then
      echo "[Autostart] ENABLED: $DESKTOP_FILE"
      cat "$DESKTOP_FILE"
    else
      echo "[Autostart] DISABLED"
    fi
    ;;
  *)
    echo "Usage: $0 [enable|disable|status]" >&2
    exit 1
    ;;
esac
