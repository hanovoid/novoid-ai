#!/usr/bin/env bash
# install-opencode.sh — Cài đặt opencode.json vào ~/.config/opencode/opencode.json

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
SRC="$SCRIPT_DIR/opencode.json"
DEST_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
DEST="$DEST_DIR/opencode.json"

if [ ! -f "$SRC" ]; then
  echo "[install-opencode] Không tìm thấy $SRC" >&2
  exit 1
fi

mkdir -p "$DEST_DIR"

if [ -f "$DEST" ]; then
  BACKUP="$DEST.bak.$(date +%Y%m%d%H%M%S)"
  cp "$DEST" "$BACKUP"
  echo "[install-opencode] Đã sao lưu cấu hình cũ sang: $BACKUP"
fi

cp "$SRC" "$DEST"
echo "[install-opencode] Đã cài đặt: $DEST"
echo ""
echo "Bước tiếp theo:"
echo "  1. Chạy API server : ./start-api.sh"
echo "  2. Mở OpenCode     : opencode"
