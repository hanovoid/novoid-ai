#!/usr/bin/env bash
# start-api.sh — Build (nếu cần) và khởi chạy Novoid AI OpenAI-compatible HTTP Server

set -euo pipefail

cd "$(dirname "$0")"

export NOVOID_API_ADDR="${NOVOID_API_ADDR:-127.0.0.1:8000}"
export NOVOID_CTX="${NOVOID_CTX:-4096}"
export NOVOID_MAX_TOKENS="${NOVOID_MAX_TOKENS:-1024}"
export NOVOID_THINK="${NOVOID_THINK:-1}"

BIN="./target/release/novoid-api"

if [ ! -x "$BIN" ]; then
  echo "[start-api] Chưa có binary release, đang build novoid-api..."
  cargo build --release --bin novoid-api
fi

echo "[start-api] Đang khởi động Novoid AI API tại http://$NOVOID_API_ADDR/v1"
echo "[start-api] NOVOID_THINK=$NOVOID_THINK | NOVOID_CTX=$NOVOID_CTX | NOVOID_MAX_TOKENS=$NOVOID_MAX_TOKENS"
echo "[start-api] Nhấn Ctrl+C để dừng server"

exec "$BIN" "$@"
