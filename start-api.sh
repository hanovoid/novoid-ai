#!/usr/bin/env bash
# start-api.sh — Khởi động API server cho OpenCode (pure-Rust, zero external crates)

set -euo pipefail

cd "$(dirname "$0")"

export HF_TOKEN="${HF_TOKEN:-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}"
export HF_REPO="${HF_REPO:-hanovoid/novoid-qwen3-q4-0}"
export NOVOID_API_ADDR="${NOVOID_API_ADDR:-127.0.0.1:8000}"
export NOVOID_THINK="${NOVOID_THINK:-1}"   # /think bật mặc định
export NOVOID_MAX_TOKENS="${NOVOID_MAX_TOKENS:-256}"

BIN="./target/release/novoid-api"

if [ ! -x "$BIN" ]; then
  echo "[start-api] Binary chưa tồn tại, đang build…"
  cargo build --release --bin novoid-api
fi

echo "[start-api] Đang khởi động API tại http://$NOVOID_API_ADDR"
echo "[start-api] NOVOID_THINK=$NOVOID_THINK (mặc định bật)"
echo "[start-api] Nhấn Ctrl+C để dừng server"

exec "$BIN"