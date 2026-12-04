<div align="center">

# ⚡ Novoid AI

**Engine chạy LLM thuần Rust (zero external crates) — nhúng trực tiếp mô hình Qwen3 `.asmbin` vào binary thực thi, hỗ trợ chat tiếng Việt, mặc định bật suy luận `<think>` và tích hợp sẵn OpenAI-compatible HTTP API cho OpenCode.**

[![Rust](https://img.shields.io/badge/Rust-2021-000000?style=for-the-badge&logo=rust&logoColor=white)](https://www.rust-lang.org/)
[![Zero Dependencies](https://img.shields.io/badge/Dependencies-Zero_External_Crates-10B981?style=for-the-badge)](Cargo.toml)
[![SIMD](https://img.shields.io/badge/CPU-AVX2_%2B_FMA_%2B_F16C-4f46e5?style=for-the-badge)](src/q8.rs)
[![OpenAI API](https://img.shields.io/badge/API-OpenAI_Compatible-0F172A?style=for-the-badge)](src/bin/novoid-api.rs)

</div>

---

## 🏗️ Kiến trúc hoạt động

```mermaid
flowchart LR
    User["👤 Người dùng / OpenCode"] -->|"CLI Chat / One-shot"| CLI["⚡ novoid-ai<br/>Pure-Rust LLM.ASM Runner"]
    User -->|"OpenAI API (opencode.json)"| API["🌐 novoid-api (:8000)<br/>In-RAM HTTP/1.1 Server (SSE)"]
    CLI --> Engine["🧠 novoid_ai Core<br/>Engine • Q8/Q4 SIMD • BPE • mmap"]
    API --> Engine
    Engine -->|"Zero-copy mmap / MADV_HUGEPAGE"| Model["📦 .asmbin Model (Q4_0 / Q8_0)"]
```

* **Lõi `novoid_ai` (`src/lib.rs`, `src/engine.rs`, `src/q8.rs`, `src/asmbin.rs`, `src/tokenizer.rs`, `src/pretok.rs`):**
  * Viết hoàn toàn bằng **Rust `std` (không dùng crate ngoài)**, tối ưu riêng cho CPU `x86_64` với các kernel **`AVX2 + FMA + F16C`** (`dot_row_q8_avx2`, `dot_row_q4_0_avx2`, `quantize_into_avx2`) và fallback scalar.
  * Tự cài đặt **Qwen3 Transformer** (RMSNorm, QK-Norm, RoPE, Grouped-Query Attention với KV-cache, SwiGLU), batched prefill (tối đa 32 token/lần) và `ThreadPool` lock-free spin-then-park tự nhận diện số nhân vật lý.
  * Tự cài đặt **pre-tokenizer & BPE tokenizer** đọc trực tiếp từ `.asmbin` cùng `StreamDecoder` ghép UTF-8 đa byte không vỡ dấu tiếng Việt, kết hợp bộ lọc **anti-CJK** chặn ký tự tiếng Trung.
* **Binary CLI `novoid-ai` (`src/main.rs`):**
  * Hỗ trợ **tự nhúng model** (`--embed`) vào cuối file thực thi ELF kèm trailer 32-byte `NOVOID_ASMBIN_V1`. Khi chạy, binary nạp payload từ `/proc/self/exe` vào vùng nhớ anonymous `MADV_HUGEPAGE`.
  * Chạy không tham số sẽ mở ngay **chat tương tác tiếng Việt** giữ KV-cache nhiều lượt, mặc định bật `<think>`.
* **HTTP Server `novoid-api` (`src/bin/novoid-api.rs`):**
  * Server HTTP/1.1 thuần `std::net::TcpListener`, giữ sẵn model & `Engine` trong RAM, cung cấp `GET /health`, `GET /v1/models` và `POST /v1/chat/completions` (hỗ trợ cả `stream: false` lẫn `stream: true` SSE).

---

## 📂 Cấu trúc Repository

```text
novoid-ai/
├── Cargo.toml              # Crate manifest (zero external dependencies, LTO thin)
├── build.rs                # Tự động tải model từ HF (nếu có HF_TOKEN/HF_REPO) & embed khi release
├── opencode.json           # Cấu hình OpenCode trỏ trực tiếp tới Novoid AI API (http://127.0.0.1:8000/v1)
├── install-opencode.sh     # Script cài đặt opencode.json vào ~/.config/opencode/opencode.json
├── start-api.sh            # Script build (nếu cần) và khởi chạy novoid-api
├── .cargo/config.toml      # Cấu hình rustflags (-C target-cpu=native)
└── src/
    ├── lib.rs              # Export module lõi, sampler (Top-K/Top-P), prompt builder & DEFAULT_SYSTEM_PROMPT
    ├── main.rs             # CLI chat tương tác, one-shot (-p) & model embedder (--embed)
    ├── asmbin.rs           # Zero-copy mmap / MADV_HUGEPAGE .asmbin loader & ELF embedder
    ├── engine.rs           # Qwen3 Transformer forward pass, batched prefill & KV-cache
    ├── q8.rs               # Kernel SIMD AVX2+FMA+F16C (Q8_0 / Q4_0) & lock-free ThreadPool
    ├── tokenizer.rs        # BPE encoder/decoder đọc từ .asmbin, anti-CJK mask & StreamDecoder
    ├── pretok.rs           # Pure-Rust Qwen3 Unicode pre-tokenizer
    └── bin/
        └── novoid-api.rs   # OpenAI-compatible HTTP/1.1 server (in-RAM, hỗ trợ SSE streaming)
```

---

## ✨ Tính năng & Lệnh hỗ trợ

| Thành phần | Chức năng chính | Mặc định |
| :--- | :--- | :--- |
| **Chat CLI (`novoid-ai`)** | Giao diện chat tiếng Việt nhiều lượt giữ KV-cache (`/think`, `/nothink`, `/clear`, `/temp`, `/system`, `/cjk`, `/quit`) | `think=ON`, `anti-CJK=ON`, `ctx=4096`, `temp=0.2` |
| **One-shot (`-p`)** | Chạy nhanh một prompt rồi thoát (`./novoid-ai -p "Câu hỏi" -n 256`) | `max_tokens=1024` |
| **Embedder (`--embed`)** | Nhúng trực tiếp file `.asmbin` vào binary ELF để chạy độc lập | Trailer `NOVOID_ASMBIN_V1` |
| **HTTP API (`novoid-api`)** | `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (streaming SSE & non-stream) | `127.0.0.1:8000`, `think=ON` |

---

## 🔌 Kết nối với OpenCode

1. **Khởi động API Server bằng `start-api.sh`:**
   ```bash
   ./start-api.sh
   ```
   *(Server sẽ lắng nghe tại `http://127.0.0.1:8000/v1`, giữ sẵn model trong RAM và bật `<think>` mặc định. Có thể tắt `<think>` bằng `NOVOID_THINK=0 ./start-api.sh`.)*

2. **Cài đặt cấu hình `opencode.json` và chạy OpenCode:**
   ```bash
   # Cài đặt opencode.json vào ~/.config/opencode/opencode.json (tự backup file cũ nếu có)
   ./install-opencode.sh

   # Sau đó mở OpenCode ở bất kỳ thư mục nào
   opencode
   ```
   File [opencode.json](opencode.json) đã cấu hình sẵn provider `novoid` (`@ai-sdk/openai-compatible`) và model mặc định `novoid/novoid-ai`.

---

## 🛠️ Build & Chạy Local

1. **Chuẩn bị model `.asmbin`:**
   Đặt file model (ví dụ `qwen3-1.7b-sushi-coder-q4_0.asmbin`) vào thư mục `models/`, hoặc thiết lập `HF_TOKEN` và `HF_REPO` để `build.rs` tự tải khi build release.

2. **Build từ mã nguồn Rust:**
   ```bash
   git clone https://github.com/hanovoid/novoid-ai.git
   cd novoid-ai
   cargo build --release --bin novoid-ai --bin novoid-api
   ```

3. **Chạy CLI Chat / One-shot:**
   ```bash
   # Mở chat tương tác (mặc định bật <think>)
   ./target/release/novoid-ai

   # Hoặc chạy 1 câu hỏi nhanh
   ./target/release/novoid-ai -p "Xin chào, bạn là ai?" -n 256
   ```

4. **Gọi thử API qua `curl`:**
   ```bash
   curl -s -X POST http://127.0.0.1:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"model":"novoid-ai","messages":[{"role":"user","content":"Xin chào!"}],"max_tokens":256}'
   ```

---

<div align="center">
  <sub>Sáng lập & phát triển bởi <strong>Novoid Hà</strong> · <a href="https://github.com/hanovoid/novoid-ai">hanovoid/novoid-ai</a></sub>
</div>
