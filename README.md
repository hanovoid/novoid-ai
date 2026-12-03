# ⚡ Novoid-AI — Chạy LLM.ASM Thuần Rust với Model Nhúng

**Hệ thống chạy model LLM.ASM (`.asmbin`) bằng Rust thuần, nhúng trực tiếp model vào binary, hỗ trợ chat tiếng Việt, chặn các ký tự Trung Quốc (anti-CJK ON), và kích hoạt mode `/think` reasoning.**

## 📖 Mục đích & Kiến trúc

```mermaid
flowchart LR
    Agent["🤖 AI Coding Agent"] -->|"Nạp rule"| Runner["⚡ novoid-ai<br/>Pure-Rust LLM.ASM Runner"]
    Runner --> Binary["📦 binary self-contained"]
    Binary --> Model["🧠 .asmbin model (Q4_0) embedded"]
    Model --> Chat["💬 Chat Vietnamese (anti-CJK ON)"]
```

### Các lệnh chat được bật mặc định
- `/think` – chế độ suy nghĩ (reasoning)
- `/nothink`
- `/system <prompt>`
- `/cjk`
- `/clear`
- `/temp <f>` (temp tokens)
- `/quit`

## 🏗️ Cấu trúc thư mục

```
novoid-ai/
├── src/            # asmbin.rs, engine.rs, main.rs, pretok.rs, q8.rs, tokenizer.rs
├── models/        # qwen3-1.7b-sushi-coder-q4_0.asmbin (≈933 MiB, đã nhúng vào binary)
├── Cargo.toml
├── Cargo.lock
└── novoid-ai     # binary đã nhúng model (≈934 MiB)
```

> **Lưu ý:** File `models/qwen3-1.7b-sushi-coder-q4_0.asmbin` và thư mục `novoid-ai` (binary) đều nằm trong `.gitignore` (`target/`, `models/`, `novoid-ai`), nên chúng **không được đẩy lên GitHub**. Để dùng trên máy local, chỉ cần sao chép file model vào thư mục này hoặc tải từ Hugging Face nếu cần.

## 🚀 Cài đặt & Chạy

```bash
# 1. Đảm bảo bạn đang ở thư mục dự án
cd /home/novoidha/Desktop/Space/novoid-ai

# 2. Chạy chat ngay (model đã nhúng)
./novoid-ai -p "Xin chào!" -n 20

# 3. Chạy prompt cụ thể
./novoid-ai -p "Viết hàm Python tính Fibonacci" -n 30

# 4. Thay đổi model khác (chỉ khi muốn):
./novoid-ai --embed models/<mô-định> -o ./novoid-ai
```

### Hiệu năng (i5‑10300H, 4 nhân vật lý, AVX2+FMA+F16C)

| Model | Quant | Decode (tok/s) |
|-------|-------|----------------|
| Qwen3‑0.6B (Q8_0) | — | ~35–40 |
| Qwen3‑1.7B (Q4_0) | — | ~17–18 |
| Qwen3‑1.7B (Q8_0) | — | ~13–14 |

## ⚡ Hiệu suất & Thread Pool

- CPU: i5‑10300H, 4 cores vật lý, AVX2 + FMA + F16C.
- Thread pool sử dụng **4 thread** (physical cores).
- Max tokens: 1024, Temp: 0.2, Context: 4096.

## ⚙️ Nguyên tắc cốt lõi (Static-First, Zero Fabrication)

| Nguyên tắc | Hành vi bắt buộc |
| :--- | :--- |
| **Static-First** | Dùng `ast.literal_eval`, `ast.parse`, mô phỏng stack cục bộ |
| **Chokepoint-Driven** | Truy thắc tới `PyEval_EvalCode`, `CodeType`, VM loop rồi lần ngược |
| **Invariant Anchoring** | Bám vào header nén, hằng số LCG/Xorshift, stdlib ABI |
| **Zero Fabrication** | Mọi dòng code phải truy vết về bytecode / pool thật |

## 📥 Tải model tự động từ Hugging Face

- Đặt biến môi trường `HF_TOKEN` (token của bạn) và `HF_REPO` (tên repo trên Hugging Face, ví dụ `hanovoid/novoid-qwen3-q4-0`).
- Khi chạy `cargo build --release`, script `build.rs` sẽ tự động tải file `.asmbin` về `/home/novoidha/Documents/huggingface/` và copy vào `models/` trong workspace.
- Sau đó binary sẽ embed model và bạn có thể chạy `./novoid-ai` ngay lập tức.

> **Lưu ý:** Nếu không đặt `HF_TOKEN`/`HF_REPO`, script sẽ dùng model đã có trong `models/` (cần có file `qwen3-1.7b-sushi-coder-q4_0.asmbin` tại đó).

## 🚀 Cài đặt & Chạy

```bash
# 1. Đảm bảo bạn đang ở thư mục dự án
cd /home/novoidha/Desktop/Space/novoid-ai

# 2. Chạy chat ngay (model đã nhúng)
./novoid-ai -p "Xin chào!" -n 20

# 3. Chạy prompt cụ thể
./novoid-ai -p "Viết hàm Python tính Fibonacci" -n 30

# 4. Thay đổi model khác (chỉ khi muốn):
./novoid-ai --embed models/<mô-định> -o ./novoid-ai
```

### Hiệu năng (i5‑10300H, 4 nhân vật lý, AVX2+FMA+F16C)

| Model | Quant | Decode (tok/s) |
|-------|-------|----------------|
| Qwen3‑0.6B (Q8_0) | — | ~35–40 |
| Qwen3‑1.7B (Q4_0) | — | ~17–18 |
| Qwen3‑1.7B (Q8_0) | — | ~13–14 |

## ⚡ Hiệu suất & Thread Pool

- CPU: i5‑10300H, 4 cores vật lý, AVX2 + FMA + F16C.
- Thread pool sử dụng **4 thread** (physical cores).
- Max tokens: 1024, Temp: 0.2, Context: 4096.

## ⚙️ Nguyên tắc cốt lõi (Static-First, Zero Fabrication)

| Nguyên tắc | Hành vi bắt buộc |
| :--- | :--- |
| **Static-First** | Dùng `ast.literal_eval`, `ast.parse`, mô phỏng stack cục bộ |
| **Chokepoint-Driven** | Truy thắc tới `PyEval_EvalCode`, `CodeType`, VM loop rồi lần ngược |
| **Invariant Anchoring** | Bám vào header nén, hằng số LCG/Xorshift, stdlib ABI |
| **Zero Fabrication** | Mọi dòng code phải truy vết về bytecode / pool thật |

---

*Build từ source (không embed):*
```bash
cargo build --release   # tạo target/release/novoid-ai (≈563 KB, chưa có model)
./target/release/novoid-ai --embed models/qwen3-1.7b-sushi-coder-q4_0.asmbin -o ./novoid-ai
```
Sau đó chạy `./novoid-ai` để có binary đầy đủ.