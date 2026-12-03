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

## 📊 Colab (Google Colab)

Repo chứa sẵn **2 file** để chạy nhanh trong Google Colab:

- `colab_setup.py` — script Python dạng thụt lệnh (có thể chạy bằng `exec(open('colab_setup.py').read())` hoặc dán từng đoạn vào notebook).
- `colab_novoid.ai.md` — hướng dẫn từng bước dưới dạng markdown (copy từng cell).
- `novoid_colab.ipynb` — notebook Jupyter hoàn chỉnh, import vào Colab bằng **File → Upload notebook**.

Nội dung notebook gồm: clone repo → cài Rust/cargo → build release → copy model → (tùy chọn) embed model → chạy chat. Lưu ý: build từ source cần vài phút; nếu đã có binary đầy đủ, bạn có thể bỏ qua các bước build/embed.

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
