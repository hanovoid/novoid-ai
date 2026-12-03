# ⚡ Novoid-AI — Chạy LLM.ASM Thuần Rust với Model Nhúng

**Hệ thống chạy model LLM.ASM (`.asmbin`) bằng Rust thuần, với model nhúng trực tiếp vào binary, hỗ trợ chat tiếng Việt, chặn ký tự Trung, `/think`, `/nothink`, `/system`, `/cjk`, `/clear`, `/temp`, `/quit`. Yêu cầu: 100% pure Rust, zero external crates.**

## 🏗️ Kiến trúc

```mermaid
flowchart LR
    Agent["🤖 AI Coding Agent"] -->|"Nạp rule"| Runner["⚡ novoid-ai<br/>Pure-Rust LLM.ASM Runner"]
    Runner --> Binary["📦 binary self-contained"]
    Binary --> Model["🧠 .asmbin model (Q4_0) embedded"]
    Model --> Chat["💬 Chat Vietnamese (anti-CJK ON)"]
```

## 📂 Cấu trúc

```text
novoid-ai/
├── src/            # asmbin.rs, engine.rs, main.rs, pretok.rs, q8.rs, tokenizer.rs
├── models/        # .asmbin (qwen3-1.7b-sushi-coder-q4_0.asmbin)
├── Cargo.toml
├── Cargo.lock
└── novoid-ai     # binary (934 MiB, model nhúng)
```

## 🚀 Cài đặt & Chạy

```bash
cd /home/novoid-ai
./novoid-ai                            # chat ngay (model nhúng)
./novoid-ai -p "Viết hàm Python" -n 50
./novoid-ai --embed <model> -o <out>
```

## ⚡ Hiệu năng (i5-10300H, 4 nhân vật lý, AVX2+FMA+F16C)

| Model | Quant | Decode (tok/s) |
|-------|-------|----------------|
| Qwen3-0.6B | Q8_0 | ~35-40 |
| Qwen3-1.7B | Q4_0 | ~17-18 |
| Qwen3-1.7B | Q8_0 | ~13-14 |

## ⚙️ Nguyên tắc cốt lõi

| Nguyên tắc | Hành vi bắt buộc |
| :--- | :--- |
| **Static-First** | Dùng `ast.literal_eval`, `ast.parse`, mô phỏng stack cục bộ |
| **Chokepoint-Driven** | Truy thắc tới `PyEval_EvalCode`, `CodeType`, VM loop rồi lần ngược |
| **Invariant Anchoring** | Bám vào header nén, hằng số LCG/Xorshift, stdlib ABI |
| **Zero Fabrication** | Mọi dòng code phải truy vết được về bytecode / pool thật |
