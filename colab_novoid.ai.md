# Example notebook file for Google Colab: novoid-ai Colab setup

This is a plain‑text version of the instructions that can be copied into a new Colab notebook.

*In Colab, click **File → New Notebook**, then copy the code cells below into separate cells.*

---

## Cell 1: Clone the repository

```python
import subprocess, os, pathlib, shutil

REPO_URL = "https://github.com/hanovoid/novoid-ai.git"
WORKDIR = pathlib.Path("/content/novoid-ai")   # Colab default directory

if WORKDIR.exists():
    shutil.rmtree(WORKDIR)

subprocess.run(["git", "clone", REPO_URL, str(WORKDIR)], check=True)
os.chdir(WORKDIR)
print("✅ Repo cloned to", WORKDIR)
```

## Cell 2: Install Rust and cargo

```python
subprocess.run(["apt-get", "update", "-qq"], check=False)
subprocess.run(["apt-get", "install", "-y", "curl", "build-essential", "git"], check=False)

# Install rustup
subprocess.run(["curl", "--proto", "=https", "--tlsv1.2", "-sSf", "https://sh.rustup.rs", "-o", "/tmp/rustup.sh"], check=True)
subprocess.run(["sh", "/tmp/rustup.sh", "-y"], check=True)

# Add cargo to PATH for this session
import sys
sys.path.insert(0, "/root/.cargo/bin")
print("✅ Rust and cargo installed")
```

## Cell 3: Build release binary

```python
subprocess.run(["cargo", "build", "--release"], cwd=str(WORKDIR), check=True)
print("✅ Release binary built at", WORKDIR / "target/release/novoid-ai")
```

## Cell 4: Copy the model file

*Upload `qwen3-1.7b-sushi-coder-q4_0.asmbin` to `/content/novoid-ai-models/` before running this cell.*

```python
MODEL_SOURCE = pathlib.Path("/content/novoid-ai-models/qwen3-1.7b-sushi-coder-q4_0.asmbin")
MODEL_DEST = WORKDIR / "models" / "qwen3-1.7b-sushi-coder-q4_0.asmbin"

if MODEL_SOURCE.exists():
    MODEL_DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(MODEL_SOURCE), str(MODEL_DEST))
    print("✅ Model copied to", MODEL_DEST)
else:
    print("⚠️ Model not found. Please upload the model file manually.")
```

## Cell 5: (Optional) Embed model into binary

```python
BINARY = WORKDIR / "target/release/novoid-ai"
subprocess.run([str(BINARY), "--embed", str(MODEL_DEST), "-o", str(BINARY)], check=True)
print("✅ Model embedded into binary")
```

## Cell 6: Launch the chat

```python
import subprocess as sp, time

BINARY = WORKDIR / "target/release/novoid-ai"
proc = sp.Popen([str(BINARY), "-p", "Xin chào", "-n", "30"],
                stdout=sp.PIPE, stderr=sp.STDOUT, text=True)

for _ in range(20):
    line = proc.stdout.readline()
    if not line and proc.poll() is not None:
        break
    if line:
        print(line.rstrip())
    time.sleep(0.1)

proc.wait()
print("💡 Chat process finished. You can continue interacting via the Colab terminal.")
```

---

### Notes

- Building the Rust project in Colab can take **5–10 minutes** (depending on runtime speed).
- If you already have a **pre‑built binary** (`novoid-ai` with embedded model), you can skip the `cargo build` and embedding steps – just upload the binary to the Colab VM and run it.
- The model file (~933 MB) is large; upload may take a few minutes. Consider using a compressed archive if possible.

---

**End of notebook.**