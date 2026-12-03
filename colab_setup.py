# Google Colab setup for novoid-ai (Pure-Rust LLM.ASM runner)

This notebook clones the novoid-ai repository, installs Rust/cargo, builds the release binary, copies the embedded model, and launches the Vietnamese chat.

**Note:** Running a full Rust build inside Colab can be slow (~5‑10 min). If you already have a pre‑built binary you can skip the `cargo build` step and just copy the model.

## 1️⃣ Clone the repository

```python
import subprocess, os, pathlib

REPO_URL = "https://github.com/hanovoid/novoid-ai.git"
WORKDIR = pathlib.Path("/content/novoid-ai")   # Colab default directory

# Remove old clone if exists
if WORKDIR.exists():
    import shutil
    shutil.rmtree(WORKDIR)

# Clone (auth token is not needed for public repo)
subprocess.run(["git", "clone", REPO_URL, str(WORKDIR)], check=True)
os.chdir(WORKDIR)
print("✅ Repo cloned to", WORKDIR)
```

## 2️⃣ Install Rust (stable) and cargo

```python
# Update apt and install toolchain
subprocess.run(["apt-get", "update", "-qq"], check=False)
subprocess.run(["apt-get", "install", -y", "curl", "build-essential", "git"], check=False)

# Use rustup to install stable Rust
subprocess.run(["curl", "--proto", "=https", "--tlsv1.2", "-sSf", "https://sh.rustup.rs", "-o", "/tmp/rustup.sh"], check=True)
subprocess.run(["sh", "/tmp/rustup.sh", "-y"], check=True)

# Add cargo to PATH (Colab may need a restart after this)
import sys
sys.path.insert(0, "/root/.cargo/bin")
print("✅ Rust and cargo installed")
```

## 3️⃣ Build the release binary

```python
# Build in release mode (this may take a few minutes)
subprocess.run(["cargo", "build", "--release"], cwd=str(WORKDIR), check=True)
print("✅ Release binary built at", WORKDIR / "target/release/novoid-ai")
```

## 4️⃣ Copy the model file into the workspace

The model `qwen3-1.7b-sushi-coder-q4_0.asmbin` (~933 MB) must be present in `models/`.  
We'll copy it from the original location (assuming it's available on the Colab VM) or you can upload it manually.

```python
# Path where the model lives on this Colab instance
MODEL_SOURCE = pathlib.Path("/content/novoid-ai-models/qwen3-1.7b-sushi-coder-q4_0.asmbin")
MODEL_DEST = WORKDIR / "models" / "qwen3-1.7b-sushi-coder-q4_0.asmbin"

# If you already uploaded the file to /content/novoid-ai-models/ before running this notebook,
# it will be copied automatically. Otherwise, comment out the next two lines and
# upload the file manually via the Colab file browser.

if MODEL_SOURCE.exists():
    import shutil
    MODEL_DEST.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(str(MODEL_SOURCE), str(MODEL_DEST))
    print("✅ Model copied to", MODEL_DEST)
else:
    print("⚠️ Model not found at", MODEL_SOURCE)
    print("Please upload qwen3-1.7b-sushi-coder-q4_0.asmbin to /content/novoid-ai-models/ "
          "or set MODEL_SOURCE to the correct path.")
```

## 5️⃣ (Optional) Embed the model into the binary

If you **did not** build the binary with `--embed`, you can embed it now:

```python
BINARY = WORKDIR / "target/release/novoid-ai"

# Embed model: this creates a ~934 MiB binary that can run standalone
subprocess.run([str(BINARY), "--embed", str(MODEL_DEST), "-o", str(BINARY)], check=True)
print("✅ Model embedded into binary")
```

## 6️⃣ Launch the chat

```python
# Run the interactive chat (non‑blocking in Colab uses & background)
import subprocess as sp
# The command below starts the chat; output will appear in the notebook cell's log.
proc = sp.Popen([str(BINARY), "-p", "Xin chào", "-n", "30"],
                stdout=sp.PIPE, stderr=sp.STDOUT, text=True)

# Stream the first few lines of output so you see it immediately
import time, sys
for _ in range(20):
    line = proc.stdout.readline()
    if not line and proc.poll() is not None:
        break
    if line:
        print(line.rstrip())
    time.sleep(0.1)

# Wait for the process to finish (you'll usually interact manually)
proc.wait()
print("💡 Chat process finished. You can continue interacting via the Colab terminal.")
```

---

### How to use this notebook

1. **Upload the model file** (if you haven't already) to `/content/novoid-ai-models/` using the Colab file browser.
2. **Run each cell** in order:
   - Cell 1 clones the repo.
   - Cell 2 installs Rust/cargo.
   - Cell 3 builds the release binary (may take a few minutes).
   - Cell 4 copies the model into `models/`.
   - Cell 5 optionally embeds the model.
   - Cell 6 starts the Vietnamese chat.
3. After the chat starts, you can type prompts, use `/think`, `/system`, `/cjk`, `/clear`, `/temp`, `/quit` just like on a local terminal.

---

**That's it!** You now have a fully working novoid-ai LLM.ASM runner inside Google Colab, ready for Vietnamese chat and coding assistance.