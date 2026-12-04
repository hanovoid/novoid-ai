use std::env;
use std::fs;
use std::io;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::Command;

const MODEL_FILENAME: &str = "qwen3-1.7b-sushi-coder-q4_0.asmbin";
const DEFAULT_HF_REPO: &str = "hanovoid/novoid-qwen3-q4-0";

fn main() {
    // Chỉ chạy ở profile release
    let profile = env::var("PROFILE").unwrap_or_default();
    if profile != "release" {
        println!("cargo:warning=Skipping model embed (profile={profile})");
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let local_model = manifest_dir.join("models").join(MODEL_FILENAME);

    // --- Bước 1: Tải model trực tiếp từ Hugging Face về models/ nếu chưa có ---
    if !local_model.exists() {
        fs::create_dir_all(local_model.parent().unwrap()).expect("Failed to create models dir");
        let repo = env::var("HF_REPO")
            .ok()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| DEFAULT_HF_REPO.to_string());
        let token = env::var("HF_TOKEN").ok().filter(|s| !s.is_empty());

        download_from_hf(&repo, &local_model, token.as_deref())
            .expect("Failed to download model from Hugging Face");
        println!("cargo:warning=Model downloaded to {}", local_model.display());
    }

    // --- Bước 2: Embed model nếu binary novoid-ai đã tồn tại ---
    let binary_path = manifest_dir.join("target").join("release").join("novoid-ai");
    if !binary_path.is_file() {
        println!(
            "cargo:warning=Skipping embed (binary not yet built at {})",
            binary_path.display()
        );
        return;
    }

    let before_size = fs::metadata(&binary_path).map(|m| m.len()).unwrap_or(0);
    println!("cargo:warning=Binary size before embed: {} bytes", before_size);

    // Copy binary ra temp file để embed (Linux không cho ghi đè file đang chạy)
    let embedder_path =
        Path::new("/tmp").join(format!("novoid-ai-embedder-{}", std::process::id()));
    fs::copy(&binary_path, &embedder_path).expect("Failed to copy embedder");
    let _ = fs::set_permissions(&embedder_path, fs::Permissions::from_mode(0o755));

    println!("cargo:warning=Embedding model into binary via --embed …");
    let status = Command::new(&embedder_path)
        .args([
            "--embed",
            local_model.to_str().unwrap(),
            "-o",
            binary_path.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to run embed command");

    let _ = fs::remove_file(&embedder_path);

    if !status.success() {
        panic!("embed command failed with status: {:?}", status.code());
    }

    let final_size = fs::metadata(&binary_path).map(|m| m.len()).unwrap_or(0);
    println!(
        "cargo:warning=Model embedded! Final binary size: {} bytes",
        final_size
    );
}

/// Tải trực tiếp model từ Hugging Face (`/resolve/main/`) về `dest`.
fn download_from_hf(repo: &str, dest: &Path, token: Option<&str>) -> io::Result<()> {
    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        repo, MODEL_FILENAME
    );
    println!("cargo:warning=Downloading model from {} …", url);

    let tmp_dest = dest.with_extension("asmbin.part");
    let mut cmd = Command::new("curl");
    cmd.args(["-L", "-f", "--retry", "3", "-o", tmp_dest.to_str().unwrap()]);
    if let Some(tok) = token {
        cmd.args(["-H", &format!("Authorization: Bearer {}", tok)]);
    }
    cmd.arg(&url);

    let status = cmd.status()?;
    if !status.success() {
        let _ = fs::remove_file(&tmp_dest);
        return Err(io::Error::new(
            io::ErrorKind::Other,
            format!("curl failed (status={:?}) for {}", status.code(), url),
        ));
    }

    fs::rename(&tmp_dest, dest)?;
    Ok(())
}
