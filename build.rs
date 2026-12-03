use std::env;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::process::Command;

const MODEL_FILENAME: &str = "qwen3-1.7b-sushi-coder-q4_0.asmbin";

fn main() {
    // Chỉ chạy embed ở profile release
    let profile = env::var("PROFILE").unwrap_or_default();
    if profile != "release" {
        println!("cargo:warning=Skipping model embed (profile={profile})");
        return;
    }

    // --- Bước 1: Tải model từ Hugging Face (nếu có token) ---
    let model_dest = Path::new("/home/novoidha/Documents/huggingface")
        .join(MODEL_FILENAME);

    let hf_token = env::var("HF_TOKEN").ok();
    let hf_repo = env::var("HF_REPO").ok();

    if let Some(token) = &hf_token {
        if let Some(repo) = &hf_repo {
            println!("cargo:warning=Từ Hugging Face (repo={}), token có sẵn", repo);
            if !model_dest.exists() {
                download_from_hf(repo, &model_dest, token).expect("Failed to download model from HF");
                println!("cargo:warning=Model downloaded to {:?}", model_dest);
            } else {
                println!("cargo:warning=Model đã có tại {:?}", model_dest);
            }
        } else {
            println!("cargo:warning=HF_TOKEN set nhưng HF_REPO chưa được cung cấp, skip download HF");
        }
    } else {
        println!("cargo:warning=HF_TOKEN not set, using local model from models/");
    }

    // --- Bước 2: Copy model từ Documents/huggingface vào workspace models/ ---
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let local_model = manifest_dir.join("models").join(MODEL_FILENAME);
    if !local_model.exists() {
        // Thử lấy từ Documents/huggingface
        if model_dest.exists() {
            println!("cargo:warning=Copy model from {:?} to models/", model_dest);
            fs::create_dir_all(local_model.parent().unwrap()).expect("Failed to create models dir");
            fs::copy(&model_dest, &local_model).expect("Failed to copy model to models/");
        } else {
            panic!("Local model file not found at {} and not at {:?}", local_model.display(), model_dest);
        }
    }

    // --- Bước 3: Build binary và embed model ---
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    // Naive: binary path là target/release/novoid-ai
    let binary_name = "novoid-ai";
    let binary_path = out_dir.parent()
        .and_then(|p| p.parent())
        .and_then(|p| p.parent())
        .map(|p| p.join(binary_name))
        .unwrap_or_else(|| PathBuf::from("target/release/").join(binary_name));

    if !binary_path.exists() {
        panic!("Binary not found at: {}", binary_path.display());
    }

    let before_size = fs::metadata(&binary_path).map(|m| m.len()).unwrap_or(0);
    println!("cargo:warning=Binary size before embed: {} bytes", before_size);

    // Copy binary ra temp file de embed (Linux cannot overwrite running exe)
    let embedder_path = Path::new("/tmp").join(format!("novoid-ai-embedder-{}", std::process::id()));
    fs::copy(&binary_path, &embedder_path).expect("Failed to copy embedder");
    let _ = fs::set_permissions(&embedder_path, std::fs::PermissionsExt::from_mode(0o755));

    // Gọi embedder
    println!("cargo:warning=Embedding model into binary via --embed …");
    let status = Command::new(&embedder_path)
        .args(["--embed", model_dest.to_str().unwrap(), "-o", binary_path.to_str().unwrap()])
        .status()
        .expect("Failed to run embed command");

    // Dọn file tạm
    let _ = fs::remove_file(&embedder_path);

    if !status.success() {
        panic!("embed command failed with status: {:?}", status.code());
    }

    let final_size = fs::metadata(&binary_path).map(|m| m.len()).unwrap_or(0);
    println!("cargo:warning=Model embedded! Final binary size: {} bytes", final_size);
}

/// Tải model từ Hugging Face sử dụng curl với Authorization Bearer
fn download_from_hf(repo: &str, dest: &Path, token: &str) -> io::Result<()> {
    let url = format!("https://huggingface.co/{}/resolve/main/{}", repo, MODEL_FILENAME);
    println!("cargo:warning=Downloading model from {} …", url);

    // Dùng curl với header auth
    let status = Command::new("curl")
        .args([
            "-L",          // follow redirects
            "-f",          // fail on HTTP errors
            "-H", &format!("Authorization: Bearer {}", token),
            "-o", dest.to_str().unwrap(),
        ])
        .status()?;

    if !status.success() {
        // Fallback: thử không có auth (có thể bị 401)
        let status2 = Command::new("curl")
            .args(["-L", "-f", "-o", dest.to_str().unwrap(), &url])
            .status()?;
        if !status2.success() {
            return Err(io::Error::new(
                io::ErrorKind::Other,
                format!("curl failed (status={:?}) and (status={:?})", status.code(), status2.code()),
            ));
        }
    }
    Ok(())
}