// ============================================================================
// asmbin.rs — Zero-copy mmap .asmbin loader & self-contained binary embedder
//
// Trailer format appended to the ELF executable (32 bytes at EOF):
//   [0..8]   : u64 LE page-aligned (4096B) byte offset of .asmbin in the binary
//   [8..16]  : u64 LE byte size of the .asmbin payload
//   [16..32] : b"NOVOID_ASMBIN_V1" (16-byte magic)
// ============================================================================

use std::env;
use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::os::unix::fs::PermissionsExt;
use std::os::unix::io::AsRawFd;
use std::path::{Path, PathBuf};

pub const HEADER_SIZE: usize = 128;
pub const FLAG_FP16_SCALES: u32 = 4;
pub const FLAG_Q4_LAYERS: u32 = 8;
pub const FLAG_Q4_EMBED: u32 = 16;
pub const FLAG_Q4K: u32 = 32;

pub const TRAILER_MAGIC: &[u8; 16] = b"NOVOID_ASMBIN_V1";
pub const TRAILER_SIZE: u64 = 32;
pub const PAGE_ALIGN: u64 = 4096;

const PROT_READ: i32 = 1;
const PROT_WRITE: i32 = 2;
const MAP_PRIVATE: i32 = 2;
const MAP_ANONYMOUS: i32 = 0x20;
const MAP_FAILED: *mut core::ffi::c_void = !0usize as *mut core::ffi::c_void;
const MADV_HUGEPAGE: i32 = 14;

extern "C" {
    fn mmap(
        addr: *mut core::ffi::c_void,
        length: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, length: usize) -> i32;
    fn madvise(addr: *mut core::ffi::c_void, length: usize, advice: i32) -> i32;
}

pub struct MmapRegion {
    ptr: *const u8,
    len: usize,
}

unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    pub fn map_file(file: &File, offset: u64, len: usize) -> Result<Self, String> {
        if len == 0 {
            return Err("cannot mmap empty range".into());
        }
        if offset % PAGE_ALIGN != 0 {
            return Err(format!(
                "mmap offset {offset} is not page-aligned ({PAGE_ALIGN})"
            ));
        }
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                offset as i64,
            )
        };
        if raw == MAP_FAILED || raw.is_null() {
            return Err(format!(
                "mmap failed (offset={offset}, len={len}): {}",
                io::Error::last_os_error()
            ));
        }
        Ok(Self {
            ptr: raw as *const u8,
            len,
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}

/// Anonymous-memory model copy backed by Transparent Huge Pages.
///
/// Reading weights through a file-backed mmap of a *freshly written* binary can be
/// 20-40% slower than an anonymous THP mapping because the page-cache folios are
/// small and scattered in physical memory. Copying the payload once (~0.2s) into
/// a huge-page-backed anonymous region keeps decode at full memory bandwidth.
pub struct OwnedRegion {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for OwnedRegion {}
unsafe impl Sync for OwnedRegion {}

impl OwnedRegion {
    /// Copies `len` bytes from `src` (positioned at `offset`) into fresh anonymous
    /// huge-page memory.
    pub fn from_file(src: &mut File, offset: u64, len: usize) -> Result<Self, String> {
        if len == 0 {
            return Err("cannot copy empty model".into());
        }
        let raw = unsafe {
            mmap(
                core::ptr::null_mut(),
                len,
                PROT_READ | PROT_WRITE,
                MAP_PRIVATE | MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if raw == MAP_FAILED || raw.is_null() {
            return Err(format!(
                "anonymous mmap failed (len={len}): {}",
                io::Error::last_os_error()
            ));
        }
        let ptr = raw as *mut u8;
        unsafe {
            madvise(raw, len, MADV_HUGEPAGE);
        }
        let slice = unsafe { core::slice::from_raw_parts_mut(ptr, len) };
        src.seek(SeekFrom::Start(offset)).map_err(|e| e.to_string())?;
        let mut filled = 0usize;
        while filled < len {
            match src.read(&mut slice[filled..]) {
                Ok(0) => break,
                Ok(n) => filled += n,
                Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
                Err(e) => {
                    unsafe {
                        munmap(raw, len);
                    }
                    return Err(format!("read model payload: {e}"));
                }
            }
        }
        if filled != len {
            unsafe {
                munmap(raw, len);
            }
            return Err(format!("short model read: {filled} != {len}"));
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
    }
}

impl Drop for OwnedRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                munmap(self.ptr as *mut core::ffi::c_void, self.len);
            }
        }
    }
}

pub enum ModelStorage {
    Mmap(MmapRegion),
    Owned(OwnedRegion),
}

#[derive(Clone, Debug)]
pub struct Header {
    pub version: u32,
    pub dim: usize,
    pub hidden_dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub eos1: u32,
    pub eos2: u32,
    pub ht_mask: u32,
    pub flags: u32,
    pub off_tokenizer: u64,
    pub off_embed: u64,
    pub off_layers: u64,
    pub layer_stride: u64,
    pub off_final_norm: u64,
    pub file_size: u64,
    pub off_lm_head: u64,
}

impl Header {
    pub fn fp16_scales(&self) -> bool {
        self.flags & FLAG_FP16_SCALES != 0 || self.version >= 2
    }
    pub fn q4_layers(&self) -> bool {
        self.flags & FLAG_Q4_LAYERS != 0
    }
    pub fn q4_embed(&self) -> bool {
        self.flags & FLAG_Q4_EMBED != 0
    }
    pub fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }
    pub fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }
}

pub struct AsmBin {
    pub storage: ModelStorage,
    pub h: Header,
    pub source_desc: String,
}

fn u32_at(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
fn f32_at(d: &[u8], o: usize) -> f32 {
    f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}
fn u64_at(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        d[o], d[o + 1], d[o + 2], d[o + 3], d[o + 4], d[o + 5], d[o + 6], d[o + 7],
    ])
}

/// Checks if a file has an embedded `NOVOID_ASMBIN_V1` trailer at EOF.
/// Returns `Some((payload_offset, payload_size))` if valid.
pub fn inspect_embedded_trailer(file: &mut File) -> Option<(u64, u64)> {
    let total_len = file.metadata().ok()?.len();
    if total_len < TRAILER_SIZE + HEADER_SIZE as u64 {
        return None;
    }
    file.seek(SeekFrom::End(-(TRAILER_SIZE as i64))).ok()?;
    let mut buf = [0u8; 32];
    file.read_exact(&mut buf).ok()?;
    if &buf[16..32] != TRAILER_MAGIC {
        return None;
    }
    let offset = u64_at(&buf, 0);
    let size = u64_at(&buf, 8);
    if offset % PAGE_ALIGN != 0 || size < HEADER_SIZE as u64 {
        return None;
    }
    if offset.checked_add(size)?.checked_add(TRAILER_SIZE)? > total_len {
        return None;
    }
    Some((offset, size))
}

impl AsmBin {
    #[inline]
    pub fn data(&self) -> &[u8] {
        match &self.storage {
            ModelStorage::Mmap(m) => m.as_slice(),
            ModelStorage::Owned(o) => o.as_slice(),
        }
    }

    /// Loads the model automatically:
    /// 1. If `cli_path` is provided (`-m <path>`), loads from that path.
    /// 2. Else checks if the running executable (`/proc/self/exe`) has an embedded `.asmbin` payload!
    /// 3. Else falls back to built-in workspace model paths.
    pub fn load_auto(cli_path: Option<&str>) -> Result<Self, String> {
        Self::load_auto_with_thp(cli_path, false)
    }

    /// Same as `load_auto`, but copies standalone `.asmbin` files into anonymous
    /// Transparent Huge Pages (`OwnedRegion`) for steady-state server throughput.
    pub fn load_auto_resident(cli_path: Option<&str>) -> Result<Self, String> {
        Self::load_auto_with_thp(cli_path, true)
    }

    fn load_auto_with_thp(cli_path: Option<&str>, prefer_thp: bool) -> Result<Self, String> {
        if let Some(p) = cli_path {
            return Self::load_from_path_with_thp(Path::new(p), prefer_thp);
        }

        // 1. Check /proc/self/exe for embedded model payload
        let self_exe = PathBuf::from("/proc/self/exe");
        if let Ok(mut f) = File::open(&self_exe) {
            if let Some((offset, size)) = inspect_embedded_trailer(&mut f) {
                // Copy the payload into anonymous huge-page memory for maximum
                // decode bandwidth (file-backed mappings of a freshly written
                // binary can be 20-40% slower due to small/scattered folios).
                let owned = OwnedRegion::from_file(&mut f, offset, size as usize)?;
                return Self::from_storage(
                    ModelStorage::Owned(owned),
                    format!("embedded in binary (offset=0x{offset:x}, {:.1} MiB)", size as f64 / 1048576.0),
                );
            }
        }

        // 2. Fallback: search default paths relative to current_exe and current_dir
        let mut candidates = vec![
            PathBuf::from("models/qwen3-1.7b-sushi-coder-q4_0.asmbin"),
            PathBuf::from("/home/novoidha/Desktop/novoid-ai/models/qwen3-1.7b-sushi-coder-q4_0.asmbin"),
            PathBuf::from("models/qwen3-1.7b-sushi-coder-q8_0.asmbin"),
            PathBuf::from("/home/novoidha/Desktop/novoid-ai/models/qwen3-1.7b-sushi-coder-q8_0.asmbin"),
            PathBuf::from("models/qwen3-0.6b-q8_0.asmbin"),
            PathBuf::from("/home/novoidha/Desktop/novoid-ai/models/qwen3-0.6b-q8_0.asmbin"),
        ];
        if let Ok(exe) = env::current_exe() {
            if let Some(dir) = exe.parent() {
                candidates.insert(0, dir.join("models/qwen3-1.7b-sushi-coder-q4_0.asmbin"));
                if let Some(p2) = dir.parent().and_then(|p| p.parent()) {
                    candidates.insert(1, p2.join("models/qwen3-1.7b-sushi-coder-q4_0.asmbin"));
                }
            }
        }
        for c in &candidates {
            if c.is_file() {
                return Self::load_from_path_with_thp(c, prefer_thp);
            }
        }

        Err(
            "No embedded model found in binary and no default model found at models/qwen3-0.6b-q8_0.asmbin"
                .into(),
        )
    }

    pub fn load_from_path(path: &Path) -> Result<Self, String> {
        Self::load_from_path_with_thp(path, false)
    }

    fn load_from_path_with_thp(path: &Path, prefer_thp: bool) -> Result<Self, String> {
        let mut f = File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        // Also support loading if user passes an already-embedded binary as `-m`
        if let Some((offset, size)) = inspect_embedded_trailer(&mut f) {
            let owned = OwnedRegion::from_file(&mut f, offset, size as usize)?;
            return Self::from_storage(
                ModelStorage::Owned(owned),
                format!("{} (embedded @ 0x{offset:x})", path.display()),
            );
        }
        let len = f
            .metadata()
            .map_err(|e| format!("stat {}: {e}", path.display()))?
            .len() as usize;
        if prefer_thp {
            let owned = OwnedRegion::from_file(&mut f, 0, len)?;
            return Self::from_storage(
                ModelStorage::Owned(owned),
                format!("{} (THP RAM)", path.display()),
            );
        }
        let mmap = MmapRegion::map_file(&f, 0, len)?;
        Self::from_mmap(mmap, path.display().to_string())
    }

    pub fn from_mmap(mmap: MmapRegion, source_desc: String) -> Result<Self, String> {
        Self::from_storage(ModelStorage::Mmap(mmap), source_desc)
    }

    pub fn from_storage(storage: ModelStorage, source_desc: String) -> Result<Self, String> {
        let data = match &storage {
            ModelStorage::Mmap(m) => m.as_slice(),
            ModelStorage::Owned(o) => o.as_slice(),
        };
        if data.len() < HEADER_SIZE {
            return Err("file too small for .asmbin header".into());
        }
        if &data[0..4] != b"ASML" {
            return Err("bad magic (expected ASML)".into());
        }
        let h = Header {
            version: u32_at(data, 4),
            dim: u32_at(data, 8) as usize,
            hidden_dim: u32_at(data, 12) as usize,
            n_layers: u32_at(data, 16) as usize,
            n_heads: u32_at(data, 20) as usize,
            n_kv_heads: u32_at(data, 24) as usize,
            head_dim: u32_at(data, 28) as usize,
            vocab_size: u32_at(data, 32) as usize,
            max_seq_len: u32_at(data, 36) as usize,
            rms_norm_eps: f32_at(data, 40),
            rope_theta: f32_at(data, 44),
            eos1: u32_at(data, 48),
            eos2: u32_at(data, 52),
            ht_mask: u32_at(data, 56),
            flags: u32_at(data, 60),
            off_tokenizer: u64_at(data, 64),
            off_embed: u64_at(data, 72),
            off_layers: u64_at(data, 80),
            layer_stride: u64_at(data, 88),
            off_final_norm: u64_at(data, 96),
            file_size: u64_at(data, 104),
            off_lm_head: u64_at(data, 112),
        };
        if h.version != 1 && h.version != 2 && h.version != 4 {
            return Err(format!(
                "unsupported .asmbin version {} (supports v1/v2 Q8_0 and v4 Q4_0)",
                h.version
            ));
        }
        if h.flags & FLAG_Q4K != 0 {
            return Err("Q4_K .asmbin is not supported by this build (supports Q8_0 and Q4_0)".into());
        }
        if h.dim == 0 || h.hidden_dim == 0 || h.n_layers == 0 || h.n_heads == 0 {
            return Err("invalid zero dimension in header".into());
        }
        if h.n_kv_heads == 0 || h.n_heads % h.n_kv_heads != 0 {
            return Err("n_heads must be a multiple of n_kv_heads".into());
        }
        if h.head_dim % 2 != 0 || h.dim % 32 != 0 || h.hidden_dim % 32 != 0 {
            return Err("dimensions must satisfy head_dim even, dim/hidden multiple of 32".into());
        }
        if h.layer_stride == 0 || h.off_layers as usize >= data.len() {
            return Err("invalid layer section".into());
        }
        let layers_end = h.off_layers + h.layer_stride * h.n_layers as u64;
        if layers_end > data.len() as u64 || h.file_size != data.len() as u64 {
            return Err(format!(
                "file size mismatch: header={} actual={} layers_end={}",
                h.file_size,
                data.len(),
                layers_end
            ));
        }
        Ok(Self {
            storage,
            h,
            source_desc,
        })
    }
}

pub fn align64(x: usize) -> usize {
    (x + 63) & !63
}

/// Embeds `model_path` (.asmbin) directly into `base_exe`, producing a standalone
/// self-contained executable at `out_exe` that mmaps the model from itself at startup.
pub fn embed_model_into_binary(
    base_exe: &Path,
    model_path: &Path,
    out_exe: &Path,
) -> Result<(u64, u64), String> {
    let mut exe_file =
        File::open(base_exe).map_err(|e| format!("open base binary {}: {e}", base_exe.display()))?;
    let exe_total_len = exe_file
        .metadata()
        .map_err(|e| format!("stat {}: {e}", base_exe.display()))?
        .len();

    // If base_exe already has an embedded model trailer, strip the old payload & padding
    let clean_exe_len = if let Some((old_off, _old_size)) = inspect_embedded_trailer(&mut exe_file)
    {
        // Note: old_off was page-aligned from the original ELF end; cutting at old_off is safe
        old_off
    } else {
        exe_total_len
    };

    let mut model_file = File::open(model_path)
        .map_err(|e| format!("open model {}: {e}", model_path.display()))?;
    let model_len = model_file
        .metadata()
        .map_err(|e| format!("stat model {}: {e}", model_path.display()))?
        .len();
    if model_len < HEADER_SIZE as u64 {
        return Err("model file too small".into());
    }
    let mut magic = [0u8; 4];
    model_file
        .read_exact(&mut magic)
        .map_err(|e| format!("read model header: {e}"))?;
    if &magic != b"ASML" {
        return Err("model file does not start with ASML magic".into());
    }
    model_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| e.to_string())?;

    let tmp_out = out_exe.with_extension("embed_tmp");
    let mut out = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(&tmp_out)
        .map_err(|e| format!("create {}: {e}", tmp_out.display()))?;

    // 1. Copy clean ELF executable bytes
    exe_file
        .seek(SeekFrom::Start(0))
        .map_err(|e| e.to_string())?;
    let mut take_exe = exe_file.take(clean_exe_len);
    io::copy(&mut take_exe, &mut out).map_err(|e| format!("copy base exe: {e}"))?;

    // 2. Pad to 4096-byte page boundary so mmap can map the payload directly
    let rem = clean_exe_len % PAGE_ALIGN;
    let pad = if rem == 0 { 0 } else { PAGE_ALIGN - rem };
    if pad > 0 {
        let zeros = vec![0u8; pad as usize];
        out.write_all(&zeros).map_err(|e| format!("write pad: {e}"))?;
    }
    let payload_offset = clean_exe_len + pad;

    // 3. Stream model bytes into binary
    let copied = io::copy(&mut model_file, &mut out).map_err(|e| format!("copy model: {e}"))?;
    if copied != model_len {
        return Err(format!("short copy: {copied} != {model_len}"));
    }

    // 4. Write 32-byte trailer: [offset: u64 LE][size: u64 LE][b"NOVOID_ASMBIN_V1"]
    let mut trailer = [0u8; 32];
    trailer[0..8].copy_from_slice(&payload_offset.to_le_bytes());
    trailer[8..16].copy_from_slice(&model_len.to_le_bytes());
    trailer[16..32].copy_from_slice(TRAILER_MAGIC);
    out.write_all(&trailer)
        .map_err(|e| format!("write trailer: {e}"))?;
    out.flush().map_err(|e| e.to_string())?;
    drop(out);

    // 5. Make executable (0755) and atomically rename into place
    let mut perms = fs::metadata(&tmp_out)
        .map_err(|e| e.to_string())?
        .permissions();
    perms.set_mode(0o755);
    fs::set_permissions(&tmp_out, perms).map_err(|e| e.to_string())?;
    fs::rename(&tmp_out, out_exe)
        .map_err(|e| format!("rename {} -> {}: {e}", tmp_out.display(), out_exe.display()))?;

    let total_size = payload_offset + model_len + TRAILER_SIZE;
    Ok((payload_offset, total_size))
}
