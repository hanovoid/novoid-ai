// ============================================================================
// tokenizer.rs — Pure-Rust BPE Encoder & UTF-8 Decoder reading directly from
// the embedded .asmbin tokenizer section (zero external files, zero JSON).
// ============================================================================

use crate::pretok::pretok_next;

const TOKH_OFF_B2T: usize = 0;
const TOKH_OFF_OFFSETS: usize = 8;
const TOKH_OFF_BYTES: usize = 16;
const TOKH_OFF_HT: usize = 24;

const HT_EMPTY_RANK: u32 = 0xFFFF_FFFF;
const HT_SHIFT: u32 = 45; // 64 - 19 (524,288 slots)
const FIB_MULT_64: u64 = 0x9E37_79B9_7F4A_7C15;

#[inline]
fn u32_le(d: &[u8], o: usize) -> u32 {
    u32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
}

#[inline]
fn u64_le(d: &[u8], o: usize) -> u64 {
    u64::from_le_bytes([
        d[o], d[o + 1], d[o + 2], d[o + 3], d[o + 4], d[o + 5], d[o + 6], d[o + 7],
    ])
}

pub struct AsmTokenizer<'a> {
    data: &'a [u8],
    b2t_off: usize,
    offs_off: usize,
    bytes_off: usize,
    ht_off: usize,
    ht_mask: usize,
    vocab_size: usize,
}

impl<'a> AsmTokenizer<'a> {
    pub fn from_asmbin(
        data: &'a [u8],
        off_tokenizer: u64,
        vocab_size: usize,
        ht_mask: u32,
    ) -> Result<Self, String> {
        let base = off_tokenizer as usize;
        if base + 32 > data.len() {
            return Err("tokenizer header out of bounds".into());
        }
        let b2t_off = base + u64_le(data, base + TOKH_OFF_B2T) as usize;
        let offs_off = base + u64_le(data, base + TOKH_OFF_OFFSETS) as usize;
        let bytes_off = base + u64_le(data, base + TOKH_OFF_BYTES) as usize;
        let ht_off = base + u64_le(data, base + TOKH_OFF_HT) as usize;
        let ht_mask = if ht_mask == 0 {
            0x7FFFF
        } else {
            ht_mask as usize
        };

        if b2t_off + 256 * 4 > data.len() {
            return Err("tokenizer b2t table out of bounds".into());
        }
        if offs_off + (vocab_size + 1) * 4 > data.len() {
            return Err("tokenizer offsets table out of bounds".into());
        }
        if ht_off + (ht_mask + 1) * 16 > data.len() {
            return Err("tokenizer merge hash table out of bounds".into());
        }

        Ok(Self {
            data,
            b2t_off,
            offs_off,
            bytes_off,
            ht_off,
            ht_mask,
            vocab_size,
        })
    }

    #[inline]
    fn byte_to_tok(&self, b: u8) -> u32 {
        u32_le(self.data, self.b2t_off + (b as usize) * 4)
    }

    #[inline]
    fn lookup_merge(&self, left: u32, right: u32) -> Option<(u32, u32)> {
        let key = ((left as u64) << 32) | (right as u64);
        let mut slot = ((key.wrapping_mul(FIB_MULT_64)) >> HT_SHIFT) as usize & self.ht_mask;
        loop {
            let entry_off = self.ht_off + slot * 16;
            let rank = u32_le(self.data, entry_off + 12);
            if rank == HT_EMPTY_RANK {
                return None;
            }
            let k = u64_le(self.data, entry_off);
            if k == key {
                let merged = u32_le(self.data, entry_off + 8);
                return Some((rank, merged));
            }
            slot = (slot + 1) & self.ht_mask;
        }
    }

    /// Encodes a single piece of raw UTF-8 bytes via greedy lowest-rank BPE merges.
    /// Exact port of `tok_bpe_piece` in `shared/tokenizer.asm`.
    fn encode_piece(&self, piece: &[u8], out: &mut Vec<u32>) {
        if piece.is_empty() {
            return;
        }
        let start = out.len();
        out.extend(piece.iter().map(|&b| self.byte_to_tok(b)));

        loop {
            let n = out.len() - start;
            if n < 2 {
                break;
            }
            let mut best_rank = HT_EMPTY_RANK;
            let mut best_idx = usize::MAX;
            let mut best_merged = 0u32;

            for i in 0..(n - 1) {
                let a = out[start + i];
                let b = out[start + i + 1];
                if let Some((rank, merged)) = self.lookup_merge(a, b) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_idx = i;
                        best_merged = merged;
                    }
                }
            }

            if best_idx == usize::MAX {
                break;
            }

            out[start + best_idx] = best_merged;
            out.remove(start + best_idx + 1);
        }
    }

    /// Encodes UTF-8 text into Qwen3 token IDs.
    /// When `use_pretok` is true (default), splits `text` with `pretok_next` first.
    pub fn encode(&self, text: &str, use_pretok: bool) -> Vec<u32> {
        let bytes = text.as_bytes();
        let mut out = Vec::with_capacity(bytes.len());
        if !use_pretok {
            self.encode_piece(bytes, &mut out);
            return out;
        }
        let mut cur = 0usize;
        while cur < bytes.len() {
            let plen = pretok_next(&bytes[cur..]);
            self.encode_piece(&bytes[cur..cur + plen], &mut out);
            cur += plen;
        }
        out
    }

    /// Returns the raw UTF-8 byte slice for `token_id` directly from the mmap'd `.asmbin`.
    #[inline]
    pub fn token_bytes(&self, token_id: u32) -> &'a [u8] {
        let id = token_id as usize;
        if id >= self.vocab_size {
            return &[];
        }
        let start = u32_le(self.data, self.offs_off + id * 4) as usize;
        let end = u32_le(self.data, self.offs_off + (id + 1) * 4) as usize;
        if end <= start || self.bytes_off + end > self.data.len() {
            return &[];
        }
        &self.data[self.bytes_off + start..self.bytes_off + end]
    }

    #[allow(dead_code)]
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut buf = Vec::with_capacity(ids.len() * 4);
        for &id in ids {
            buf.extend_from_slice(self.token_bytes(id));
        }
        String::from_utf8_lossy(&buf).into_owned()
    }

    /// Builds a boolean lookup table of tokens that contain Chinese/CJK characters
    /// so we can mask them out (`-inf` logit) and prevent Qwen3-0.6B from leaking Chinese.
    pub fn build_cjk_mask(&self) -> Vec<bool> {
        let mut mask = vec![false; self.vocab_size];
        for id in 0..self.vocab_size {
            let bytes = self.token_bytes(id as u32);
            if let Ok(s) = std::str::from_utf8(bytes) {
                for ch in s.chars() {
                    let cp = ch as u32;
                    // CJK Unified Ideographs, Extensions, CJK Symbols/Punctuation, Halfwidth/Fullwidth
                    if (0x4E00..=0x9FFF).contains(&cp)
                        || (0x3400..=0x4DBF).contains(&cp)
                        || (0x3000..=0x303F).contains(&cp)
                        || (0xFF01..=0xFF60).contains(&cp)
                        || (0x20000..=0x2A6DF).contains(&cp)
                    {
                        mask[id] = true;
                        break;
                    }
                }
            }
        }
        mask
    }
}

/// Buffers partial UTF-8 code points across token boundaries so streaming output
/// never splits a multi-byte character (e.g. Vietnamese characters).
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::with_capacity(8),
        }
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) => {
                let valid_up_to = e.valid_up_to();
                let mut out = String::new();
                if valid_up_to > 0 {
                    out.push_str(
                        std::str::from_utf8(&self.pending[..valid_up_to]).unwrap_or_default(),
                    );
                    self.pending.drain(..valid_up_to);
                }
                // If error_len() is Some(_), the remaining bytes are invalid UTF-8 (not an incomplete suffix)
                if let Some(err_len) = e.error_len() {
                    out.push('\u{FFFD}');
                    let drain_len = err_len.min(self.pending.len());
                    self.pending.drain(..drain_len);
                    if !self.pending.is_empty() {
                        if let Ok(rest) = std::str::from_utf8(&self.pending) {
                            out.push_str(rest);
                            self.pending.clear();
                        }
                    }
                }
                out
            }
        }
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}
