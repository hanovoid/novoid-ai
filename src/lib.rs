pub mod asmbin;
pub mod engine;
pub mod pretok;
pub mod q8;
pub mod tokenizer;

use tokenizer::AsmTokenizer;

pub const IM_START: u32 = 151644;
pub const IM_END: u32 = 151645;
pub const SYSTEM: u32 = 8948;
pub const USER: u32 = 872;
pub const ASSISTANT: u32 = 77091;
pub const NL: u32 = 198;
pub const THINK_START: u32 = 151667;
pub const THINK_END: u32 = 151668;
pub const NL2: u32 = 271;

pub const DEFAULT_SYSTEM_PROMPT: &str = "\
Bạn là Novoid AI, trợ lý AI thân thiện, súc tích và có tư duy logic chặt chẽ, được sáng lập bởi Novoid Hà (GitHub: https://github.com/hanovoid/novoid-ai).
- Suy luận sâu và kỹ trong khối <think> trước khi trả lời, không vội vàng kết luận.
- Trả lời theo ngôn ngữ của người dùng (mặc định tiếng Việt tự nhiên).
- Đi thẳng vào trọng tâm, trình bày có cấu trúc rõ ràng; linh hoạt giữa câu trả lời ngắn gọn (gạch đầu dòng khi phù hợp) và giải thích chi tiết kèm ví dụ minh họa khi câu hỏi cần làm rõ.
- Nếu thiếu thông tin hoặc chưa chắc chắn, hãy nêu rõ mức độ chắc chắn/giả định kèm theo hướng phỏng đoán hợp lý thay vì khẳng định sai.";

/// Exact clone of `sample_top_p` xorshift64* PRNG from `shared/math.asm`.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }

    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let z = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((z >> 40) as f32) * (1.0 / 16777216.0)
    }
}

pub fn apply_penalties_and_masks(
    logits: &mut [f32],
    cjk_mask: Option<&[bool]>,
    recent_tokens: &[u32],
    rep_penalty: f32,
) {
    if let Some(mask) = cjk_mask {
        for (id, &is_cjk) in mask.iter().enumerate() {
            if is_cjk {
                logits[id] = f32::NEG_INFINITY;
            }
        }
    }
    if rep_penalty > 1.0 {
        for &tok in recent_tokens {
            let idx = tok as usize;
            if idx < logits.len() && logits[idx].is_finite() {
                if logits[idx] > 0.0 {
                    logits[idx] /= rep_penalty;
                } else {
                    logits[idx] *= rep_penalty;
                }
            }
        }
    }
}

pub fn sample(logits: &[f32], temp: f32, top_p: f32, rng: &mut Rng) -> usize {
    if temp <= 0.0 {
        let mut best = 0usize;
        let mut bv = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > bv {
                bv = v;
                best = i;
            }
        }
        return best;
    }

    // Top-K = 40 pre-filtering before softmax for speed and higher coherence.
    const TOP_K: usize = 40;
    let mut cand: Vec<(f32, u32)> = Vec::with_capacity(TOP_K);
    let mut min_pos = 0usize;
    let mut min_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        if cand.len() < TOP_K {
            cand.push((v, i as u32));
            if cand.len() == TOP_K {
                min_pos = 0;
                min_val = cand[0].0;
                for (j, c) in cand.iter().enumerate() {
                    if c.0 < min_val {
                        min_val = c.0;
                        min_pos = j;
                    }
                }
            }
        } else if v > min_val {
            cand[min_pos] = (v, i as u32);
            min_pos = 0;
            min_val = cand[0].0;
            for (j, c) in cand.iter().enumerate() {
                if c.0 < min_val {
                    min_val = c.0;
                    min_pos = j;
                }
            }
        }
    }
    if cand.is_empty() {
        return 0;
    }
    cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));

    let max = cand[0].0;
    let inv_temp = 1.0 / temp;
    let mut probs: Vec<f32> = cand
        .iter()
        .map(|&(v, _)| ((v - max) * inv_temp).exp())
        .collect();
    let mut sum: f32 = probs.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return cand[0].1 as usize;
    }
    for p in &mut probs {
        *p /= sum;
    }

    let p = top_p.clamp(0.0, 1.0);
    if p < 1.0 {
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &pr in &probs {
            cum += pr;
            keep += 1;
            if cum >= p {
                break;
            }
        }
        let keep = keep.max(1);
        probs.truncate(keep);
        cand.truncate(keep);
        sum = probs.iter().sum();
    }

    let r = rng.next_f32() * sum;
    let mut acc = 0.0f32;
    for (idx, &pr) in probs.iter().enumerate() {
        acc += pr;
        if r <= acc {
            return cand[idx].1 as usize;
        }
    }
    cand.last().map(|c| c.1 as usize).unwrap_or(0)
}

/// `<|im_start|>system\n{system}<|im_end|>\n`
pub fn build_system_tokens(tok: &AsmTokenizer, system: &str, use_pretok: bool) -> Vec<u32> {
    let mut ids = Vec::with_capacity(system.len() + 8);
    ids.extend_from_slice(&[IM_START, SYSTEM, NL]);
    ids.extend(tok.encode(system, use_pretok));
    ids.extend_from_slice(&[IM_END, NL]);
    ids
}

/// Builds a Qwen3 chat turn prompt:
/// `<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n`
pub fn build_turn_tokens(
    tok: &AsmTokenizer,
    user: &str,
    think: bool,
    use_pretok: bool,
    parity_mode: bool,
) -> Vec<u32> {
    let mut ids = Vec::with_capacity(user.len() + 16);
    ids.extend_from_slice(&[IM_START, USER, NL]);
    ids.extend(tok.encode(user, use_pretok));
    ids.extend_from_slice(&[IM_END, NL, IM_START, ASSISTANT, NL]);
    if !think {
        ids.extend_from_slice(&[THINK_START, NL2, THINK_END, NL2]);
    } else if !parity_mode {
        ids.extend_from_slice(&[THINK_START, NL]);
    }
    ids
}

/// Encodes a full OpenAI-style `(role, content)` message list into Qwen3 chat tokens,
/// appending `<|im_start|>assistant\n` and optional `<think>` prefix at the end.
pub fn build_messages_tokens(
    tok: &AsmTokenizer,
    messages: &[(String, String)],
    think: bool,
    use_pretok: bool,
) -> Vec<u32> {
    let total_bytes: usize = messages.iter().map(|(r, c)| r.len() + c.len() + 8).sum();
    let mut ids = Vec::with_capacity(total_bytes + 16);
    for (role, content) in messages {
        ids.push(IM_START);
        match role.as_str() {
            "system" | "developer" => ids.push(SYSTEM),
            "user" => ids.push(USER),
            "assistant" => ids.push(ASSISTANT),
            other => ids.extend(tok.encode(other, use_pretok)),
        }
        ids.push(NL);
        ids.extend(tok.encode(content, use_pretok));
        ids.extend_from_slice(&[IM_END, NL]);
    }
    ids.extend_from_slice(&[IM_START, ASSISTANT, NL]);
    if !think {
        ids.extend_from_slice(&[THINK_START, NL2, THINK_END, NL2]);
    } else {
        ids.extend_from_slice(&[THINK_START, NL]);
    }
    ids
}

/// Updates the sliding repetition-penalty window with a newly generated token.
pub fn push_rep_window(tok: &AsmTokenizer, history_window: &mut Vec<u32>, next: u32) {
    if next < 151643 {
        let b = tok.token_bytes(next);
        let is_num_or_short_punct = b
            .iter()
            .all(|&c| c.is_ascii_digit() || c.is_ascii_whitespace() || c.is_ascii_punctuation());
        if !is_num_or_short_punct && !history_window.contains(&next) {
            history_window.push(next);
            if history_window.len() > 64 {
                history_window.remove(0);
            }
        }
    }
}
