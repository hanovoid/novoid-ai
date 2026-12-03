mod asmbin;
mod engine;
mod pretok;
mod q8;
mod tokenizer;

use asmbin::{embed_model_into_binary, AsmBin};
use engine::Engine;
use q8::ThreadPool;
use std::env;
use std::fs::File;
use std::io::{self, BufRead, BufWriter, Write};
use std::path::Path;
use std::time::Instant;
use tokenizer::{AsmTokenizer, StreamDecoder};

const IM_START: u32 = 151644;
const IM_END: u32 = 151645;
const SYSTEM: u32 = 8948;
const USER: u32 = 872;
const ASSISTANT: u32 = 77091;
const NL: u32 = 198;
const THINK_START: u32 = 151667;
const THINK_END: u32 = 151668;
const NL2: u32 = 271;

const DEFAULT_SYSTEM_PROMPT: &str =
    "Bạn là trợ lý lập trình AI. Hãy trả lời đúng trọng tâm, viết code sạch đẹp và giải thích ngắn gọn bằng tiếng Việt.";

struct Args {
    model: Option<String>,
    embed_model: Option<String>,
    embed_out: Option<String>,
    prompt: Option<String>,
    system: Option<String>,
    chat: bool,
    raw: bool,
    pretok: bool,
    allow_cjk: bool,
    rep_penalty: f32,
    tokens: Option<Vec<u32>>,
    max_tokens: usize,
    ctx: usize,
    threads: usize,
    temp: f32,
    top_p: f32,
    seed: u64,
    think: bool,
    dump_logits: Option<String>,
    print_tokens: bool,
}

impl Default for Args {
    fn default() -> Self {
        Self {
            model: None,
            embed_model: None,
            embed_out: None,
            prompt: None,
            system: None,
            chat: false,
            raw: false,
            pretok: true,
            allow_cjk: false,
            rep_penalty: 1.05,
            tokens: None,
            max_tokens: 1024,
            ctx: 4096,
            threads: 0,
            temp: 0.2,
            top_p: 0.9,
            seed: 42,
            think: false,
            dump_logits: None,
            print_tokens: false,
        }
    }
}

/// Exact clone of `sample_top_p` xorshift64* PRNG from `shared/math.asm`.
struct Rng(u64);
impl Rng {
    fn new(seed: u64) -> Self {
        Self(if seed == 0 { 1 } else { seed })
    }
    fn next_f32(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        let z = x.wrapping_mul(0x2545_F491_4F6C_DD1D);
        ((z >> 40) as f32) * (1.0 / 16777216.0)
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = parse_args()?;

    // Mode 1: Embed a model (.asmbin) directly into a standalone binary
    if let Some(model_to_embed) = &args.embed_model {
        let self_exe = env::current_exe().map_err(|e| format!("current_exe: {e}"))?;
        let out_path = args
            .embed_out
            .as_deref()
            .map(Path::new)
            .unwrap_or(self_exe.as_path());
        eprintln!(
            "[novoid-ai] Embedding model '{}' into binary '{}'...",
            model_to_embed,
            out_path.display()
        );
        let (offset, total_bytes) =
            embed_model_into_binary(&self_exe, Path::new(model_to_embed), out_path)?;
        eprintln!(
            "[novoid-ai] Done! Standalone binary ready: {} ({:.1} MiB, model offset=0x{offset:x})",
            out_path.display(),
            total_bytes as f64 / 1048576.0
        );
        return Ok(());
    }

    // Mode 2: Load embedded model (or fallback default) with zero-copy mmap
    let bin = AsmBin::load_auto(args.model.as_deref())?;
    let tok = AsmTokenizer::from_asmbin(
        bin.data(),
        bin.h.off_tokenizer,
        bin.h.vocab_size,
        bin.h.ht_mask,
    )?;
    let mut pool = ThreadPool::new(args.threads);
    let mut engine = Engine::new(&bin, args.ctx)?;
    let mut scratch = engine.new_scratch();
    let ctx_limit = engine.max_seq;
    let vocab = engine.h.vocab_size;
    let mut rng = Rng::new(args.seed);

    // Default behavior when run with no prompt: open interactive AI chat immediately!
    if args.chat || (args.prompt.is_none() && args.tokens.is_none()) {
        return chat_loop(
            &args,
            &bin.source_desc,
            &tok,
            &mut pool,
            &mut engine,
            &mut scratch,
            ctx_limit,
            &mut rng,
        );
    }

    // One-shot prompt / token parity mode
    let parity_mode = args.tokens.is_some() || args.dump_logits.is_some() || args.print_tokens;
    let cjk_mask = if !parity_mode && !args.allow_cjk {
        Some(tok.build_cjk_mask())
    } else {
        None
    };

    let prompt_ids = if let Some(t) = &args.tokens {
        t.clone()
    } else {
        let p = args.prompt.clone().unwrap_or_default();
        if args.raw {
            tok.encode(&p, args.pretok)
        } else {
            build_turn_tokens(&tok, &p, args.think, args.pretok, parity_mode)
        }
    };
    if prompt_ids.is_empty() {
        return Err("empty prompt".into());
    }
    if prompt_ids.len() >= ctx_limit && args.max_tokens > 0 {
        return Err(format!(
            "prompt has {} tokens but context limit is {}",
            prompt_ids.len(),
            ctx_limit
        ));
    }
    if args.print_tokens {
        eprintln!(
            "PROMPT_TOKENS:{}",
            prompt_ids
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
    }

    let mut logits = vec![0.0f32; vocab];
    let t_pf = Instant::now();
    let pos = prefill(
        &mut pool,
        &mut engine,
        &mut scratch,
        &prompt_ids,
        0,
        &mut logits,
    );
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;

    if let Some(path) = &args.dump_logits {
        write_logits(path, &logits)?;
    }

    if args.max_tokens == 0 {
        return Ok(());
    }

    let mut one_shot_args = Args::default();
    one_shot_args.max_tokens = args.max_tokens;
    one_shot_args.temp = if parity_mode { 0.0 } else { args.temp };
    one_shot_args.top_p = args.top_p;
    one_shot_args.rep_penalty = if parity_mode { 1.0 } else { args.rep_penalty };
    one_shot_args.raw = args.raw;

    let t_dec = Instant::now();
    let (generated, _end_pos) = stream_decode(
        &one_shot_args,
        &tok,
        cjk_mask.as_deref(),
        &prompt_ids,
        &mut pool,
        &mut engine,
        &mut scratch,
        &mut logits,
        pos,
        ctx_limit,
        &mut rng,
        false,
    );
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    println!();

    if args.print_tokens {
        eprintln!(
            "GEN_TOKENS:{}",
            generated
                .iter()
                .map(|x| x.to_string())
                .collect::<Vec<_>>()
                .join(",")
        );
    }
    let pf_tps = prompt_ids.len() as f64 * 1000.0 / pf_ms.max(0.001);
    let dec_passes = generated.len().saturating_sub(1).max(1);
    let dec_tps = dec_passes as f64 * 1000.0 / dec_ms.max(0.001);
    eprintln!(
        "[novoid-ai] prefill: {} tok in {:.2} ms ({:.2} tok/s)",
        prompt_ids.len(),
        pf_ms,
        pf_tps
    );
    eprintln!(
        "[novoid-ai] decode : {} tok in {:.2} ms ({:.2} tok/s, threads={})",
        generated.len(),
        dec_ms,
        dec_tps,
        pool.n_threads
    );
    Ok(())
}

fn prefill(
    pool: &mut ThreadPool,
    engine: &mut Engine,
    scratch: &mut engine::Scratch,
    ids: &[u32],
    start_pos: usize,
    logits: &mut [f32],
) -> usize {
    engine.prefill_tokens(pool, scratch, ids, start_pos, Some(logits))
}

/// Prefills tokens into the KV-cache in batches without computing final vocab logits.
fn prefill_kv_only(
    pool: &mut ThreadPool,
    engine: &mut Engine,
    scratch: &mut engine::Scratch,
    ids: &[u32],
    start_pos: usize,
) -> usize {
    engine.prefill_tokens(pool, scratch, ids, start_pos, None)
}

fn apply_penalties_and_masks(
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

fn stream_decode(
    args: &Args,
    tok: &AsmTokenizer,
    cjk_mask: Option<&[bool]>,
    _prompt_ids: &[u32],
    pool: &mut ThreadPool,
    engine: &mut Engine,
    scratch: &mut engine::Scratch,
    logits: &mut [f32],
    mut pos: usize,
    ctx_limit: usize,
    rng: &mut Rng,
    close_chat_turn: bool,
) -> (Vec<u32>, usize) {
    let mut generated = Vec::new();
    let mut history_window: Vec<u32> = Vec::with_capacity(96);

    apply_penalties_and_masks(logits, cjk_mask, &history_window, args.rep_penalty);
    let mut next = sample(logits, args.temp, args.top_p, rng) as u32;
    let mut decoder = StreamDecoder::new();
    let mut last_tok_unfed = false;

    loop {
        if next == engine.h.eos1 || next == engine.h.eos2 {
            break;
        }
        generated.push(next);
        // Only penalize non-special, non-ASCII-digit/punctuation tokens that were already generated
        if next < 151643 {
            let b = tok.token_bytes(next);
            let is_num_or_short_punct =
                b.iter().all(|&c| c.is_ascii_digit() || c.is_ascii_whitespace() || c.is_ascii_punctuation());
            if !is_num_or_short_punct && !history_window.contains(&next) {
                history_window.push(next);
                if history_window.len() > 64 {
                    history_window.remove(0);
                }
            }
        }

        let piece = if next == THINK_START {
            "<think>".to_string()
        } else if next == THINK_END {
            "</think>".to_string()
        } else {
            decoder.push(tok.token_bytes(next))
        };
        if !piece.is_empty() {
            print!("{piece}");
            io::stdout().flush().ok();
        }

        if generated.len() >= args.max_tokens {
            last_tok_unfed = true;
            break;
        }
        if pos >= ctx_limit {
            break;
        }
        engine.forward_token(pool, scratch, next, pos, Some(logits));
        pos += 1;
        apply_penalties_and_masks(logits, cjk_mask, &history_window, args.rep_penalty);
        next = sample(logits, args.temp, args.top_p, rng) as u32;
    }

    let tail = decoder.finish();
    if !tail.is_empty() {
        print!("{tail}");
        io::stdout().flush().ok();
    }

    if close_chat_turn {
        let mut close_toks = Vec::with_capacity(3);
        if last_tok_unfed && pos < ctx_limit {
            close_toks.push(next);
        }
        if !args.raw && pos + close_toks.len() + 2 <= ctx_limit {
            close_toks.push(IM_END);
            close_toks.push(NL);
        }
        if !close_toks.is_empty() {
            pos = engine.prefill_tokens(pool, scratch, &close_toks, pos, None);
        }
    }

    (generated, pos)
}

fn chat_loop(
    args: &Args,
    source_desc: &str,
    tok: &AsmTokenizer,
    pool: &mut ThreadPool,
    engine: &mut Engine,
    scratch: &mut engine::Scratch,
    ctx_limit: usize,
    rng: &mut Rng,
) -> Result<(), String> {
    let mut think = args.think;
    let mut temp = args.temp;
    let mut block_cjk = !args.allow_cjk;
    let cjk_mask = tok.build_cjk_mask();
    let mut system_prompt = args
        .system
        .clone()
        .unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
    let mut sys_kv_len = 0usize;
    let mut kv_pos = 0usize;

    let isa_tag = if pool.use_avx2 {
        "AVX2+FMA+F16C"
    } else {
        "Scalar"
    };
    let quant_tag = if engine.h.q4_layers() { "Q4_0" } else { "Q8_0" };
    eprintln!("================================================================");
    eprintln!(
        "  Novoid Model Runner — Pure-Rust LLM.ASM Engine ({isa_tag}, {quant_tag}, {}T)",
        pool.n_threads
    );
    eprintln!("  Model  : {source_desc}");
    eprintln!(
        "  Config : Qwen3 ({}L, dim={}, ctx={}, think={}, anti-CJK={})",
        engine.h.n_layers,
        engine.h.dim,
        ctx_limit,
        if think { "ON" } else { "OFF" },
        if block_cjk { "ON" } else { "OFF" }
    );
    eprintln!("  Lệnh   : /clear, /think, /nothink, /temp <f>, /system <s...>, /quit");
    eprintln!("================================================================");

    // Pre-warm System Prompt into KV-cache in 1 batched pass before showing "Bạn> "
    if !args.raw && !system_prompt.is_empty() {
        let sys_ids = build_system_tokens(tok, &system_prompt, args.pretok);
        if sys_ids.len() + 64 < ctx_limit {
            sys_kv_len = prefill_kv_only(pool, engine, scratch, &sys_ids, 0);
            kv_pos = sys_kv_len;
        }
    }

    let stdin = io::stdin();
    let mut logits = vec![0.0f32; engine.h.vocab_size];

    loop {
        print!("\nBạn> ");
        io::stdout().flush().ok();
        let mut line = String::new();
        if stdin
            .lock()
            .read_line(&mut line)
            .map_err(|e| e.to_string())?
            == 0
        {
            println!();
            break;
        }
        let line = line.trim();
        if line.is_empty() {
            continue;
        }

        match line {
            "/quit" | "/exit" | "exit" => break,
            "/clear" | "/new" | "/reset" => {
                kv_pos = sys_kv_len;
                eprintln!("[chat] Đã xóa lịch sử hội thoại");
                continue;
            }
            "/think" => {
                think = true;
                kv_pos = sys_kv_len;
                eprintln!("[mode] Đã bật chế độ suy luận <think> (đã làm mới ngữ cảnh)");
                continue;
            }
            "/nothink" => {
                think = false;
                kv_pos = sys_kv_len;
                eprintln!("[mode] Đã tắt chế độ suy luận <think> (đã làm mới ngữ cảnh)");
                continue;
            }
            "/cjk" => {
                block_cjk = !block_cjk;
                eprintln!(
                    "[mode] Chặn ký tự tiếng Trung (anti-CJK): {}",
                    if block_cjk { "ON" } else { "OFF" }
                );
                continue;
            }
            "/help" => {
                eprintln!("Các lệnh trong chat:");
                eprintln!("  /clear, /new, /reset : Xóa lịch sử hội thoại (reset KV-cache)");
                eprintln!("  /think               : Bật suy luận <think> của Qwen3");
                eprintln!("  /nothink             : Tắt suy luận <think> (trả lời trực tiếp)");
                eprintln!("  /temp <0.0..2.0>     : Đổi temperature (mặc định: 0.2)");
                eprintln!("  /system <nội dung>   : Đổi System Prompt");
                eprintln!("  /cjk                 : Bật/tắt bộ lọc chặn chữ tiếng Trung");
                eprintln!("  /quit, /exit         : Thoát chương trình");
                continue;
            }
            _ if line.starts_with("/temp ") => {
                if let Ok(v) = line[6..].trim().parse::<f32>() {
                    temp = v.max(0.0);
                    eprintln!("[mode] temp={temp:.2}");
                } else {
                    eprintln!("[error] Giá trị temp không hợp lệ (ví dụ: /temp 0.2)");
                }
                continue;
            }
            _ if line.starts_with("/system ") => {
                system_prompt = line[8..].trim().to_string();
                sys_kv_len = 0;
                if !args.raw && !system_prompt.is_empty() {
                    let sys_ids = build_system_tokens(tok, &system_prompt, args.pretok);
                    if sys_ids.len() + 64 < ctx_limit {
                        sys_kv_len = prefill_kv_only(pool, engine, scratch, &sys_ids, 0);
                    }
                }
                kv_pos = sys_kv_len;
                eprintln!("[mode] Đã cập nhật System Prompt & làm mới hội thoại");
                continue;
            }
            _ => {}
        }

        let ids = if args.raw {
            tok.encode(line, args.pretok)
        } else {
            build_turn_tokens(tok, line, think, args.pretok, false)
        };
        if ids.is_empty() {
            continue;
        }

        // Auto-reset KV-cache to right after System Prompt if context window is nearly full
        if kv_pos > sys_kv_len && kv_pos + ids.len() + 64 >= ctx_limit {
            eprintln!("[chat] Bộ nhớ ngữ cảnh đầy, tự động làm mới KV-cache...");
            kv_pos = sys_kv_len;
        }
        let ids_slice = if ids.len() > ctx_limit {
            &ids[..ctx_limit]
        } else {
            &ids[..]
        };

        kv_pos = prefill(pool, engine, scratch, ids_slice, kv_pos, &mut logits);

        print!("AI> ");
        if think && !args.raw {
            print!("<think>\n");
        }
        io::stdout().flush().ok();

        let mut turn_args = Args::default();
        turn_args.max_tokens = args.max_tokens;
        turn_args.temp = temp;
        turn_args.top_p = args.top_p;
        turn_args.rep_penalty = args.rep_penalty;
        turn_args.raw = args.raw;

        let active_cjk_mask = if block_cjk {
            Some(cjk_mask.as_slice())
        } else {
            None
        };

        let (_generated, new_pos) = stream_decode(
            &turn_args,
            tok,
            active_cjk_mask,
            ids_slice,
            pool,
            engine,
            scratch,
            &mut logits,
            kv_pos,
            ctx_limit,
            rng,
            true,
        );
        kv_pos = new_pos;
        println!();
    }
    Ok(())
}

/// `<|im_start|>system\n{system}<|im_end|>\n`
fn build_system_tokens(tok: &AsmTokenizer, system: &str, use_pretok: bool) -> Vec<u32> {
    let mut ids = Vec::with_capacity(system.len() + 8);
    ids.extend_from_slice(&[IM_START, SYSTEM, NL]);
    ids.extend(tok.encode(system, use_pretok));
    ids.extend_from_slice(&[IM_END, NL]);
    ids
}

/// Builds a Qwen3 chat turn prompt:
/// `<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n`
/// - When `!think`: appends `<think>\n\n</think>\n\n`
/// - When `think && !parity_mode`: appends `<think>\n` so the model starts reasoning immediately.
fn build_turn_tokens(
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

fn sample(logits: &[f32], temp: f32, top_p: f32, rng: &mut Rng) -> usize {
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
    // Uses a fixed-size candidate array (no heap allocation per token).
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
                // find current minimum once the array is full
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

fn write_logits(path: &str, logits: &[f32]) -> Result<(), String> {
    let f = File::create(path).map_err(|e| format!("create {path}: {e}"))?;
    let mut w = BufWriter::new(f);
    for v in logits {
        w.write_all(&v.to_le_bytes()).map_err(|e| e.to_string())?;
    }
    w.flush().map_err(|e| e.to_string())
}

fn parse_args() -> Result<Args, String> {
    let mut a = Args::default();
    let mut it = env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "-h" | "--help" => {
                print_help();
                std::process::exit(0);
            }
            "-V" | "--version" => {
                println!("novoid-ai {}", env!("CARGO_PKG_VERSION"));
                std::process::exit(0);
            }
            "-m" | "--model" => a.model = Some(val(&mut it, &arg)?),
            "--embed" => a.embed_model = Some(val(&mut it, &arg)?),
            "-o" | "--out" => a.embed_out = Some(val(&mut it, &arg)?),
            "-p" | "--prompt" => a.prompt = Some(val(&mut it, &arg)?),
            "--system" => a.system = Some(val(&mut it, &arg)?),
            "--chat" => a.chat = true,
            "--raw" => a.raw = true,
            "--pretok" => a.pretok = true,
            "--no-pretok" => a.pretok = false,
            "--allow-cjk" => a.allow_cjk = true,
            "--rep-penalty" => a.rep_penalty = num(&mut it, &arg)?,
            "--tokens" => a.tokens = Some(parse_csv(&val(&mut it, &arg)?)?),
            "-n" | "--max-tokens" => a.max_tokens = num(&mut it, &arg)?,
            "-c" | "--ctx" => a.ctx = num(&mut it, &arg)?,
            "-t" | "--threads" => a.threads = num(&mut it, &arg)?,
            "--temp" => a.temp = num(&mut it, &arg)?,
            "--top-p" | "--topp" => a.top_p = num(&mut it, &arg)?,
            "--seed" => a.seed = num(&mut it, &arg)?,
            "--think" => a.think = true,
            "--dump-logits" => a.dump_logits = Some(val(&mut it, &arg)?),
            "--print-tokens" => a.print_tokens = true,
            other => return Err(format!("unknown argument: {other}")),
        }
    }
    Ok(a)
}

fn val(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    it.next().ok_or_else(|| format!("{flag} requires a value"))
}

fn num<T: std::str::FromStr>(it: &mut impl Iterator<Item = String>, flag: &str) -> Result<T, String>
where
    T::Err: std::fmt::Display,
{
    let s = val(it, flag)?;
    s.parse::<T>().map_err(|e| format!("invalid {flag}: {e}"))
}

fn parse_csv(s: &str) -> Result<Vec<u32>, String> {
    let mut out = Vec::new();
    for p in s.split(',') {
        let p = p.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<u32>().map_err(|e| format!("bad token id {p}: {e}"))?);
    }
    Ok(out)
}

fn print_help() {
    println!(
        r#"novoid-ai — Chương trình thuần Rust chạy LLM.ASM (.asmbin) tích hợp sẵn model

CÁCH DÙNG:
    ./novoid-ai                 Mở ngay giao diện Chat AI (dùng model đã cắm sẵn trong binary)
    ./novoid-ai -p "Câu hỏi"    Chạy 1 câu hỏi (one-shot) rồi thoát
    ./novoid-ai --embed <path.asmbin> -o <out_binary>
                                          Cắm (nhúng) một file model .asmbin trực tiếp vào file thực thi

TÙY CHỌN:
    -m, --model <PATH>       Chỉ định file .asmbin khác (mặc định: tự động nạp model đã nhúng trong binary)
        --embed <PATH>       Nhúng file .asmbin vào thẳng binary thực thi
    -o, --out <PATH>         Đường dẫn binary đầu ra khi dùng --embed
    -p, --prompt <TEXT>      Prompt đơn lẻ (nếu không truyền -p sẽ tự mở Chat)
        --system <TEXT>      System prompt tùy chỉnh
        --chat               Chế độ chat nhiều lượt giữ KV-cache
        --think              Bật chế độ suy luận <think> của Qwen3
    -n, --max-tokens <N>     Số token sinh tối đa mỗi lượt [mặc định: 1024]
    -c, --ctx <N>            Độ dài ngữ cảnh tối đa [mặc định: 4096]
    -t, --threads <N>        Số luồng CPU [mặc định: tự động theo số nhân vật lý]
        --temp <F>           Temperature [mặc định: 0.2]
        --top-p <F>          Ngưỡng Top-P [mặc định: 0.9]
        --rep-penalty <F>    Phạt lặp từ [mặc định: 1.05]
        --allow-cjk          Cho phép sinh chữ tiếng Trung (mặc định: chặn CJK)
    -h, --help               Hiển thị trợ giúp
    -V, --version            Hiển thị phiên bản"#
    );
}
