// src/bin/novoid-api.rs — Pure-Rust OpenAI-compatible HTTP server (zero external crates)
// Optimized for OpenCode & OpenCode Tools:
//   - Keeps .asmbin model, tokenizer, and KV-cache Engine resident in RAM
//   - Prefix KV-cache reuse across turns (avoids re-prefilling system prompt + tools)
//   - Supports OpenAI/OpenCode `tools`, `tool_calls`, and `role: "tool"` messages
//   - Supports both `stream: false` and `stream: true` (SSE)
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions

use novoid_ai::asmbin::AsmBin;
use novoid_ai::engine::{Engine, Scratch};
use novoid_ai::q8::ThreadPool;
use novoid_ai::tokenizer::{AsmTokenizer, StreamDecoder};
use novoid_ai::{
    apply_penalties_and_masks, build_messages_tokens, push_rep_window, sample, Rng,
    DEFAULT_SYSTEM_PROMPT, THINK_END, THINK_START,
};
use std::env;
use std::io::{self, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

struct ServerConfig {
    addr: String,
    model_path: Option<String>,
    ctx: usize,
    threads: usize,
    default_max_tokens: usize,
    default_think: bool,
    allow_cjk: bool,
}

impl ServerConfig {
    fn from_env_and_args() -> Result<Self, String> {
        let mut cfg = Self {
            addr: env::var("NOVOID_API_ADDR").unwrap_or_else(|_| "127.0.0.1:8000".into()),
            model_path: env::var("NOVOID_MODEL").ok().filter(|s| !s.is_empty()),
            ctx: env::var("NOVOID_CTX")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(4096),
            threads: env::var("NOVOID_THREADS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(0),
            default_max_tokens: env::var("NOVOID_MAX_TOKENS")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or(1024),
            default_think: env::var("NOVOID_THINK").map(|v| v != "0").unwrap_or(true),
            allow_cjk: env::var("NOVOID_ALLOW_CJK")
                .map(|v| v == "1")
                .unwrap_or(false),
        };

        let mut it = env::args().skip(1);
        while let Some(arg) = it.next() {
            match arg.as_str() {
                "-h" | "--help" => {
                    println!(
                        "novoid-api — OpenAI-compatible HTTP server for novoid-ai\n\
                         Options:\n\
                           --addr <HOST:PORT>   Bind address [default: 127.0.0.1:8000]\n\
                           -m, --model <PATH>   Path to .asmbin model\n\
                           -c, --ctx <N>        Max context length [default: 4096]\n\
                           -t, --threads <N>    Worker threads [default: auto]\n\
                           --think              Enable <think> reasoning [default: on]\n\
                           --nothink            Disable <think> reasoning\n\
                           --allow-cjk          Allow CJK characters"
                    );
                    std::process::exit(0);
                }
                "--addr" => cfg.addr = it.next().ok_or("--addr requires a value")?,
                "-m" | "--model" => cfg.model_path = Some(it.next().ok_or("-m requires a value")?),
                "-c" | "--ctx" => {
                    let v = it.next().ok_or("-c requires a value")?;
                    cfg.ctx = v.parse().map_err(|e| format!("invalid --ctx: {e}"))?;
                }
                "-t" | "--threads" => {
                    let v = it.next().ok_or("-t requires a value")?;
                    cfg.threads = v.parse().map_err(|e| format!("invalid --threads: {e}"))?;
                }
                "--think" => cfg.default_think = true,
                "--nothink" => cfg.default_think = false,
                "--allow-cjk" => cfg.allow_cjk = true,
                other => return Err(format!("unknown argument: {other}")),
            }
        }
        Ok(cfg)
    }
}

struct EngineState {
    tok: AsmTokenizer<'static>,
    pool: ThreadPool,
    engine: Engine<'static>,
    scratch: Scratch,
    logits: Vec<f32>,
    cjk_mask: Option<Vec<bool>>,
    cached_tokens: Vec<u32>,
    rng: Rng,
    default_max_tokens: usize,
    default_think: bool,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("[novoid-api] error: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cfg = ServerConfig::from_env_and_args()?;
    eprintln!("[novoid-api] Loading model (THP RAM)...");
    let bin = AsmBin::load_auto_resident(cfg.model_path.as_deref())?;
    eprintln!("[novoid-api] Loaded: {}", bin.source_desc);

    let bin_ref: &'static AsmBin = Box::leak(Box::new(bin));
    let tok = AsmTokenizer::from_asmbin(
        bin_ref.data(),
        bin_ref.h.off_tokenizer,
        bin_ref.h.vocab_size,
        bin_ref.h.ht_mask,
    )?;
    let pool = ThreadPool::new(cfg.threads);
    let engine = Engine::new(bin_ref, cfg.ctx)?;
    let scratch = engine.new_scratch();
    let logits = vec![0.0f32; engine.h.vocab_size];
    let cjk_mask = if cfg.allow_cjk {
        None
    } else {
        Some(tok.build_cjk_mask())
    };

    eprintln!(
        "[novoid-api] Ready! Qwen3 ({}L, dim={}, ctx={}, threads={}, think={})",
        engine.h.n_layers, engine.h.dim, engine.max_seq, pool.n_threads, cfg.default_think
    );

    let state = Arc::new(Mutex::new(EngineState {
        tok,
        pool,
        engine,
        scratch,
        logits,
        cjk_mask,
        cached_tokens: Vec::with_capacity(cfg.ctx),
        rng: Rng::new(42),
        default_max_tokens: cfg.default_max_tokens,
        default_think: cfg.default_think,
    }));

    let listener = TcpListener::bind(&cfg.addr)
        .map_err(|e| format!("failed to bind {}: {e}", cfg.addr))?;
    eprintln!("[novoid-api] Listening on http://{}", cfg.addr);
    eprintln!("[novoid-api] Endpoints: GET /health | GET /v1/models | POST /v1/chat/completions");

    for stream in listener.incoming() {
        match stream {
            Ok(s) => {
                let st = Arc::clone(&state);
                thread::spawn(move || {
                    if let Err(e) = handle_connection(s, st) {
                        eprintln!("[novoid-api] connection error: {e}");
                    }
                });
            }
            Err(e) => eprintln!("[novoid-api] accept error: {e}"),
        }
    }
    Ok(())
}

fn handle_connection(mut s: TcpStream, state: Arc<Mutex<EngineState>>) -> io::Result<()> {
    let (method, path, body) = match read_request(&mut s) {
        Ok(req) => req,
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(()),
        Err(e) => return Err(e),
    };

    let clean_path = path.split('?').next().unwrap_or(&path);

    match (method.as_str(), clean_path) {
        ("OPTIONS", _) => write_cors_preflight(&mut s),
        ("GET", "/health") => {
            eprintln!("[novoid-api] GET /health -> 200");
            write_json(&mut s, 200, "{\"status\":\"ok\"}")
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            eprintln!("[novoid-api] GET {clean_path} -> 200");
            let body = "{\"object\":\"list\",\"data\":[{\"id\":\"novoid-ai\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"Novoid Hà\"}]}";
            write_json(&mut s, 200, body)
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&mut s, &body, &state)
        }
        _ => {
            eprintln!("[novoid-api] {method} {clean_path} -> 404");
            write_json_error(&mut s, 404, "not found")
        }
    }
}

struct ToolDef {
    name: String,
    description: String,
    params_compact: String,
}

struct ChatRequest {
    model: String,
    messages: Vec<(String, String)>,
    tools: Vec<ToolDef>,
    max_tokens: Option<usize>,
    temperature: f32,
    top_p: f32,
    stream: bool,
    think: Option<bool>,
}

#[derive(Clone)]
struct ParsedToolCall {
    id: String,
    name: String,
    arguments: String,
}

fn handle_chat_completions(
    s: &mut TcpStream,
    body: &[u8],
    state: &Arc<Mutex<EngineState>>,
) -> io::Result<()> {
    let req = match parse_chat_request(body) {
        Some(r) if !r.messages.is_empty() => r,
        _ => {
            eprintln!("[novoid-api] POST /v1/chat/completions -> 400 invalid JSON");
            return write_json_error(s, 400, "invalid JSON or missing messages[]");
        }
    };

    let mut st = state.lock().map_err(|_| io::Error::other("mutex poisoned"))?;
    let EngineState {
        tok,
        pool,
        engine,
        scratch,
        logits,
        cjk_mask,
        cached_tokens,
        rng,
        default_max_tokens,
        default_think,
    } = &mut *st;

    let ctx_limit = engine.max_seq;
    let max_tokens = req.max_tokens.unwrap_or(*default_max_tokens).max(1);
    let think = if let Some(explicit) = req.think {
        explicit
    } else if req.max_tokens.is_some_and(|m| m <= 96) {
        false
    } else {
        *default_think
    };
    let has_tools = !req.tools.is_empty();
    let msg_count = req.messages.len();
    let tool_count = req.tools.len();

    let mut msgs = prepare_messages(req.messages, &req.tools);

    // Fit within ctx_limit leaving room for generation.
    let reserve_gen = max_tokens.min(512).max(128);
    let max_prompt = ctx_limit.saturating_sub(reserve_gen);
    let mut prompt_ids = build_messages_tokens(tok, &msgs, think, true);

    while prompt_ids.len() > max_prompt && msgs.len() > 2 {
        // Remove oldest non-system message first.
        if let Some(pos) = msgs.iter().position(|(r, _)| r != "system" && r != "developer") {
            msgs.remove(pos);
            prompt_ids = build_messages_tokens(tok, &msgs, think, true);
        } else {
            break;
        }
    }
    if prompt_ids.len() > max_prompt {
        // Preserve system message framing; trim the oversized non-system content instead.
        if let Some((_, content)) = msgs.iter_mut().rfind(|(r, _)| r != "system" && r != "developer") {
            let target_chars = (max_prompt.saturating_sub(256)) * 2;
            let total_chars = content.chars().count();
            if total_chars > target_chars && target_chars > 64 {
                let tail: String = content.chars().skip(total_chars - target_chars).collect();
                *content = format!("[...truncated...]\n{tail}");
                prompt_ids = build_messages_tokens(tok, &msgs, think, true);
            }
        }
        if prompt_ids.len() > max_prompt {
            let keep_from = prompt_ids.len() - max_prompt;
            prompt_ids.drain(..keep_from);
        }
    }

    let prompt_tokens = prompt_ids.len();

    // Prefix KV-cache reuse: only prefill tokens that differ from cached_tokens.
    let lcp = cached_tokens
        .iter()
        .zip(prompt_ids.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(prompt_ids.len().saturating_sub(1));

    let pf_tokens = prompt_tokens - lcp;
    eprintln!(
        "[novoid-api] POST /v1/chat/completions stream={} msgs={} tools={} think={} prompt={} (kv_hit={}, prefill={})",
        req.stream, msg_count, tool_count, think, prompt_tokens, lcp, pf_tokens
    );

    let t_pf = Instant::now();
    let mut pos = engine.prefill_tokens(pool, scratch, &prompt_ids[lcp..], lcp, Some(logits));
    let pf_ms = t_pf.elapsed().as_secs_f64() * 1000.0;
    cached_tokens.clear();
    cached_tokens.extend_from_slice(&prompt_ids);

    let created = unix_timestamp();
    let model_esc = json_escape(&req.model);

    if req.stream {
        let hdr = "HTTP/1.1 200 OK\r\n\
                   Content-Type: text/event-stream; charset=utf-8\r\n\
                   Cache-Control: no-cache\r\n\
                   Access-Control-Allow-Origin: *\r\n\
                   Connection: close\r\n\r\n";
        s.write_all(hdr.as_bytes())?;

        let init_chunk = format!(
            "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}\n\n"
        );
        s.write_all(init_chunk.as_bytes())?;
        s.flush()?;
    }

    let mut history_window: Vec<u32> = Vec::with_capacity(96);
    let mut decoder = StreamDecoder::new();
    let mut reasoning_output = String::new();
    let mut visible_output = String::new();
    let mut completion_tokens = 0usize;
    let mut think_tokens = 0usize;
    let mut in_think = think;
    let mut skip_leading_nl = false;
    let mut in_tool_tag = false;
    let mut stream_hold = String::new();

    let t_dec = Instant::now();
    apply_penalties_and_masks(logits, cjk_mask.as_deref(), &history_window, 1.05);
    let mut next = sample(logits, req.temperature, req.top_p, rng) as u32;

    loop {
        if next == engine.h.eos1 || next == engine.h.eos2 {
            break;
        }
        completion_tokens += 1;
        cached_tokens.push(next);
        push_rep_window(tok, &mut history_window, next);

        if next == THINK_START {
            if !in_think {
                let tail = decoder.finish();
                if !tail.is_empty() {
                    emit_visible_piece(
                        s,
                        req.stream,
                        created,
                        &model_esc,
                        has_tools,
                        &mut in_tool_tag,
                        &mut stream_hold,
                        &mut visible_output,
                        &tail,
                    )?;
                }
                if req.stream && !in_tool_tag && !stream_hold.is_empty() {
                    send_sse_field(s, created, &model_esc, "content", &stream_hold)?;
                    stream_hold.clear();
                }
                in_think = true;
            }
            think_tokens += 1;
        } else if next == THINK_END {
            think_tokens += 1;
            let tail = decoder.finish();
            if !tail.is_empty() {
                reasoning_output.push_str(&tail);
                if req.stream {
                    send_sse_field(s, created, &model_esc, "reasoning_content", &tail)?;
                }
            }
            in_think = false;
            skip_leading_nl = true;
        } else {
            if in_think {
                think_tokens += 1;
            }
            let piece = decoder.push(tok.token_bytes(next));
            if !piece.is_empty() {
                if in_think {
                    reasoning_output.push_str(&piece);
                    if req.stream {
                        send_sse_field(s, created, &model_esc, "reasoning_content", &piece)?;
                    }
                } else {
                    let text = if skip_leading_nl {
                        let trimmed = piece.trim_start_matches(['\r', '\n']);
                        if !trimmed.is_empty() {
                            skip_leading_nl = false;
                        }
                        trimmed
                    } else {
                        piece.as_str()
                    };
                    if !text.is_empty() {
                        emit_visible_piece(
                            s,
                            req.stream,
                            created,
                            &model_esc,
                            has_tools,
                            &mut in_tool_tag,
                            &mut stream_hold,
                            &mut visible_output,
                            text,
                        )?;
                    }
                }
            }
        }

        if completion_tokens >= max_tokens || pos >= ctx_limit {
            break;
        }
        engine.forward_token(pool, scratch, next, pos, Some(logits));
        pos += 1;
        apply_penalties_and_masks(logits, cjk_mask.as_deref(), &history_window, 1.05);
        next = sample(logits, req.temperature, req.top_p, rng) as u32;
    }

    let tail = decoder.finish();
    if !tail.is_empty() {
        if in_think {
            reasoning_output.push_str(&tail);
            if req.stream {
                let _ = send_sse_field(s, created, &model_esc, "reasoning_content", &tail);
            }
        } else {
            let text = if skip_leading_nl {
                tail.trim_start_matches(['\r', '\n'])
            } else {
                tail.as_str()
            };
            if !text.is_empty() {
                visible_output.push_str(text);
                if req.stream && !in_tool_tag {
                    stream_hold.push_str(text);
                }
            }
        }
    }

    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
    let (clean_text, tool_calls) = if has_tools {
        extract_tool_calls(&visible_output)
    } else {
        (visible_output.trim().to_string(), Vec::new())
    };

    let finish_reason = if !tool_calls.is_empty() {
        "tool_calls"
    } else if completion_tokens >= max_tokens {
        "length"
    } else {
        "stop"
    };
    let total_tokens = prompt_tokens + completion_tokens;
    let pf_tps = pf_tokens as f64 * 1000.0 / pf_ms.max(0.001);
    let dec_tps = completion_tokens.saturating_sub(1).max(1) as f64 * 1000.0 / dec_ms.max(0.001);
    eprintln!(
        "[novoid-api] done: finish={finish_reason} prefill={pf_tokens}tok/{pf_ms:.0}ms ({pf_tps:.1} tok/s) gen={completion_tokens}tok (think={think_tokens}, out={})/{dec_ms:.0}ms ({dec_tps:.1} tok/s)",
        completion_tokens.saturating_sub(think_tokens)
    );

    if req.stream {
        if !in_tool_tag && !stream_hold.is_empty() {
            let _ = send_sse_field(s, created, &model_esc, "content", &stream_hold);
        }
        for (idx, tc) in tool_calls.iter().enumerate() {
            let tc_chunk = format!(
                "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{idx},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                json_escape(&tc.id),
                json_escape(&tc.name),
                json_escape(&tc.arguments)
            );
            let _ = s.write_all(tc_chunk.as_bytes());
        }
        let end_chunk = format!(
            "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}}}\n\ndata: [DONE]\n\n"
        );
        let _ = s.write_all(end_chunk.as_bytes());
        let _ = s.flush();
        Ok(())
    } else {
        let tool_calls_json = if tool_calls.is_empty() {
            String::new()
        } else {
            let items: Vec<String> = tool_calls
                .iter()
                .map(|tc| {
                    format!(
                        "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
                        json_escape(&tc.id),
                        json_escape(&tc.name),
                        json_escape(&tc.arguments)
                    )
                })
                .collect();
            format!(",\"tool_calls\":[{}]", items.join(","))
        };
        let reasoning_json = if reasoning_output.trim().is_empty() {
            String::new()
        } else {
            format!(",\"reasoning_content\":\"{}\"", json_escape(reasoning_output.trim()))
        };
        let content_json = if clean_text.is_empty() && !tool_calls.is_empty() {
            "null".to_string()
        } else {
            format!("\"{}\"", json_escape(&clean_text))
        };
        let resp_body = format!(
            "{{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json}{reasoning_json}{tool_calls_json}}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}}}"
        );
        write_json(s, 200, &resp_body)
    }
}

#[allow(clippy::too_many_arguments)]
fn emit_visible_piece(
    s: &mut TcpStream,
    stream: bool,
    created: u64,
    model_esc: &str,
    has_tools: bool,
    in_tool_tag: &mut bool,
    stream_hold: &mut String,
    visible_output: &mut String,
    text: &str,
) -> io::Result<()> {
    visible_output.push_str(text);
    if !stream || *in_tool_tag {
        return Ok(());
    }
    if has_tools {
        stream_hold.push_str(text);
        if let Some(idx) = stream_hold.find("<tool_call>") {
            let visible = &stream_hold[..idx];
            if !visible.is_empty() {
                send_sse_field(s, created, model_esc, "content", visible)?;
            }
            stream_hold.clear();
            *in_tool_tag = true;
        } else if !might_be_tag_prefix(stream_hold, "<tool_call>") {
            send_sse_field(s, created, model_esc, "content", stream_hold)?;
            stream_hold.clear();
        }
    } else {
        send_sse_field(s, created, model_esc, "content", text)?;
    }
    Ok(())
}

fn send_sse_field(
    s: &mut TcpStream,
    created: u64,
    model_esc: &str,
    field: &str,
    text: &str,
) -> io::Result<()> {
    let chunk = format!(
        "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"{field}\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
        json_escape(text)
    );
    s.write_all(chunk.as_bytes())?;
    s.flush()
}

fn might_be_tag_prefix(buf: &str, tag: &str) -> bool {
    let tail_len = buf.len().min(tag.len().saturating_sub(1));
    for n in 1..=tail_len {
        if buf.is_char_boundary(buf.len() - n) && tag.starts_with(&buf[buf.len() - n..]) {
            return true;
        }
    }
    false
}

/// Builds a compact system prompt + Qwen3 `<tools>` block so OpenCode's large system prompt
/// and tool list stay fast to prefill and fit cleanly inside the context window.
fn prepare_messages(mut msgs: Vec<(String, String)>, tools: &[ToolDef]) -> Vec<(String, String)> {
    let has_sys = msgs.iter().any(|(r, _)| r == "system" || r == "developer");
    if !has_sys {
        msgs.insert(0, ("system".to_string(), DEFAULT_SYSTEM_PROMPT.to_string()));
    } else {
        for (r, c) in &mut msgs {
            if r != "system" && r != "developer" {
                continue;
            }
            if !tools.is_empty() && c.chars().count() > 900 {
                // Keep Novoid AI persona + short workspace/env lines instead of OpenCode's multi-KB prompt.
                let env_lines: String = c
                    .lines()
                    .filter(|line| {
                        let t = line.trim();
                        t.starts_with("Working directory:")
                            || t.starts_with("Platform:")
                            || t.starts_with("Today's date:")
                            || t.starts_with("Is directory a git repo:")
                    })
                    .take(4)
                    .collect::<Vec<_>>()
                    .join("\n");
                if env_lines.is_empty() {
                    *c = DEFAULT_SYSTEM_PROMPT.to_string();
                } else {
                    *c = format!("{DEFAULT_SYSTEM_PROMPT}\n\nEnvironment:\n{env_lines}");
                }
            } else if c.chars().count() > 1800 {
                let head: String = c.chars().take(1500).collect();
                *c = format!("{head}\n[System prompt compacted]");
            }
        }
    }

    if !tools.is_empty() {
        let mut tool_block = String::from(
            "\n\n# Tools\nOnly call a tool when needed to inspect files or run commands; for greetings or general questions, answer directly.\nTo call a tool, output ONLY:\n<tool_call>\n{\"name\":\"<name>\",\"arguments\":{...}}\n</tool_call>\n\n<tools>\n",
        );
        const MAX_TOOLS_CHARS: usize = 2200;
        for t in tools {
            let line = format!("- {}({}): {}\n", t.name, t.params_compact, t.description);
            if tool_block.len() + line.len() > MAX_TOOLS_CHARS {
                break;
            }
            tool_block.push_str(&line);
        }
        tool_block.push_str("</tools>");
        if let Some((_, sys_content)) = msgs
            .iter_mut()
            .find(|(r, _)| r == "system" || r == "developer")
        {
            sys_content.push_str(&tool_block);
        }
    }
    msgs
}

fn extract_tool_calls(raw: &str) -> (String, Vec<ParsedToolCall>) {
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(raw.len());
    let mut rest = raw;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after_start = &rest[start + "<tool_call>".len()..];
        if let Some(end) = after_start.find("</tool_call>") {
            let inner = after_start[..end].trim();
            if let Some(tc) = parse_tool_call_json(inner, idx) {
                calls.push(tc);
                idx += 1;
            }
            rest = &after_start[end + "</tool_call>".len()..];
        } else {
            // Unclosed tag: try parsing anyway
            if let Some(tc) = parse_tool_call_json(after_start.trim(), idx) {
                calls.push(tc);
            }
            rest = "";
            break;
        }
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

fn parse_tool_call_json(s: &str, idx: usize) -> Option<ParsedToolCall> {
    let mut parser = JsonParser {
        b: s.as_bytes(),
        i: 0,
    };
    let val = parser.parse()?;
    let name = val.get("name")?.as_str()?.to_string();
    let args_val = val.get("arguments").unwrap_or(&JsonVal::Null);
    let arguments = match args_val {
        JsonVal::Str(st) => st.clone(),
        other => other.to_json_string(),
    };
    Some(ParsedToolCall {
        id: format!("call_novoid_{idx}"),
        name,
        arguments,
    })
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ============================================================================
// Minimal HTTP/1.1 Reader & Writers
// ============================================================================

fn read_request(s: &mut TcpStream) -> io::Result<(String, String, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

    let header_end = loop {
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos + 4;
        }
        let n = s.read(&mut tmp)?;
        if n == 0 {
            return Err(io::Error::new(io::ErrorKind::UnexpectedEof, "empty request"));
        }
        buf.extend_from_slice(&tmp[..n]);
        if buf.len() > 1 << 20 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "header too large"));
        }
    };

    let head = String::from_utf8_lossy(&buf[..header_end]).to_string();
    let mut lines = head.lines();
    let request_line = lines.next().unwrap_or("");
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            if k.trim().eq_ignore_ascii_case("content-length") {
                content_length = v.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body = buf[header_end..].to_vec();
    while body.len() < content_length {
        let n = s.read(&mut tmp)?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&tmp[..n]);
    }
    body.truncate(content_length);

    Ok((method, path, body))
}

fn write_cors_preflight(s: &mut TcpStream) -> io::Result<()> {
    let resp = "HTTP/1.1 204 No Content\r\n\
                Access-Control-Allow-Origin: *\r\n\
                Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
                Access-Control-Allow-Headers: *\r\n\
                Content-Length: 0\r\n\
                Connection: close\r\n\r\n";
    s.write_all(resp.as_bytes())
}

fn write_json_error(s: &mut TcpStream, code: u16, msg: &str) -> io::Result<()> {
    let body = format!("{{\"error\":{{\"message\":\"{}\"}}}}", json_escape(msg));
    write_json(s, code, &body)
}

fn write_json(s: &mut TcpStream, code: u16, body: &str) -> io::Result<()> {
    let status = match code {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        500 => "Internal Server Error",
        _ => "Unknown",
    };
    let resp = format!(
        "HTTP/1.1 {code} {status}\r\n\
         Content-Type: application/json; charset=utf-8\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Content-Length: {}\r\n\
         Connection: close\r\n\r\n{}",
        body.len(),
        body
    );
    s.write_all(resp.as_bytes())
}

// ============================================================================
// Zero-dependency Recursive-Descent JSON Parser for OpenAI Chat Completions
// ============================================================================

#[derive(Debug)]
enum JsonVal {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().rev().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    fn as_f64(&self) -> Option<f64> {
        match self {
            JsonVal::Num(n) => Some(*n),
            _ => None,
        }
    }
    fn as_bool(&self) -> Option<bool> {
        match self {
            JsonVal::Bool(b) => Some(*b),
            _ => None,
        }
    }
    fn to_json_string(&self) -> String {
        match self {
            JsonVal::Null => "null".to_string(),
            JsonVal::Bool(b) => b.to_string(),
            JsonVal::Num(n) => n.to_string(),
            JsonVal::Str(s) => format!("\"{}\"", json_escape(s)),
            JsonVal::Arr(arr) => {
                let items: Vec<String> = arr.iter().map(JsonVal::to_json_string).collect();
                format!("[{}]", items.join(","))
            }
            JsonVal::Obj(entries) => {
                let items: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", json_escape(k), v.to_json_string()))
                    .collect();
                format!("{{{}}}", items.join(","))
            }
        }
    }
}

struct JsonParser<'a> {
    b: &'a [u8],
    i: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while self.i < self.b.len() && self.b[self.i].is_ascii_whitespace() {
            self.i += 1;
        }
    }

    fn parse(&mut self) -> Option<JsonVal> {
        self.skip_ws();
        let &ch = self.b.get(self.i)?;
        match ch {
            b'"' => self.parse_str().map(JsonVal::Str),
            b'{' => self.parse_obj(),
            b'[' => self.parse_arr(),
            b't' => {
                if self.b.get(self.i..self.i + 4) == Some(b"true") {
                    self.i += 4;
                    Some(JsonVal::Bool(true))
                } else {
                    None
                }
            }
            b'f' => {
                if self.b.get(self.i..self.i + 5) == Some(b"false") {
                    self.i += 5;
                    Some(JsonVal::Bool(false))
                } else {
                    None
                }
            }
            b'n' => {
                if self.b.get(self.i..self.i + 4) == Some(b"null") {
                    self.i += 4;
                    Some(JsonVal::Null)
                } else {
                    None
                }
            }
            b'-' | b'0'..=b'9' => self.parse_num().map(JsonVal::Num),
            _ => None,
        }
    }

    fn parse_str(&mut self) -> Option<String> {
        if self.b.get(self.i) != Some(&b'"') {
            return None;
        }
        self.i += 1;
        let mut out = String::new();
        while self.i < self.b.len() {
            match self.b[self.i] {
                b'"' => {
                    self.i += 1;
                    return Some(out);
                }
                b'\\' => {
                    self.i += 1;
                    let esc = *self.b.get(self.i)?;
                    match esc {
                        b'n' => out.push('\n'),
                        b't' => out.push('\t'),
                        b'r' => out.push('\r'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'u' => {
                            let hex = std::str::from_utf8(self.b.get(self.i + 1..self.i + 5)?).ok()?;
                            let cp = u32::from_str_radix(hex, 16).ok()?;
                            if let Some(ch) = char::from_u32(cp) {
                                out.push(ch);
                            }
                            self.i += 4;
                        }
                        other => out.push(other as char),
                    }
                    self.i += 1;
                }
                _ => {
                    let start = self.i;
                    while self.i < self.b.len() && self.b[self.i] != b'"' && self.b[self.i] != b'\\'
                    {
                        self.i += 1;
                    }
                    out.push_str(&String::from_utf8_lossy(&self.b[start..self.i]));
                }
            }
        }
        None
    }

    fn parse_num(&mut self) -> Option<f64> {
        let start = self.i;
        while self.i < self.b.len() {
            let c = self.b[self.i];
            if c.is_ascii_digit() || matches!(c, b'-' | b'+' | b'.' | b'e' | b'E') {
                self.i += 1;
            } else {
                break;
            }
        }
        std::str::from_utf8(&self.b[start..self.i]).ok()?.parse().ok()
    }

    fn parse_arr(&mut self) -> Option<JsonVal> {
        self.i += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b']') {
            self.i += 1;
            return Some(JsonVal::Arr(items));
        }
        loop {
            items.push(self.parse()?);
            self.skip_ws();
            match self.b.get(self.i)? {
                b',' => self.i += 1,
                b']' => {
                    self.i += 1;
                    return Some(JsonVal::Arr(items));
                }
                _ => return None,
            }
        }
    }

    fn parse_obj(&mut self) -> Option<JsonVal> {
        self.i += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.b.get(self.i) == Some(&b'}') {
            self.i += 1;
            return Some(JsonVal::Obj(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_str()?;
            self.skip_ws();
            if self.b.get(self.i) != Some(&b':') {
                return None;
            }
            self.i += 1;
            let val = self.parse()?;
            entries.push((key, val));
            self.skip_ws();
            match self.b.get(self.i)? {
                b',' => self.i += 1,
                b'}' => {
                    self.i += 1;
                    return Some(JsonVal::Obj(entries));
                }
                _ => return None,
            }
        }
    }
}

fn extract_content_text(val: &JsonVal) -> String {
    match val {
        JsonVal::Str(s) => s.clone(),
        JsonVal::Arr(parts) => {
            let mut out = String::new();
            for p in parts {
                if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                    if !out.is_empty() {
                        out.push('\n');
                    }
                    out.push_str(t);
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn format_params_compact(params: Option<&JsonVal>) -> String {
    let Some(JsonVal::Obj(props)) = params.and_then(|p| p.get("properties")) else {
        return String::new();
    };
    let required: Vec<&str> = params
        .and_then(|p| p.get("required"))
        .and_then(|r| match r {
            JsonVal::Arr(arr) => Some(arr.iter().filter_map(|v| v.as_str()).collect()),
            _ => None,
        })
        .unwrap_or_default();

    let fields: Vec<String> = props
        .iter()
        .map(|(k, v)| {
            let ty = v.get("type").and_then(|t| t.as_str()).unwrap_or("any");
            if required.contains(&k.as_str()) {
                format!("{k}:{ty}*")
            } else {
                format!("{k}:{ty}")
            }
        })
        .collect();
    fields.join(", ")
}

fn parse_chat_request(body: &[u8]) -> Option<ChatRequest> {
    let mut parser = JsonParser { b: body, i: 0 };
    let root = parser.parse()?;
    let model = root
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("novoid-ai")
        .to_string();
    let max_tokens = root
        .get("max_tokens")
        .or_else(|| root.get("max_completion_tokens"))
        .and_then(|v| v.as_f64())
        .map(|n| n.max(1.0) as usize);
    let temperature = root
        .get("temperature")
        .and_then(|v| v.as_f64())
        .map(|n| n as f32)
        .unwrap_or(0.2);
    let top_p = root
        .get("top_p")
        .and_then(|v| v.as_f64())
        .map(|n| n as f32)
        .unwrap_or(0.9);
    let stream = root
        .get("stream")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let think = root
        .get("enable_thinking")
        .or_else(|| root.get("think"))
        .or_else(|| root.get("chat_template_kwargs").and_then(|k| k.get("enable_thinking")))
        .and_then(|v| v.as_bool())
        .or_else(|| {
            root.get("reasoning_effort")
                .and_then(|v| v.as_str())
                .map(|s| s != "none")
        });

    let mut messages = Vec::new();
    if let Some(JsonVal::Arr(arr)) = root.get("messages") {
        for item in arr {
            let role = item
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let mut content = item
                .get("content")
                .map(extract_content_text)
                .unwrap_or_default();

            if role == "assistant" {
                if let Some(JsonVal::Arr(tcs)) = item.get("tool_calls") {
                    for tc in tcs {
                        if let Some(func) = tc.get("function") {
                            let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                            let args = func.get("arguments").and_then(|v| v.as_str()).unwrap_or("{}");
                            if !name.is_empty() {
                                if !content.is_empty() {
                                    content.push('\n');
                                }
                                content.push_str(&format!(
                                    "<tool_call>\n{{\"name\":\"{}\",\"arguments\":{}}}\n</tool_call>",
                                    json_escape(name),
                                    args
                                ));
                            }
                        }
                    }
                }
            }

            if role == "tool" {
                let wrapped = format!("<tool_response>\n{content}\n</tool_response>");
                messages.push(("user".to_string(), wrapped));
            } else if !content.is_empty() {
                messages.push((role, content));
            }
        }
    }

    let mut tools = Vec::new();
    if let Some(JsonVal::Arr(arr)) = root.get("tools") {
        for item in arr {
            let func = item.get("function").unwrap_or(item);
            let Some(name) = func.get("name").and_then(|v| v.as_str()) else {
                continue;
            };
            let raw_desc = func.get("description").and_then(|v| v.as_str()).unwrap_or("");
            let desc: String = raw_desc
                .lines()
                .next()
                .unwrap_or("")
                .chars()
                .take(60)
                .collect();
            let params_compact = format_params_compact(func.get("parameters"));
            tools.push(ToolDef {
                name: name.to_string(),
                description: desc,
                params_compact,
            });
        }
    }

    Some(ChatRequest {
        model,
        messages,
        tools,
        max_tokens,
        temperature: temperature.max(0.0),
        top_p: top_p.clamp(0.05, 1.0),
        stream,
        think,
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}
