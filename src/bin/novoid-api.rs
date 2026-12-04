// src/bin/novoid-api.rs — Pure-Rust OpenAI-compatible HTTP server (zero external crates)
// Keeps the .asmbin model, tokenizer, and KV-cache Engine resident in RAM.
//
// Endpoints:
//   GET  /health
//   GET  /v1/models
//   POST /v1/chat/completions  (supports stream=false and stream=true SSE)
//
// Env / CLI configuration:
//   NOVOID_API_ADDR   (default: 127.0.0.1:8000)
//   NOVOID_MODEL      (optional path to .asmbin; default: AsmBin::load_auto)
//   NOVOID_CTX        (default: 4096)
//   NOVOID_THREADS    (default: 0 = physical cores)
//   NOVOID_MAX_TOKENS (default: 1024)
//   NOVOID_THINK      ("0" to disable <think> reasoning, default: enabled)
//   NOVOID_ALLOW_CJK  ("1" to allow CJK output, default: blocked)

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
use std::time::{SystemTime, UNIX_EPOCH};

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
    eprintln!("[novoid-api] Loading model...");
    let bin = AsmBin::load_auto(cfg.model_path.as_deref())?;
    eprintln!("[novoid-api] Loaded: {}", bin.source_desc);

    // Leak the AsmBin once for the process lifetime so Engine and AsmTokenizer hold 'static refs.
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
        ("GET", "/health") => write_json(&mut s, 200, "{\"status\":\"ok\"}"),
        ("GET", "/v1/models") | ("GET", "/models") => {
            let body = "{\"object\":\"list\",\"data\":[{\"id\":\"novoid-ai\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"Novoid Hà\"}]}";
            write_json(&mut s, 200, body)
        }
        ("POST", "/v1/chat/completions") | ("POST", "/chat/completions") => {
            handle_chat_completions(&mut s, &body, &state)
        }
        _ => write_json_error(&mut s, 404, "not found"),
    }
}

struct ChatRequest {
    model: String,
    messages: Vec<(String, String)>,
    max_tokens: Option<usize>,
    temperature: f32,
    top_p: f32,
    stream: bool,
}

fn handle_chat_completions(
    s: &mut TcpStream,
    body: &[u8],
    state: &Arc<Mutex<EngineState>>,
) -> io::Result<()> {
    let req = match parse_chat_request(body) {
        Some(r) if !r.messages.is_empty() => r,
        _ => return write_json_error(s, 400, "invalid JSON or missing messages[]"),
    };

    let mut st = state.lock().map_err(|_| io::Error::other("mutex poisoned"))?;
    let EngineState {
        tok,
        pool,
        engine,
        scratch,
        logits,
        cjk_mask,
        rng,
        default_max_tokens,
        default_think,
    } = &mut *st;

    let ctx_limit = engine.max_seq;
    let max_tokens = req.max_tokens.unwrap_or(*default_max_tokens).max(1);
    let think = *default_think;

    let mut msgs = req.messages;
    if !msgs.iter().any(|(r, _)| r == "system" || r == "developer") {
        msgs.insert(0, ("system".to_string(), DEFAULT_SYSTEM_PROMPT.to_string()));
    }

    // Trim oldest non-system messages if prompt exceeds context budget.
    let mut prompt_ids = build_messages_tokens(tok, &msgs, think, true);
    let max_prompt = ctx_limit.saturating_sub(64);
    while prompt_ids.len() > max_prompt && msgs.len() > 2 {
        if let Some(pos) = msgs.iter().position(|(r, _)| r != "system" && r != "developer") {
            msgs.remove(pos);
            prompt_ids = build_messages_tokens(tok, &msgs, think, true);
        } else {
            break;
        }
    }
    if prompt_ids.len() > max_prompt {
        let keep_from = prompt_ids.len() - max_prompt;
        prompt_ids.drain(..keep_from);
    }

    let prompt_tokens = prompt_ids.len();
    let mut pos = engine.prefill_tokens(pool, scratch, &prompt_ids, 0, Some(logits));

    let created = unix_timestamp();
    let model_esc = json_escape(&req.model);

    if req.stream {
        let hdr = "HTTP/1.1 200 OK\r\n\
                   Content-Type: text/event-stream; charset=utf-8\r\n\
                   Cache-Control: no-cache\r\n\
                   Access-Control-Allow-Origin: *\r\n\
                   Connection: close\r\n\r\n";
        s.write_all(hdr.as_bytes())?;

        // Initial role delta
        let init_chunk = format!(
            "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\",\"content\":\"\"}},\"finish_reason\":null}}]}}\n\n"
        );
        s.write_all(init_chunk.as_bytes())?;
        s.flush()?;
    }

    let mut history_window: Vec<u32> = Vec::with_capacity(96);
    let mut decoder = StreamDecoder::new();
    let mut full_reply = String::new();
    let mut completion_tokens = 0usize;

    if think {
        if req.stream {
            let open_think = format!(
                "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"<think>\\n\"}},\"finish_reason\":null}}]}}\n\n"
            );
            s.write_all(open_think.as_bytes())?;
            s.flush()?;
        } else {
            full_reply.push_str("<think>\n");
        }
    }

    apply_penalties_and_masks(logits, cjk_mask.as_deref(), &history_window, 1.05);
    let mut next = sample(logits, req.temperature, req.top_p, rng) as u32;

    loop {
        if next == engine.h.eos1 || next == engine.h.eos2 {
            break;
        }
        completion_tokens += 1;
        push_rep_window(tok, &mut history_window, next);

        let piece = if next == THINK_START {
            "<think>\n".to_string()
        } else if next == THINK_END {
            "\n</think>\n".to_string()
        } else {
            decoder.push(tok.token_bytes(next))
        };

        if !piece.is_empty() {
            if req.stream {
                let chunk = format!(
                    "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&piece)
                );
                if s.write_all(chunk.as_bytes()).is_err() || s.flush().is_err() {
                    return Ok(());
                }
            } else {
                full_reply.push_str(&piece);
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
        if req.stream {
            let chunk = format!(
                "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                json_escape(&tail)
            );
            let _ = s.write_all(chunk.as_bytes());
        } else {
            full_reply.push_str(&tail);
        }
    }

    if req.stream {
        let finish_reason = if completion_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        };
        let end_chunk = format!(
            "data: {{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}\n\ndata: [DONE]\n\n"
        );
        let _ = s.write_all(end_chunk.as_bytes());
        let _ = s.flush();
        Ok(())
    } else {
        let finish_reason = if completion_tokens >= max_tokens {
            "length"
        } else {
            "stop"
        };
        let total_tokens = prompt_tokens + completion_tokens;
        let resp_body = format!(
            "{{\"id\":\"chatcmpl-novoid\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}}}",
            json_escape(&full_reply)
        );
        write_json(s, 200, &resp_body)
    }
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

    let mut messages = Vec::new();
    if let Some(JsonVal::Arr(arr)) = root.get("messages") {
        for item in arr {
            let role = item
                .get("role")
                .and_then(|v| v.as_str())
                .unwrap_or("user")
                .to_string();
            let content = item
                .get("content")
                .map(extract_content_text)
                .unwrap_or_default();
            if !content.is_empty() {
                messages.push((role, content));
            }
        }
    }

    Some(ChatRequest {
        model,
        messages,
        max_tokens,
        temperature,
        top_p,
        stream,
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
