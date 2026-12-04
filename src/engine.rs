// ============================================================================
// engine.rs — Pure-Rust Qwen3 Transformer Forward Pass, Batched Prefill,
//             and KV-Cache Engine (supports Q8_0 and Q4_0 .asmbin models)
// ============================================================================

use crate::asmbin::{align64, AsmBin, Header};
use crate::q8::{dequant_row, quantize_into, Q8Mat, ThreadPool};

pub const PREFILL_BATCH_MAX: usize = 32;

pub struct Layer<'a> {
    pub input_norm: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub post_norm: Vec<f32>,
    pub w_qkv: Q8Mat<'a>,
    pub wo: Q8Mat<'a>,
    pub w_gate_up: Q8Mat<'a>,
    pub wdown: Q8Mat<'a>,
}

pub struct Rope {
    cos: Vec<f32>,
    sin: Vec<f32>,
    half: usize,
}

#[inline]
fn round_ties_even_f64(x: f64) -> f64 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        let f = x.floor();
        if (f as i64) & 1 == 0 {
            f
        } else {
            f + 1.0
        }
    } else {
        r
    }
}

fn asm_log_f64(x: f64) -> f64 {
    const LN2_FULL: f64 = 0.69314718055994530942;
    const SQRT2: f64 = 1.4142135623730951;
    const INV3: f64 = 0.33333333333333333333;
    const INV5: f64 = 0.2;
    const INV7: f64 = 0.14285714285714285714;
    const INV9: f64 = 0.11111111111111111111;
    const INV11: f64 = 0.09090909090909090909;
    const INV13: f64 = 0.07692307692307692308;

    let bits = x.to_bits();
    let mut e = (((bits >> 52) & 0x7ff) as i64) - 1023;
    let mut m = f64::from_bits((bits & 0x000f_ffff_ffff_ffff) | 0x3ff0_0000_0000_0000);
    if m >= SQRT2 {
        m *= 0.5;
        e += 1;
    }
    let u = (m - 1.0) / (m + 1.0);
    let u2 = u * u;
    let mut p = INV13;
    p = p.mul_add(u2, INV11);
    p = p.mul_add(u2, INV9);
    p = p.mul_add(u2, INV7);
    p = p.mul_add(u2, INV5);
    p = p.mul_add(u2, INV3);
    p = p.mul_add(u2, 1.0);
    let pu = p * u;
    let lnm = pu + pu;
    (e as f64).mul_add(LN2_FULL, lnm)
}

fn asm_exp_f64(x: f64) -> f64 {
    const LOG2E: f64 = 1.44269504088896340736;
    const LN2_HI: f64 = 0.69314718055994530942;
    const LN2_LO: f64 = 0.0;
    const E3: f64 = 0.16666666666666666667;
    const E4: f64 = 0.04166666666666666667;
    const E5: f64 = 0.00833333333333333333;
    const E6: f64 = 0.00138888888888888889;
    const E7: f64 = 0.00019841269841269841;
    const E8: f64 = 0.00002480158730158730;
    const E9: f64 = 0.00000275573192239859;
    const E10: f64 = 0.00000027557319223986;

    let kf = round_ties_even_f64(x * LOG2E);
    let k = kf as i64;
    let mut r = (-kf).mul_add(LN2_HI, x);
    r = (-kf).mul_add(LN2_LO, r);
    let mut p = E10;
    p = p.mul_add(r, E9);
    p = p.mul_add(r, E8);
    p = p.mul_add(r, E7);
    p = p.mul_add(r, E6);
    p = p.mul_add(r, E5);
    p = p.mul_add(r, E4);
    p = p.mul_add(r, E3);
    p = p.mul_add(r, 0.5);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    let pow2 = f64::from_bits(((k + 1023) as u64) << 52);
    p * pow2
}

fn asm_sincos_f64(angle: f64) -> (f64, f64) {
    const INV_PIO2: f64 = 0.63661977236758134308;
    const SIN_S1: f64 = -0.16666666666666666667;
    const SIN_S2: f64 = 0.00833333333333333333;
    const SIN_S3: f64 = -0.00019841269841269841;
    const SIN_S4: f64 = 0.00000275573192239859;
    const SIN_S5: f64 = -0.00000002505210838544;
    const COS_C1: f64 = -0.5;
    const COS_C2: f64 = 0.04166666666666666667;
    const COS_C3: f64 = -0.00138888888888888889;
    const COS_C4: f64 = 0.00002480158730158730;
    const COS_C5: f64 = -0.00000027557319223986;

    let pio2_hi = f64::from_bits(0x3FF921FB54400000);
    let pio2_lo = f64::from_bits(0x3DD0B4611A626331);

    let qf = round_ties_even_f64(angle * INV_PIO2);
    let q = qf as i64;
    let qd = q as f64;
    let mut r = (-qd).mul_add(pio2_hi, angle);
    r = (-qd).mul_add(pio2_lo, r);
    let r2 = r * r;

    let mut s = SIN_S5;
    s = s.mul_add(r2, SIN_S4);
    s = s.mul_add(r2, SIN_S3);
    s = s.mul_add(r2, SIN_S2);
    s = s.mul_add(r2, SIN_S1);
    s = s.mul_add(r2, 1.0);
    s *= r;

    let mut c = COS_C5;
    c = c.mul_add(r2, COS_C4);
    c = c.mul_add(r2, COS_C3);
    c = c.mul_add(r2, COS_C2);
    c = c.mul_add(r2, COS_C1);
    c = c.mul_add(r2, 1.0);

    match q & 3 {
        0 => (s, c),
        1 => (c, -s),
        2 => (-s, -c),
        _ => (-c, s),
    }
}

impl Rope {
    pub fn new(max_seq: usize, head_dim: usize, theta: f32) -> Self {
        let half = head_dim / 2;
        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        let step = -asm_log_f64(theta as f64) / head_dim as f64;
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| asm_exp_f64((2 * i) as f64 * step))
            .collect();
        for pos in 0..max_seq {
            let p = pos as f64;
            for i in 0..half {
                let (s, c) = asm_sincos_f64(p * inv_freq[i]);
                sin[pos * half + i] = s as f32;
                cos[pos * half + i] = c as f32;
            }
        }
        Self { cos, sin, half }
    }

    #[inline]
    pub fn apply(&self, v: &mut [f32], pos: usize) {
        let half = self.half;
        let base = pos * half;
        for i in 0..half {
            let x1 = v[i];
            let x2 = v[i + half];
            let c = self.cos[base + i];
            let s = self.sin[base + i];
            v[i] = (-x2).mul_add(s, x1 * c);
            v[i + half] = x1.mul_add(s, x2 * c);
        }
    }
}

pub struct Scratch {
    pub h: Vec<f32>,
    pub norm: Vec<f32>,
    pub qkv: Vec<f32>,
    pub attn: Vec<f32>,
    pub o: Vec<f32>,
    pub gate_up: Vec<f32>,
    pub act: Vec<f32>,
    pub down: Vec<f32>,
    pub xq: Vec<i8>,
    pub xs: Vec<f32>,
    pub scores: Vec<f32>,
    // Batched prefill scratch buffers (up to PREFILL_BATCH_MAX tokens)
    pub b_h: Vec<f32>,
    pub b_norm: Vec<f32>,
    pub b_qkv: Vec<f32>,
    pub b_attn: Vec<f32>,
    pub b_o: Vec<f32>,
    pub b_gate_up: Vec<f32>,
    pub b_act: Vec<f32>,
    pub b_down: Vec<f32>,
    pub b_xq: Vec<i8>,
    pub b_xs: Vec<f32>,
}

pub struct Engine<'a> {
    pub h: Header,
    pub layers: Vec<Layer<'a>>,
    pub embed: Q8Mat<'a>,
    pub lm_head: Option<Q8Mat<'a>>,
    pub final_norm: Vec<f32>,
    pub rope: Rope,
    pub kv_k: Vec<Vec<f32>>,
    pub kv_v: Vec<Vec<f32>>,
    pub max_seq: usize,
}

impl<'a> Engine<'a> {
    pub fn new(bin: &'a AsmBin, ctx_limit: usize) -> Result<Self, String> {
        let h = bin.h.clone();
        let d = bin.data();
        let fp16 = h.fp16_scales();
        let q4_layers = h.q4_layers();
        let q4_embed = h.q4_embed() && h.off_lm_head == 0;
        let dim = h.dim;
        let hd = h.head_dim;
        let q_dim = h.q_dim();
        let kv_dim = h.kv_dim();
        let hidden = h.hidden_dim;
        let n_layers = h.n_layers;
        let stride = h.layer_stride as usize;

        let embed_off = h.off_embed as usize;
        let embed = Q8Mat::new_with_q4(&d[embed_off..], h.vocab_size, dim, fp16, q4_embed);
        let lm_head = if h.off_lm_head != 0 {
            let o = h.off_lm_head as usize;
            Some(Q8Mat::new_with_q4(&d[o..], h.vocab_size, dim, fp16, false))
        } else {
            None
        };

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let start = h.off_layers as usize + l * stride;
            let mut p = start;
            let input_norm = read_f32s(d, p, dim);
            p += dim * 4;
            let q_norm = read_f32s(d, p, hd);
            p += hd * 4;
            let k_norm = read_f32s(d, p, hd);
            p += hd * 4;
            let post_norm = read_f32s(d, p, dim);
            p += dim * 4;
            p = align64(p);

            let qkv_rows = q_dim + 2 * kv_dim;
            let w_qkv = Q8Mat::new_with_q4(&d[p..], qkv_rows, dim, fp16, q4_layers);
            p += w_qkv.bytes();
            p = align64(p);

            let wo = Q8Mat::new_with_q4(&d[p..], dim, q_dim, fp16, q4_layers);
            p += wo.bytes();
            p = align64(p);

            let w_gate_up = Q8Mat::new_with_q4(&d[p..], 2 * hidden, dim, fp16, q4_layers);
            p += w_gate_up.bytes();
            p = align64(p);

            let wdown = Q8Mat::new_with_q4(&d[p..], dim, hidden, fp16, q4_layers);
            p += wdown.bytes();
            p = align64(p);

            let expect = start + stride;
            if p != expect {
                return Err(format!(
                    "layer {l} layout mismatch: p={p} expected={expect}"
                ));
            }
            layers.push(Layer {
                input_norm,
                q_norm,
                k_norm,
                post_norm,
                w_qkv,
                wo,
                w_gate_up,
                wdown,
            });
        }

        let final_norm = read_f32s(d, h.off_final_norm as usize, dim);
        let max_seq = ctx_limit.min(h.max_seq_len).max(2);
        let rope = Rope::new(max_seq, hd, h.rope_theta);
        let kv_k = (0..n_layers)
            .map(|_| vec![0.0f32; max_seq * kv_dim])
            .collect();
        let kv_v = (0..n_layers)
            .map(|_| vec![0.0f32; max_seq * kv_dim])
            .collect();

        Ok(Self {
            h,
            layers,
            embed,
            lm_head,
            final_norm,
            rope,
            kv_k,
            kv_v,
            max_seq,
        })
    }

    pub fn new_scratch(&self) -> Scratch {
        let dim = self.h.dim;
        let q_dim = self.h.q_dim();
        let kv_dim = self.h.kv_dim();
        let hidden = self.h.hidden_dim;
        let max_k = dim.max(q_dim).max(kv_dim).max(hidden);
        let b = PREFILL_BATCH_MAX;
        Scratch {
            h: vec![0.0; dim],
            norm: vec![0.0; dim],
            qkv: vec![0.0; q_dim + 2 * kv_dim],
            attn: vec![0.0; q_dim],
            o: vec![0.0; dim],
            gate_up: vec![0.0; 2 * hidden],
            act: vec![0.0; hidden],
            down: vec![0.0; dim],
            xq: vec![0i8; max_k],
            xs: vec![0.0; max_k / 32],
            scores: vec![0.0; self.max_seq],
            b_h: vec![0.0; b * dim],
            b_norm: vec![0.0; b * dim],
            b_qkv: vec![0.0; b * (q_dim + 2 * kv_dim)],
            b_attn: vec![0.0; b * q_dim],
            b_o: vec![0.0; b * dim],
            b_gate_up: vec![0.0; b * 2 * hidden],
            b_act: vec![0.0; b * hidden],
            b_down: vec![0.0; b * dim],
            b_xq: vec![0i8; b * max_k],
            b_xs: vec![0.0; b * (max_k / 32)],
        }
    }

    /// Batched prefill for `tokens`: processes chunks of up to `PREFILL_BATCH_MAX` (32) tokens
    /// simultaneously, streaming each layer's weight matrices from DRAM only once per chunk!
    /// Bit-identical to calling `forward_token` token by token.
    pub fn prefill_tokens(
        &mut self,
        pool: &mut ThreadPool,
        s: &mut Scratch,
        tokens: &[u32],
        start_pos: usize,
        mut logits: Option<&mut [f32]>,
    ) -> usize {
        if tokens.is_empty() {
            return start_pos;
        }
        let mut cur = 0usize;
        while cur < tokens.len() {
            let chunk_len = (tokens.len() - cur).min(PREFILL_BATCH_MAX);
            let is_last_chunk = cur + chunk_len == tokens.len();
            let chunk = &tokens[cur..cur + chunk_len];
            let chunk_pos = start_pos + cur;
            if chunk_len == 1 {
                self.forward_token(
                    pool,
                    s,
                    chunk[0],
                    chunk_pos,
                    if is_last_chunk {
                        logits.as_deref_mut()
                    } else {
                        None
                    },
                );
            } else {
                self.forward_batch(
                    pool,
                    s,
                    chunk,
                    chunk_pos,
                    if is_last_chunk {
                        logits.as_deref_mut()
                    } else {
                        None
                    },
                );
            }
            cur += chunk_len;
        }
        start_pos + tokens.len()
    }

    pub fn forward_batch(
        &mut self,
        pool: &mut ThreadPool,
        s: &mut Scratch,
        tokens: &[u32],
        start_pos: usize,
        mut logits: Option<&mut [f32]>,
    ) {
        let b_n = tokens.len();
        debug_assert!(b_n > 0 && b_n <= PREFILL_BATCH_MAX);

        let dim = self.h.dim;
        let hidden = self.h.hidden_dim;
        let n_heads = self.h.n_heads;
        let n_kv_heads = self.h.n_kv_heads;
        let hd = self.h.head_dim;
        let q_dim = self.h.q_dim();
        let kv_dim = self.h.kv_dim();
        let qkv_rows = q_dim + 2 * kv_dim;
        let gu_rows = 2 * hidden;
        let eps = self.h.rms_norm_eps;
        let scale = 1.0 / (hd as f32).sqrt();
        let n_rep = n_heads / n_kv_heads;

        let layers = &self.layers;
        let embed = &self.embed;
        let lm_head = self.lm_head.as_ref();
        let final_norm = &self.final_norm;
        let rope = &self.rope;
        let kv_k = &mut self.kv_k;
        let kv_v = &mut self.kv_v;

        // 1. Dequantize embeddings for all b_n tokens
        for (b, &tok) in tokens.iter().enumerate() {
            dequant_row(embed, tok as usize, &mut s.b_h[b * dim..(b + 1) * dim]);
        }

        // 2. Run 28 layers in batch
        for (l, layer) in layers.iter().enumerate() {
            // RMSNorm + Quantize for all b_n tokens
            for b in 0..b_n {
                let h_b = &s.b_h[b * dim..(b + 1) * dim];
                let norm_b = &mut s.b_norm[b * dim..(b + 1) * dim];
                rmsnorm_into(h_b, &layer.input_norm, eps, norm_b);
                quantize_into(
                    norm_b,
                    &mut s.b_xq[b * dim..(b + 1) * dim],
                    &mut s.b_xs[b * (dim / 32)..(b + 1) * (dim / 32)],
                );
            }

            // Batched QKV matmul: streams w_qkv ONCE for all b_n tokens!
            pool.matmul_batch_into(
                &layer.w_qkv,
                &s.b_xq[..b_n * dim],
                &s.b_xs[..b_n * (dim / 32)],
                &mut s.b_qkv[..b_n * qkv_rows],
                b_n,
            );

            // QK-Norm, RoPE, KV-Cache store, and causal GQA per token in batch
            let k_cache = &mut kv_k[l];
            let v_cache = &mut kv_v[l];

            for b in 0..b_n {
                let pos = start_pos + b;
                let qkv_b = &mut s.b_qkv[b * qkv_rows..(b + 1) * qkv_rows];
                let (q_slice, kv_slice) = qkv_b.split_at_mut(q_dim);
                let (k_slice, v_slice) = kv_slice.split_at_mut(kv_dim);

                for hh in 0..n_heads {
                    let qh = &mut q_slice[hh * hd..(hh + 1) * hd];
                    rmsnorm_inplace(qh, &layer.q_norm, eps);
                    rope.apply(qh, pos);
                }
                for hh in 0..n_kv_heads {
                    let kh = &mut k_slice[hh * hd..(hh + 1) * hd];
                    rmsnorm_inplace(kh, &layer.k_norm, eps);
                    rope.apply(kh, pos);
                }

                let kv_dst_off = pos * kv_dim;
                k_cache[kv_dst_off..kv_dst_off + kv_dim].copy_from_slice(k_slice);
                v_cache[kv_dst_off..kv_dst_off + kv_dim].copy_from_slice(v_slice);

                let kv_len = pos + 1;
                let attn_b = &mut s.b_attn[b * q_dim..(b + 1) * q_dim];

                for hh in 0..n_heads {
                    let kvh = hh / n_rep;
                    let qo = hh * hd;
                    let q_head = &q_slice[qo..qo + hd];
                    for j in 0..kv_len {
                        let ko = j * kv_dim + kvh * hd;
                        let dot = dot_f32_avx2(q_head, &k_cache[ko..ko + hd]);
                        s.scores[j] = dot * scale;
                    }
                    softmax_inplace(&mut s.scores[..kv_len]);

                    let attn_head = &mut attn_b[qo..qo + hd];
                    attn_head.fill(0.0);
                    for j in 0..kv_len {
                        let vo = j * kv_dim + kvh * hd;
                        let score = s.scores[j];
                        let v_head = &v_cache[vo..vo + hd];
                        saxpy_f32(attn_head, v_head, score);
                    }
                }

                quantize_into(
                    attn_b,
                    &mut s.b_xq[b * q_dim..(b + 1) * q_dim],
                    &mut s.b_xs[b * (q_dim / 32)..(b + 1) * (q_dim / 32)],
                );
            }

            // Batched O-proj matmul
            pool.matmul_batch_into(
                &layer.wo,
                &s.b_xq[..b_n * q_dim],
                &s.b_xs[..b_n * (q_dim / 32)],
                &mut s.b_o[..b_n * dim],
                b_n,
            );

            for b in 0..b_n {
                let h_b = &mut s.b_h[b * dim..(b + 1) * dim];
                let o_b = &s.b_o[b * dim..(b + 1) * dim];
                for i in 0..dim {
                    h_b[i] += o_b[i];
                }
                let norm_b = &mut s.b_norm[b * dim..(b + 1) * dim];
                rmsnorm_into(h_b, &layer.post_norm, eps, norm_b);
                quantize_into(
                    norm_b,
                    &mut s.b_xq[b * dim..(b + 1) * dim],
                    &mut s.b_xs[b * (dim / 32)..(b + 1) * (dim / 32)],
                );
            }

            // Batched Gate+Up matmul
            pool.matmul_batch_into(
                &layer.w_gate_up,
                &s.b_xq[..b_n * dim],
                &s.b_xs[..b_n * (dim / 32)],
                &mut s.b_gate_up[..b_n * gu_rows],
                b_n,
            );

            for b in 0..b_n {
                let gu_b = &s.b_gate_up[b * gu_rows..(b + 1) * gu_rows];
                let (gate, up) = gu_b.split_at(hidden);
                let act_b = &mut s.b_act[b * hidden..(b + 1) * hidden];
                for i in 0..hidden {
                    act_b[i] = silu_mul(gate[i], up[i]);
                }
                quantize_into(
                    act_b,
                    &mut s.b_xq[b * hidden..(b + 1) * hidden],
                    &mut s.b_xs[b * (hidden / 32)..(b + 1) * (hidden / 32)],
                );
            }

            // Batched Down-proj matmul
            pool.matmul_batch_into(
                &layer.wdown,
                &s.b_xq[..b_n * hidden],
                &s.b_xs[..b_n * (hidden / 32)],
                &mut s.b_down[..b_n * dim],
                b_n,
            );

            for i in 0..(b_n * dim) {
                s.b_h[i] += s.b_down[i];
            }
        }

        // 3. Compute final logits ONLY for the last token in the batch if requested
        if let Some(out) = logits.as_mut() {
            assert_eq!(out.len(), self.h.vocab_size);
            let last_h = &s.b_h[(b_n - 1) * dim..b_n * dim];
            rmsnorm_into(last_h, final_norm, eps, &mut s.norm);
            quantize_into(&s.norm, &mut s.xq[..dim], &mut s.xs[..dim / 32]);
            let lm = match lm_head {
                Some(m) => m,
                None => embed,
            };
            pool.matmul_into(lm, &s.xq[..dim], &s.xs[..dim / 32], out);
        }
    }

    pub fn forward_token(
        &mut self,
        pool: &mut ThreadPool,
        s: &mut Scratch,
        token: u32,
        pos: usize,
        mut logits: Option<&mut [f32]>,
    ) {
        let dim = self.h.dim;
        let hidden = self.h.hidden_dim;
        let n_heads = self.h.n_heads;
        let n_kv_heads = self.h.n_kv_heads;
        let hd = self.h.head_dim;
        let q_dim = self.h.q_dim();
        let kv_dim = self.h.kv_dim();
        let eps = self.h.rms_norm_eps;
        let scale = 1.0 / (hd as f32).sqrt();
        let n_rep = n_heads / n_kv_heads;

        let layers = &self.layers;
        let embed = &self.embed;
        let lm_head = self.lm_head.as_ref();
        let final_norm = &self.final_norm;
        let rope = &self.rope;
        let kv_k = &mut self.kv_k;
        let kv_v = &mut self.kv_v;

        dequant_row(embed, token as usize, &mut s.h);
        for (l, layer) in layers.iter().enumerate() {
            rmsnorm_into(&s.h, &layer.input_norm, eps, &mut s.norm);
            quantize_into(&s.norm, &mut s.xq[..dim], &mut s.xs[..dim / 32]);
            pool.matmul_into(
                &layer.w_qkv,
                &s.xq[..dim],
                &s.xs[..dim / 32],
                &mut s.qkv,
            );

            let (q_slice, kv_slice) = s.qkv.split_at_mut(q_dim);
            let (k_slice, v_slice) = kv_slice.split_at_mut(kv_dim);

            for hh in 0..n_heads {
                let qh = &mut q_slice[hh * hd..(hh + 1) * hd];
                rmsnorm_inplace(qh, &layer.q_norm, eps);
                rope.apply(qh, pos);
            }
            for hh in 0..n_kv_heads {
                let kh = &mut k_slice[hh * hd..(hh + 1) * hd];
                rmsnorm_inplace(kh, &layer.k_norm, eps);
                rope.apply(kh, pos);
            }

            let kv_dst_off = pos * kv_dim;
            kv_k[l][kv_dst_off..kv_dst_off + kv_dim].copy_from_slice(k_slice);
            kv_v[l][kv_dst_off..kv_dst_off + kv_dim].copy_from_slice(v_slice);

            let kv_len = pos + 1;
            let k_cache = &kv_k[l];
            let v_cache = &kv_v[l];

            for hh in 0..n_heads {
                let kvh = hh / n_rep;
                let qo = hh * hd;
                let q_head = &q_slice[qo..qo + hd];
                for j in 0..kv_len {
                    let ko = j * kv_dim + kvh * hd;
                    let dot = dot_f32_avx2(q_head, &k_cache[ko..ko + hd]);
                    s.scores[j] = dot * scale;
                }
                softmax_inplace(&mut s.scores[..kv_len]);

                let attn_head = &mut s.attn[qo..qo + hd];
                attn_head.fill(0.0);
                for j in 0..kv_len {
                    let vo = j * kv_dim + kvh * hd;
                    let score = s.scores[j];
                    let v_head = &v_cache[vo..vo + hd];
                    saxpy_f32(attn_head, v_head, score);
                }
            }

            quantize_into(&s.attn, &mut s.xq[..q_dim], &mut s.xs[..q_dim / 32]);
            pool.matmul_into(&layer.wo, &s.xq[..q_dim], &s.xs[..q_dim / 32], &mut s.o);
            for i in 0..dim {
                s.h[i] += s.o[i];
            }

            rmsnorm_into(&s.h, &layer.post_norm, eps, &mut s.norm);
            quantize_into(&s.norm, &mut s.xq[..dim], &mut s.xs[..dim / 32]);
            pool.matmul_into(
                &layer.w_gate_up,
                &s.xq[..dim],
                &s.xs[..dim / 32],
                &mut s.gate_up,
            );
            let (gate, up) = s.gate_up.split_at(hidden);
            for i in 0..hidden {
                s.act[i] = silu_mul(gate[i], up[i]);
            }
            quantize_into(&s.act, &mut s.xq[..hidden], &mut s.xs[..hidden / 32]);
            pool.matmul_into(
                &layer.wdown,
                &s.xq[..hidden],
                &s.xs[..hidden / 32],
                &mut s.down,
            );
            for i in 0..dim {
                s.h[i] += s.down[i];
            }
        }

        if let Some(out) = logits.as_mut() {
            assert_eq!(out.len(), self.h.vocab_size);
            rmsnorm_into(&s.h, final_norm, eps, &mut s.norm);
            quantize_into(&s.norm, &mut s.xq[..dim], &mut s.xs[..dim / 32]);
            let lm = match lm_head {
                Some(m) => m,
                None => embed,
            };
            pool.matmul_into(lm, &s.xq[..dim], &s.xs[..dim / 32], out);
        }
    }
}

fn read_f32s(d: &[u8], off: usize, n: usize) -> Vec<f32> {
    assert!(off + n * 4 <= d.len(), "f32 read out of bounds");
    (0..n)
        .map(|i| {
            let o = off + i * 4;
            f32::from_le_bytes([d[o], d[o + 1], d[o + 2], d[o + 3]])
        })
        .collect()
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn saxpy_f32_avx2(dst: &mut [f32], src: &[f32], alpha: f32) {
    use core::arch::x86_64::*;
    let n = dst.len().min(src.len());
    let va = _mm256_set1_ps(alpha);
    let dp = dst.as_mut_ptr();
    let sp = src.as_ptr();
    let mut i = 0usize;
    while i + 32 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let d1 = _mm256_loadu_ps(dp.add(i + 8));
        let d2 = _mm256_loadu_ps(dp.add(i + 16));
        let d3 = _mm256_loadu_ps(dp.add(i + 24));
        let s0 = _mm256_loadu_ps(sp.add(i));
        let s1 = _mm256_loadu_ps(sp.add(i + 8));
        let s2 = _mm256_loadu_ps(sp.add(i + 16));
        let s3 = _mm256_loadu_ps(sp.add(i + 24));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, s0, d0));
        _mm256_storeu_ps(dp.add(i + 8), _mm256_fmadd_ps(va, s1, d1));
        _mm256_storeu_ps(dp.add(i + 16), _mm256_fmadd_ps(va, s2, d2));
        _mm256_storeu_ps(dp.add(i + 24), _mm256_fmadd_ps(va, s3, d3));
        i += 32;
    }
    while i + 8 <= n {
        let d0 = _mm256_loadu_ps(dp.add(i));
        let s0 = _mm256_loadu_ps(sp.add(i));
        _mm256_storeu_ps(dp.add(i), _mm256_fmadd_ps(va, s0, d0));
        i += 8;
    }
    while i < n {
        *dp.add(i) = alpha.mul_add(*sp.add(i), *dp.add(i));
        i += 1;
    }
}

#[inline]
fn saxpy_f32(dst: &mut [f32], src: &[f32], alpha: f32) {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                saxpy_f32_avx2(dst, src, alpha);
            }
            return;
        }
    }
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = alpha.mul_add(s, *d);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rmsnorm_sum_avx2(x: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = x.len();
    let xp = x.as_ptr();
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        let v0 = _mm256_loadu_ps(xp.add(i));
        let v1 = _mm256_loadu_ps(xp.add(i + 8));
        let v2 = _mm256_loadu_ps(xp.add(i + 16));
        let v3 = _mm256_loadu_ps(xp.add(i + 24));
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
        a2 = _mm256_fmadd_ps(v2, v2, a2);
        a3 = _mm256_fmadd_ps(v3, v3, a3);
        i += 32;
    }
    let mut sum = 0.0f32;
    while i < n {
        let v = *xp.add(i);
        sum = v.mul_add(v, sum);
        i += 1;
    }
    let s = _mm256_add_ps(_mm256_add_ps(a0, a1), _mm256_add_ps(a2, a3));
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + sum
}

fn rmsnorm_sum(x: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { rmsnorm_sum_avx2(x) };
        }
    }
    let n = x.len();
    let mut acc = [[0.0f32; 8]; 4];
    let mut i = 0usize;
    while i + 32 <= n {
        for j in 0..4 {
            let base = i + j * 8;
            for lane in 0..8 {
                let v = x[base + lane];
                acc[j][lane] = v.mul_add(v, acc[j][lane]);
            }
        }
        i += 32;
    }
    let mut sum = 0.0f32;
    while i < n {
        sum += x[i] * x[i];
        i += 1;
    }
    for lane in 0..8 {
        acc[0][lane] += acc[1][lane];
        acc[2][lane] += acc[3][lane];
        acc[0][lane] += acc[2][lane];
    }
    let l0 = acc[0][0] + acc[0][4];
    let l1 = acc[0][1] + acc[0][5];
    let l2 = acc[0][2] + acc[0][6];
    let l3 = acc[0][3] + acc[0][7];
    ((l0 + l1) + (l2 + l3)) + sum
}

fn rmsnorm_into(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = x.len();
    let sum = rmsnorm_sum(x);
    let inv = 1.0 / (sum / n as f32 + eps).sqrt();
    for i in 0..n {
        out[i] = (x[i] * inv) * w[i];
    }
}

fn rmsnorm_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let n = x.len();
    let sum = rmsnorm_sum(x);
    let inv = 1.0 / (sum / n as f32 + eps).sqrt();
    for i in 0..n {
        x[i] = (x[i] * inv) * w[i];
    }
}

#[inline]
fn round_ties_even(x: f32) -> f32 {
    let r = x.round();
    if (x - x.trunc()).abs() == 0.5 {
        let f = x.floor();
        if (f as i64) & 1 == 0 {
            f
        } else {
            f + 1.0
        }
    } else {
        r
    }
}

#[inline]
fn fast_expf(x: f32) -> f32 {
    const LO: f32 = -87.3365447504000;
    const HI: f32 = 88.3762626647949;
    const LOG2E: f32 = 1.4426950408889634;
    const LN2_HI: f32 = 0.693359375;
    const LN2_LO: f32 = -0.000212194440;
    const C2: f32 = 0.5;
    const C3: f32 = 0.1666666716337204;
    const C4: f32 = 0.0416666679084301;
    const C5: f32 = 0.008333333767950535;
    const C6: f32 = 0.0013888889225199819;

    let ge_lo = x >= LO;
    let xc = x.max(LO).min(HI);
    let kf = round_ties_even(xc * LOG2E);
    let ki = kf as i32;
    let mut r = (-kf).mul_add(LN2_HI, xc);
    r = (-kf).mul_add(LN2_LO, r);
    let mut p = C6;
    p = p.mul_add(r, C5);
    p = p.mul_add(r, C4);
    p = p.mul_add(r, C3);
    p = p.mul_add(r, C2);
    p = p.mul_add(r, 1.0);
    p = p.mul_add(r, 1.0);
    let pow2 = f32::from_bits(((ki + 127) as u32) << 23);
    let y = p * pow2;
    if ge_lo {
        y
    } else {
        0.0
    }
}

#[inline]
fn silu_mul(g: f32, up: f32) -> f32 {
    let e = fast_expf(-g.abs());
    let num = if g < 0.0 { e } else { 1.0 };
    ((g * num) / (1.0 + e)) * up
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn dot_f32_simd_avx2(a: &[f32], b: &[f32]) -> f32 {
    use core::arch::x86_64::*;
    let n = a.len().min(b.len());
    let ap = a.as_ptr();
    let bp = b.as_ptr();
    let mut c0 = _mm256_setzero_ps();
    let mut c1 = _mm256_setzero_ps();
    let mut c2 = _mm256_setzero_ps();
    let mut c3 = _mm256_setzero_ps();
    let mut i = 0usize;
    while i + 32 <= n {
        c0 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i)), _mm256_loadu_ps(bp.add(i)), c0);
        c1 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 8)), _mm256_loadu_ps(bp.add(i + 8)), c1);
        c2 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 16)), _mm256_loadu_ps(bp.add(i + 16)), c2);
        c3 = _mm256_fmadd_ps(_mm256_loadu_ps(ap.add(i + 24)), _mm256_loadu_ps(bp.add(i + 24)), c3);
        i += 32;
    }
    let mut sum = 0.0f32;
    while i < n {
        sum = (*ap.add(i)).mul_add(*bp.add(i), sum);
        i += 1;
    }
    let s = _mm256_add_ps(_mm256_add_ps(c0, c1), _mm256_add_ps(c2, c3));
    let hi = _mm256_extractf128_ps(s, 1);
    let lo = _mm256_castps256_ps128(s);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1) + sum
}

fn dot_f32_avx2(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            return unsafe { dot_f32_simd_avx2(a, b) };
        }
    }
    let n = a.len();
    let mut acc = [[0.0f32; 8]; 4];
    let mut i = 0usize;
    while i + 32 <= n {
        for j in 0..4 {
            let base = i + j * 8;
            for lane in 0..8 {
                acc[j][lane] = a[base + lane].mul_add(b[base + lane], acc[j][lane]);
            }
        }
        i += 32;
    }
    let mut sum = 0.0f32;
    while i < n {
        sum = a[i].mul_add(b[i], sum);
        i += 1;
    }
    for lane in 0..8 {
        acc[0][lane] += acc[1][lane];
        acc[2][lane] += acc[3][lane];
        acc[0][lane] += acc[2][lane];
    }
    let l0 = acc[0][0] + acc[0][4];
    let l1 = acc[0][1] + acc[0][5];
    let l2 = acc[0][2] + acc[0][6];
    let l3 = acc[0][3] + acc[0][7];
    ((l0 + l1) + (l2 + l3)) + sum
}

fn softmax_inplace(x: &mut [f32]) {
    if x.is_empty() {
        return;
    }
    let mut max = x[0];
    for &v in &x[1..] {
        if v > max {
            max = v;
        }
    }
    let mut acc = [0.0f32; 8];
    let mut i = 0usize;
    while i + 8 <= x.len() {
        for lane in 0..8 {
            let e = fast_expf(x[i + lane] - max);
            x[i + lane] = e;
            acc[lane] += e;
        }
        i += 8;
    }
    let l0 = acc[0] + acc[4];
    let l1 = acc[1] + acc[5];
    let l2 = acc[2] + acc[6];
    let l3 = acc[3] + acc[7];
    let mut sum = (l0 + l1) + (l2 + l3);
    while i < x.len() {
        let e = fast_expf(x[i] - max);
        x[i] = e;
        sum += e;
        i += 1;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}
