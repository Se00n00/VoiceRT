//! Pure-Rust Kokoro-82M text-to-speech inference (24 kHz mono).
//!
//! Ports hexgrad/Kokoro-82M (StyleTTS2 ALBERT + prosody + iSTFTNet) from the
//! Python reference to std-only Rust. Weights are converted lazily to f32
//! safetensors by `tools/convert_kokoro.py`; inference never touches torch.
//! Includes a compact English G2P fallback + embedded common-word lexicon.
//! Used by the VoiceRT TTS leg through `KokoroModel::speak`.

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::OnceLock;

use serde_json::Value;

use crate::safetensors::SafeTensors;

/// Output sample rate of the Kokoro vocoder, in Hz.
pub const SAMPLE_RATE: u32 = 24000;
/// Default voice when callers do not specify one.
const DEFAULT_VOICE: &str = "af_heart";
/// Fixed PRNG seed used for the stochastic excitation by default.
const DEFAULT_SEED: u64 = 0x4b4f_4b4f_524f_0001;
/// Hidden dimension used through most of the model.
const HIDDEN: usize = 512;
/// Style vector width per voice pack row.
const STYLE_DIM: usize = 128;
/// Number of style rows in a Kokoro voice pack.
const VOICE_ROWS: usize = 510;

/// Numeric helper namespace (SIMD dot products and scoped thread fan-out).
struct Ops;

impl Ops {
    /// Return the worker count used for parallel matmuls and convolutions.
    ///
    /// ..
    fn threads() -> usize {
        static N: OnceLock<usize> = OnceLock::new();
        *N.get_or_init(|| {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4)
                .min(16)
        })
    }

    /// Report whether AVX2 + FMA are available on this x86_64 CPU.
    ///
    /// ..
    fn has_avx2() -> bool {
        #[cfg(target_arch = "x86_64")]
        {
            static HAS: OnceLock<bool> = OnceLock::new();
            *HAS.get_or_init(|| {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("fma")
            })
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            false
        }
    }

    /// Scalar dot product with four-way accumulation.
    ///
    /// ..
    fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
        let n = a.len().min(b.len());
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        let mut i = 0usize;
        while i + 4 <= n {
            s0 += a[i] * b[i];
            s1 += a[i + 1] * b[i + 1];
            s2 += a[i + 2] * b[i + 2];
            s3 += a[i + 3] * b[i + 3];
            i += 4;
        }
        while i < n {
            s0 += a[i] * b[i];
            i += 1;
        }
        (s0 + s1) + (s2 + s3)
    }

    /// AVX2+FMA dot product for one pair of equally sized slices.
    ///
    /// ..
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    unsafe fn dot_avx2(a: &[f32], b: &[f32]) -> f32 {
        use core::arch::x86_64::*;
        let n = a.len().min(b.len());
        let pa = a.as_ptr();
        let pb = b.as_ptr();
        let mut acc0 = _mm256_setzero_ps();
        let mut acc1 = _mm256_setzero_ps();
        let mut acc2 = _mm256_setzero_ps();
        let mut acc3 = _mm256_setzero_ps();
        let mut i = 0usize;
        while i + 32 <= n {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i)),
                _mm256_loadu_ps(pb.add(i)),
                acc0,
            );
            acc1 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 8)),
                _mm256_loadu_ps(pb.add(i + 8)),
                acc1,
            );
            acc2 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 16)),
                _mm256_loadu_ps(pb.add(i + 16)),
                acc2,
            );
            acc3 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i + 24)),
                _mm256_loadu_ps(pb.add(i + 24)),
                acc3,
            );
            i += 32;
        }
        while i + 8 <= n {
            acc0 = _mm256_fmadd_ps(
                _mm256_loadu_ps(pa.add(i)),
                _mm256_loadu_ps(pb.add(i)),
                acc0,
            );
            i += 8;
        }
        let sum01 = _mm256_add_ps(acc0, acc1);
        let sum23 = _mm256_add_ps(acc2, acc3);
        let sum = _mm256_add_ps(sum01, sum23);
        let hi = _mm256_extractf128_ps(sum, 1);
        let lo = _mm256_castps256_ps128(sum);
        let s128 = _mm_add_ps(lo, hi);
        let shuf = _mm_movehdup_ps(s128);
        let sums = _mm_add_ps(s128, shuf);
        let shuf2 = _mm_movehl_ps(shuf, sums);
        let mut total = _mm_cvtss_f32(_mm_add_ss(sums, shuf2));
        while i < n {
            total += *pa.add(i) * *pb.add(i);
            i += 1;
        }
        total
    }

    /// Dispatch a dot product to AVX2+FMA when available, else scalar.
    ///
    /// ..
    #[inline]
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        #[cfg(target_arch = "x86_64")]
        {
            if Ops::has_avx2() {
                return unsafe { Ops::dot_avx2(a, b) };
            }
        }
        Ops::dot_scalar(a, b)
    }

    /// Leaky ReLU applied in place over a slice.
    ///
    /// ..
    fn leaky_relu_in_place(x: &mut [f32], slope: f32) {
        for v in x.iter_mut() {
            if *v < 0.0 {
                *v *= slope;
            }
        }
    }

    /// Sigmoid activation with overflow-safe exponent handling.
    ///
    /// ..
    #[inline]
    fn sigmoid(x: f32) -> f32 {
        if x >= 0.0 {
            1.0 / (1.0 + (-x).exp())
        } else {
            let e = x.exp();
            e / (1.0 + e)
        }
    }

    /// GELU "new" (tanh approximation) matching transformers `gelu_new`.
    ///
    /// ..
    #[inline]
    fn gelu_new(x: f32) -> f32 {
        let x3 = x * x * x;
        0.5 * x * (1.0 + (0.7978845608 * (x + 0.044715 * x3)).tanh())
    }

    /// Nearest-neighbour upsample of a channel-major tensor by integer factor.
    ///
    /// ..
    fn nearest_upsample(x: &[f32], channels: usize, l_in: usize, factor: usize) -> Vec<f32> {
        let l_out = l_in * factor;
        let mut y = vec![0.0f32; channels * l_out];
        for c in 0..channels {
            let src = &x[c * l_in..(c + 1) * l_in];
            let dst = &mut y[c * l_out..(c + 1) * l_out];
            for t in 0..l_in {
                let v = src[t];
                let base = t * factor;
                for j in 0..factor {
                    dst[base + j] = v;
                }
            }
        }
        y
    }
}

/// Row-major linear layer `y = W x + b` with PyTorch `[out, in]` weights.
#[derive(Clone)]
struct Linear {
    out: usize,
    inp: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Linear {
    /// Apply the layer to a token-major batch `[T, in]`, returning `[T, out]`.
    ///
    /// ..
    fn forward_seq(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; t * self.out];
        if t == 0 || self.out == 0 || self.inp == 0 {
            return y;
        }
        let work = self.out.saturating_mul(self.inp).saturating_mul(t);
        let max_threads = Ops::threads().min(self.out.max(1));
        let use_threads = work >= 120_000 && max_threads > 1 && t > 1;
        if !use_threads {
            for o in 0..self.out {
                let row = &self.w[o * self.inp..(o + 1) * self.inp];
                let bo = self.b[o];
                for tt in 0..t {
                    let xr = &x[tt * self.inp..(tt + 1) * self.inp];
                    y[tt * self.out + o] = Ops::dot(row, xr) + bo;
                }
            }
            return y;
        }
        let rows_per = (self.out + max_threads - 1) / max_threads;
        let rows_per = ((rows_per + 15) / 16).max(16);
        let chunks = (self.out + rows_per - 1) / rows_per;
        let out_ptr = SendPtr(y.as_mut_ptr());
        let out_stride = self.out;
        std::thread::scope(|s| {
            for ci in 0..chunks {
                let o0 = ci * rows_per;
                let o1 = (o0 + rows_per).min(self.out);
                let xref = x;
                let wref = &self.w;
                let bref = &self.b;
                let inp = self.inp;
                let ptr = out_ptr;
                s.spawn(move || {
                    for o in o0..o1 {
                        let row = &wref[o * inp..(o + 1) * inp];
                        let bo = bref[o];
                        for tt in 0..t {
                            let xr = &xref[tt * inp..(tt + 1) * inp];
                            let v = Ops::dot(row, xr) + bo;
                            unsafe {
                                ptr.write(tt * out_stride + o, v);
                            }
                        }
                    }
                });
            }
        });
        y
    }

    /// Apply the layer to one vector `[in]`, returning `[out]`.
    ///
    /// ..
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut y = vec![0.0f32; self.out];
        for o in 0..self.out {
            let row = &self.w[o * self.inp..(o + 1) * self.inp];
            y[o] = Ops::dot(row, x) + self.b[o];
        }
        y
    }
}

/// Wrapper making a raw pointer Send for scoped parallel writes to disjoint rows.
#[derive(Clone, Copy)]
struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

impl SendPtr {
    /// Write one value at a flat index through a raw pointer.
    ///
    /// ..
    unsafe fn write(&self, idx: usize, v: f32) {
        *self.0.add(idx) = v;
    }

    /// Borrow a disjoint mutable slice by offset and length.
    ///
    /// ..
    unsafe fn slice_mut<'a>(&self, off: usize, len: usize) -> &'a mut [f32] {
        std::slice::from_raw_parts_mut(self.0.add(off), len)
    }
}

/// LayerNorm parameters for normalizing a channel or embedding axis.
#[derive(Clone)]
struct LayerNormParams {
    gamma: Vec<f32>,
    beta: Vec<f32>,
    eps: f32,
}

impl LayerNormParams {
    /// Normalize token-major rows `[T, C]` over the last dimension in place.
    ///
    /// ..
    fn apply_rows(&self, x: &mut [f32], t: usize, c: usize) {
        let eps = self.eps;
        for tt in 0..t {
            let row = &mut x[tt * c..(tt + 1) * c];
            let mut mean = 0.0f32;
            for &v in row.iter() {
                mean += v;
            }
            mean /= c as f32;
            let mut var = 0.0f32;
            for &v in row.iter() {
                let d = v - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / c as f32 + eps).sqrt();
            for i in 0..c {
                row[i] = (row[i] - mean) * inv * self.gamma[i] + self.beta[i];
            }
        }
    }

    /// Normalize channel-major `[C, L]` over channels at every timestep in place.
    ///
    /// ..
    fn apply_channels(&self, x: &mut [f32], c: usize, l: usize) {
        let eps = self.eps;
        for t in 0..l {
            let mut mean = 0.0f32;
            for ch in 0..c {
                mean += x[ch * l + t];
            }
            mean /= c as f32;
            let mut var = 0.0f32;
            for ch in 0..c {
                let d = x[ch * l + t] - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / c as f32 + eps).sqrt();
            for ch in 0..c {
                let v = (x[ch * l + t] - mean) * inv * self.gamma[ch] + self.beta[ch];
                x[ch * l + t] = v;
            }
        }
    }
}

/// 1-D convolution layer stored in PyTorch `[out, in, k]` layout.
#[derive(Clone)]
struct Conv1d {
    out_c: usize,
    in_c: usize,
    k: usize,
    stride: usize,
    pad: usize,
    dilation: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl Conv1d {
    /// Compute the output length for an input of `l_in` positions.
    ///
    /// ..
    fn out_len(&self, l_in: usize) -> usize {
        let eff_k = (self.k - 1) * self.dilation + 1;
        let num = l_in + 2 * self.pad;
        if num < eff_k {
            return 0;
        }
        (num - eff_k) / self.stride + 1
    }

    /// Apply the convolution to channel-major `[in_c, L]`, returning `[out_c, L_out]`.
    ///
    /// ..
    fn forward(&self, x: &[f32], l_in: usize) -> (Vec<f32>, usize) {
        let l_out = self.out_len(l_in);
        let mut y = vec![0.0f32; self.out_c * l_out];
        if l_out == 0 || self.out_c == 0 {
            return (y, l_out);
        }
        if self.stride == 1 {
            self.forward_stride1(x, l_in, &mut y, l_out);
        } else {
            self.forward_strided(x, l_in, &mut y, l_out);
        }
        (y, l_out)
    }

    /// Run the stride-1 path, parallelized over 8-channel output blocks.
    ///
    /// ..
    fn forward_stride1(&self, x: &[f32], l_in: usize, y: &mut [f32], l_out: usize) {
        let rows_per_thread = 8usize;
        let blocks = (self.out_c + rows_per_thread - 1) / rows_per_thread;
        let nt = Ops::threads().min(blocks.max(1));
        let blocks_per = (blocks + nt - 1) / nt;
        let chunk_rows = (blocks_per * rows_per_thread).min(self.out_c);
        if nt <= 1 || self.out_c < 16 {
            self.stride1_rows(x, l_in, y, l_out, 0, self.out_c);
            return;
        }
        let out_ptr = SendPtr(y.as_mut_ptr());
        std::thread::scope(|s| {
            for ci in 0..nt {
                let r0 = ci * chunk_rows;
                if r0 >= self.out_c {
                    break;
                }
                let r1 = (r0 + chunk_rows).min(self.out_c);
                let xref = x;
                let mut ptr = out_ptr;
                let this = &*self;
                s.spawn(move || {
                    let yslice = unsafe { ptr.slice_mut(r0 * l_out, (r1 - r0) * l_out) };
                    this.stride1_rows(xref, l_in, yslice, l_out, r0, r1);
                });
            }
        });
    }

    /// Compute output rows `[r0, r1)` for the stride-1 convolution.
    ///
    /// ..
    fn stride1_rows(
        &self,
        x: &[f32],
        l_in: usize,
        y: &mut [f32],
        l_out: usize,
        r0: usize,
        r1: usize,
    ) {
        let mut o = r0;
        while o + 8 <= r1 {
            let w_off = o * self.in_c * self.k;
            let w_len = 8 * self.in_c * self.k;
            let w_blk = &self.w[w_off..w_off + w_len];
            let b_blk = &self.b[o..o + 8];
            let y_blk = &mut y[(o - r0) * l_out..(o - r0 + 8) * l_out];
            #[cfg(target_arch = "x86_64")]
            {
                if Ops::has_avx2() {
                    unsafe {
                        conv_s1_block8_avx2(
                            w_blk,
                            b_blk,
                            x,
                            y_blk,
                            l_in,
                            l_out,
                            self.in_c,
                            self.k,
                            self.dilation,
                            self.pad,
                        );
                    }
                    o += 8;
                    continue;
                }
            }
            conv_s1_block8_scalar(
                w_blk,
                b_blk,
                x,
                y_blk,
                l_in,
                l_out,
                self.in_c,
                self.k,
                self.dilation,
                self.pad,
            );
            o += 8;
        }
        while o < r1 {
            let w_off = o * self.in_c * self.k;
            let w_row = &self.w[w_off..w_off + self.in_c * self.k];
            let bias = self.b[o];
            let y_row = &mut y[(o - r0) * l_out..(o - r0 + 1) * l_out];
            for t in 0..l_out {
                let mut s = bias;
                for ci in 0..self.in_c {
                    let x_row = &x[ci * l_in..(ci + 1) * l_in];
                    let w_base = ci * self.k;
                    for kk in 0..self.k {
                        let idx = t as isize + (kk * self.dilation) as isize - self.pad as isize;
                        if idx >= 0 && (idx as usize) < l_in {
                            s += x_row[idx as usize] * w_row[w_base + kk];
                        }
                    }
                }
                y_row[t] = s;
            }
            o += 1;
        }
    }

    /// Strided convolution fallback, parallelized over output channels.
    ///
    /// ..
    fn forward_strided(&self, x: &[f32], l_in: usize, y: &mut [f32], l_out: usize) {
        let nt = Ops::threads().min(self.out_c.max(1));
        let rows_per = (self.out_c + nt - 1) / nt;
        let out_ptr = SendPtr(y.as_mut_ptr());
        std::thread::scope(|s| {
            for ci in 0..nt {
                let o0 = ci * rows_per;
                if o0 >= self.out_c {
                    break;
                }
                let o1 = (o0 + rows_per).min(self.out_c);
                let mut ptr = out_ptr;
                let this = &*self;
                s.spawn(move || {
                    let y_rows = unsafe { ptr.slice_mut(o0 * l_out, (o1 - o0) * l_out) };
                    for o in o0..o1 {
                        let y_row = &mut y_rows[(o - o0) * l_out..(o - o0 + 1) * l_out];
                        for t in 0..l_out {
                            let mut acc = self.b[o];
                            let base = (t * this.stride) as isize - this.pad as isize;
                            for kk in 0..this.k {
                                let idx = base + (kk * this.dilation) as isize;
                                if idx < 0 || idx as usize >= l_in {
                                    continue;
                                }
                                let ix = idx as usize;
                                for ic in 0..this.in_c {
                                    let wv = this.w[((o * this.in_c + ic) * this.k) + kk];
                                    acc += wv * x[ic * l_in + ix];
                                }
                            }
                            y_row[t] = acc;
                        }
                    }
                });
            }
        });
    }
}

/// Scalar stride-1 convolution for an 8-output-channel block.
///
/// ..
#[allow(clippy::too_many_arguments)]
fn conv_s1_block8_scalar(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    y: &mut [f32],
    l_in: usize,
    l_out: usize,
    in_c: usize,
    k: usize,
    dil: usize,
    pad: usize,
) {
    let w_stride = in_c * k;
    for o in 0..8 {
        let wrow = &w[o * w_stride..(o + 1) * w_stride];
        let bias = b[o];
        let yrow = &mut y[o * l_out..(o + 1) * l_out];
        for t in 0..l_out {
            let mut s = bias;
            for ci in 0..in_c {
                let xrow = &x[ci * l_in..(ci + 1) * l_in];
                let wb = ci * k;
                for kk in 0..k {
                    let idx = t as isize + (kk * dil) as isize - pad as isize;
                    if idx >= 0 && (idx as usize) < l_in {
                        s += xrow[idx as usize] * wrow[wb + kk];
                    }
                }
            }
            yrow[t] = s;
        }
    }
}

/// AVX2+FMA stride-1 convolution for an 8-output-channel block.
///
/// ..
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn conv_s1_block8_avx2(
    w: &[f32],
    b: &[f32],
    x: &[f32],
    y: &mut [f32],
    l_in: usize,
    l_out: usize,
    in_c: usize,
    k: usize,
    dil: usize,
    pad: usize,
) {
    use core::arch::x86_64::*;
    let w_stride = in_c * k;
    let min_off = -(pad as isize);
    let max_off = ((k - 1) * dil) as isize - pad as isize;
    let yp = y.as_mut_ptr();
    let xp = x.as_ptr();
    let mut t = 0usize;
    while t < l_out {
        let full = t + 8 <= l_out;
        let interior = full
            && (t as isize + min_off) >= 0
            && (t as isize + 7 + max_off) < l_in as isize;
        if interior {
            let mut acc = [_mm256_setzero_ps(); 8];
            for o in 0..8 {
                acc[o] = _mm256_set1_ps(*b.get_unchecked(o));
            }
            for ci in 0..in_c {
                let xrow = xp.add(ci * l_in);
                for kk in 0..k {
                    let off = (t as isize + (kk * dil) as isize - pad as isize) as usize;
                    let xv = _mm256_loadu_ps(xrow.add(off));
                    for o in 0..8 {
                        let wv = _mm256_set1_ps(*w.get_unchecked(o * w_stride + ci * k + kk));
                        acc[o] = _mm256_fmadd_ps(wv, xv, acc[o]);
                    }
                }
            }
            for o in 0..8 {
                _mm256_storeu_ps(yp.add(o * l_out + t), acc[o]);
            }
        } else {
            let t_end = (t + 8).min(l_out);
            for o in 0..8 {
                let yrow = yp.add(o * l_out);
                let wrow = o * w_stride;
                let bias = *b.get_unchecked(o);
                for tt in t..t_end {
                    let mut s = bias;
                    for ci in 0..in_c {
                        let xrow = xp.add(ci * l_in);
                        let wb = wrow + ci * k;
                        for kk in 0..k {
                            let idx = tt as isize + (kk * dil) as isize - pad as isize;
                            if idx >= 0 && (idx as usize) < l_in {
                                s += *xrow.add(idx as usize) * *w.get_unchecked(wb + kk);
                            }
                        }
                    }
                    *yrow.add(tt) = s;
                }
            }
        }
        t += 8;
    }
}

/// 1-D transposed convolution (ConvTranspose1d), optionally grouped/depthwise.
#[derive(Clone)]
struct ConvTranspose1d {
    in_c: usize,
    out_c: usize,
    groups: usize,
    k: usize,
    stride: usize,
    pad: usize,
    out_pad: usize,
    w: Vec<f32>,
    b: Vec<f32>,
}

impl ConvTranspose1d {
    /// Output length produced from `l_in` input positions.
    ///
    /// ..
    fn out_len(&self, l_in: usize) -> usize {
        (l_in - 1) * self.stride + self.k - 2 * self.pad + self.out_pad
    }

    /// Apply the transposed convolution to channel-major `[in_c, L]`.
    ///
    /// ..
    fn forward(&self, x: &[f32], l_in: usize) -> (Vec<f32>, usize) {
        let l_out = self.out_len(l_in);
        let mut y = vec![0.0f32; self.out_c * l_out];
        if l_out == 0 {
            return (y, l_out);
        }
        let out_per_group = self.out_c / self.groups;
        let ext_len = (l_in - 1) * self.stride + self.k;
        if self.groups == self.in_c && out_per_group == 1 {
            let nt = Ops::threads().min(self.out_c.max(1));
            let rows_per = (self.out_c + nt - 1) / nt;
            let out_ptr = SendPtr(y.as_mut_ptr());
            std::thread::scope(|s| {
                for ci in 0..nt {
                    let c0 = ci * rows_per;
                    if c0 >= self.out_c {
                        break;
                    }
                    let c1 = (c0 + rows_per).min(self.out_c);
                    let mut ptr = out_ptr;
                    let this = &*self;
                    s.spawn(move || {
                        let mut ext = vec![0.0f32; ext_len];
                        let y_rows = unsafe { ptr.slice_mut(c0 * l_out, (c1 - c0) * l_out) };
                        for c in c0..c1 {
                            ext.fill(0.0);
                            let xr = &x[c * l_in..(c + 1) * l_in];
                            let wrow = &this.w[c * this.k..(c + 1) * this.k];
                            for t in 0..l_in {
                                let xi = xr[t];
                                let base = t * this.stride;
                                for kk in 0..this.k {
                                    ext[base + kk] += xi * wrow[kk];
                                }
                            }
                            let bias = this.b[c];
                            let yr = &mut y_rows[(c - c0) * l_out..(c - c0 + 1) * l_out];
                            for t in 0..l_out {
                                yr[t] = ext[t + this.pad] + bias;
                            }
                        }
                        });
                }
            });
            return (y, l_out);
        }
        // Standard grouped/ungrouped transposed conv: parallel over output channels.
        let nt = Ops::threads().min(self.out_c.max(1));
        let rows_per = (self.out_c + nt - 1) / nt;
        let out_ptr = SendPtr(y.as_mut_ptr());
        std::thread::scope(|s| {
            for ci in 0..nt {
                let o0 = ci * rows_per;
                if o0 >= self.out_c {
                    break;
                }
                let o1 = (o0 + rows_per).min(self.out_c);
                let mut ptr = out_ptr;
                let this = &*self;
                s.spawn(move || {
                    let y_rows = unsafe { ptr.slice_mut(o0 * l_out, (o1 - o0) * l_out) };
                    let in_per_group = this.in_c / this.groups;
                    for o in o0..o1 {
                        let g = o / out_per_group;
                        let o_local = o % out_per_group;
                        let mut ext = vec![0.0f32; ext_len];
                        for ic_local in 0..in_per_group {
                            let ic = g * in_per_group + ic_local;
                            let xr = &x[ic * l_in..(ic + 1) * l_in];
                            let wbase = (ic * out_per_group + o_local) * this.k;
                            #[cfg(target_arch = "x86_64")]
                            {
                                if Ops::has_avx2() && this.k >= 8 {
                                    unsafe {
                                        convt_scatter_avx2(
                                            xr,
                                            l_in,
                                            &this.w[wbase..wbase + this.k],
                                            &mut ext,
                                            this.stride,
                                            this.k,
                                        );
                                    }
                                    continue;
                                }
                            }
                            for t in 0..l_in {
                                let xi = xr[t];
                                let base = t * this.stride;
                                for kk in 0..this.k {
                                    ext[base + kk] += xi * this.w[wbase + kk];
                                }
                            }
                        }
                        let bias = this.b[o];
                        let yr = &mut y_rows[(o - o0) * l_out..(o - o0 + 1) * l_out];
                        for t in 0..l_out {
                            yr[t] = ext[t + this.pad] + bias;
                        }
                    }
                });
            }
        });
        (y, l_out)
    }
}

/// AVX2 axpy/scatter for one transposed-conv input channel over all positions.
///
/// ..
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convt_scatter_avx2(
    x_row: &[f32],
    l_in: usize,
    w_row: &[f32],
    ext: &mut [f32],
    stride: usize,
    k: usize,
) {
    use core::arch::x86_64::*;
    let ep = ext.as_mut_ptr();
    let wp = w_row.as_ptr();
    for t in 0..l_in {
        let xi = *x_row.get_unchecked(t);
        let xv = _mm256_set1_ps(xi);
        let base = ep.add(t * stride);
        let mut kk = 0usize;
        while kk + 8 <= k {
            let wv = _mm256_loadu_ps(wp.add(kk));
            let old = _mm256_loadu_ps(base.add(kk));
            let nv = _mm256_fmadd_ps(xv, wv, old);
            _mm256_storeu_ps(base.add(kk), nv);
            kk += 8;
        }
        while kk < k {
            *base.add(kk) += xi * *wp.add(kk);
            kk += 1;
        }
    }
}

/// Bidirectional single-layer LSTM with PyTorch gate ordering `[i, f, g, o]`.
#[derive(Clone)]
struct Lstm {
    inp: usize,
    hid: usize,
    w_ih_f: Vec<f32>,
    w_hh_f: Vec<f32>,
    b_ih_f: Vec<f32>,
    b_hh_f: Vec<f32>,
    w_ih_r: Vec<f32>,
    w_hh_r: Vec<f32>,
    b_ih_r: Vec<f32>,
    b_hh_r: Vec<f32>,
}

impl Lstm {
    /// Run the bidirectional LSTM over token-major `[T, in]`, returning `[T, 2*hid]`.
    ///
    /// ..
    fn forward(&self, x: &[f32], t: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; t * 2 * self.hid];
        if t == 0 {
            return out;
        }
        let rows = 4 * self.hid;
        let mut gates_f = matmul_rows(
            &self.w_ih_f,
            rows,
            self.inp,
            x,
            t,
            &self.b_ih_f,
            &self.b_hh_f,
        );
        let mut gates_r = matmul_rows(
            &self.w_ih_r,
            rows,
            self.inp,
            x,
            t,
            &self.b_ih_r,
            &self.b_hh_r,
        );
        let mut h = vec![0.0f32; self.hid];
        let mut c = vec![0.0f32; self.hid];
        let mut hh = vec![0.0f32; rows];
        for step in 0..t {
            let g = &mut gates_f[step * rows..(step + 1) * rows];
            Ops::matvec_flat(&self.w_hh_f, rows, self.hid, &h, &mut hh);
            for i in 0..rows {
                g[i] += hh[i];
            }
            self.lstm_step(g, &mut h, &mut c);
            out[step * 2 * self.hid..step * 2 * self.hid + self.hid].copy_from_slice(&h);
        }
        h.fill(0.0);
        c.fill(0.0);
        for step in (0..t).rev() {
            let g = &mut gates_r[step * rows..(step + 1) * rows];
            Ops::matvec_flat(&self.w_hh_r, rows, self.hid, &h, &mut hh);
            for i in 0..rows {
                g[i] += hh[i];
            }
            self.lstm_step(g, &mut h, &mut c);
            out[step * 2 * self.hid + self.hid..step * 2 * self.hid + 2 * self.hid]
                .copy_from_slice(&h);
        }
        out
    }

    /// Apply one LSTM cell update from gate pre-activations.
    ///
    /// ..
    fn lstm_step(&self, gates: &[f32], h: &mut [f32], c: &mut [f32]) {
        let hid = self.hid;
        for i in 0..hid {
            let gi = Ops::sigmoid(gates[i]);
            let gf = Ops::sigmoid(gates[hid + i]);
            let gg = gates[2 * hid + i].tanh();
            let go = Ops::sigmoid(gates[3 * hid + i]);
            let nc = gf * c[i] + gi * gg;
            c[i] = nc;
            h[i] = go * nc.tanh();
        }
    }
}

impl Ops {
    /// Multiply `W [rows, cols]` by token-major `X [T, cols]` plus biases.
    ///
    /// ..
    fn matvec_flat(w: &[f32], rows: usize, cols: usize, x: &[f32], y: &mut [f32]) {
        for r in 0..rows {
            let row = &w[r * cols..(r + 1) * cols];
            y[r] = Ops::dot(row, x);
        }
    }
}

/// Matrix multiply `W [rows, cols] * X [T, cols]^T + (b1 + b2)`.
///
/// ..
#[allow(clippy::too_many_arguments)]
fn matmul_rows(
    w: &[f32],
    rows: usize,
    cols: usize,
    x: &[f32],
    t: usize,
    b_ih: &[f32],
    b_hh: &[f32],
) -> Vec<f32> {
    let mut y = vec![0.0f32; t * rows];
    if t == 0 || rows == 0 {
        return y;
    }
    let nt = Ops::threads().min(rows.max(1)).min(((rows + 31) / 32).max(1));
    let rows_per = ((rows + nt - 1) / nt + 15) / 16 * 16;
    let chunks = (rows + rows_per - 1) / rows_per;
    let out_ptr = SendPtr(y.as_mut_ptr());
    std::thread::scope(|s| {
        for ci in 0..chunks {
            let r0 = ci * rows_per;
            let r1 = (r0 + rows_per).min(rows);
            let wref = w;
            let bref1 = b_ih;
            let bref2 = b_hh;
            let ptr = out_ptr;
            s.spawn(move || {
                for r in r0..r1 {
                    let row = &wref[r * cols..(r + 1) * cols];
                    let bias = bref1[r] + bref2[r];
                    for tt in 0..t {
                        let xr = &x[tt * cols..(tt + 1) * cols];
                        let v = Ops::dot(row, xr) + bias;
                        unsafe {
                            ptr.write(tt * rows + r, v);
                        }
                    }
                }
            });
        }
    });
    y
}

/// Tensor loader with typed constructors over a converted safetensors file.
struct Loader {
    st: SafeTensors,
}

impl Loader {
    /// Open a converted safetensors file.
    ///
    /// ..
    fn open(path: &Path) -> Result<Self, String> {
        Ok(Self {
            st: SafeTensors::open(path)?,
        })
    }

    /// Read one tensor as f32 values.
    ///
    /// ..
    fn read(&self, name: &str) -> Result<Vec<f32>, String> {
        self.st.read_f32(name)
    }

    /// Read one tensor and verify its element count.
    ///
    /// ..
    fn read_len(&self, name: &str, len: usize) -> Result<Vec<f32>, String> {
        let v = self.st.read_f32(name)?;
        if v.len() != len {
            return Err(format!(
                "tensor {name}: len {} != expected {len}",
                v.len()
            ));
        }
        Ok(v)
    }

    /// Load a bias vector or synthesize zeros when the layer has no bias.
    ///
    /// ..
    fn bias(&self, name: &str, len: usize, has_bias: bool) -> Result<Vec<f32>, String> {
        if has_bias {
            self.read_len(name, len)
        } else {
            Ok(vec![0.0f32; len])
        }
    }

    /// Load a Linear layer from `<prefix>.weight` and `<prefix>.bias`.
    ///
    /// ..
    fn linear(
        &self,
        prefix: &str,
        out: usize,
        inp: usize,
        has_bias: bool,
    ) -> Result<Linear, String> {
        let w = self.read_len(&format!("{prefix}.weight"), out * inp)?;
        let b = self.bias(&format!("{prefix}.bias"), out, has_bias)?;
        Ok(Linear {
            out,
            inp,
            w,
            b,
        })
    }

    /// Load a Conv1d layer from `<prefix>.weight` and optional bias.
    ///
    /// ..
    #[allow(clippy::too_many_arguments)]
    fn conv(
        &self,
        prefix: &str,
        out_c: usize,
        in_c: usize,
        k: usize,
        stride: usize,
        pad: usize,
        dilation: usize,
        has_bias: bool,
    ) -> Result<Conv1d, String> {
        let w = self.read_len(&format!("{prefix}.weight"), out_c * in_c * k)?;
        let b = self.bias(&format!("{prefix}.bias"), out_c, has_bias)?;
        Ok(Conv1d {
            out_c,
            in_c,
            k,
            stride,
            pad,
            dilation,
            w,
            b,
        })
    }

    /// Load a ConvTranspose1d layer from `<prefix>.weight` and optional bias.
    ///
    /// ..
    #[allow(clippy::too_many_arguments)]
    fn convt(
        &self,
        prefix: &str,
        in_c: usize,
        out_c: usize,
        groups: usize,
        k: usize,
        stride: usize,
        pad: usize,
        out_pad: usize,
    ) -> Result<ConvTranspose1d, String> {
        let out_per_group = out_c / groups;
        let w = self.read_len(&format!("{prefix}.weight"), in_c * out_per_group * k)?;
        let b = self.read_len(&format!("{prefix}.bias"), out_c)?;
        Ok(ConvTranspose1d {
            in_c,
            out_c,
            groups,
            k,
            stride,
            pad,
            out_pad,
            w,
            b,
        })
    }

    /// Load a bidirectional single-layer LSTM from a PyTorch parameter prefix.
    ///
    /// ..
    fn lstm(&self, prefix: &str, inp: usize, hid: usize) -> Result<Lstm, String> {
        let rows = 4 * hid;
        let w_ih_f = self.read_len(&format!("{prefix}.weight_ih_l0"), rows * inp)?;
        let w_hh_f = self.read_len(&format!("{prefix}.weight_hh_l0"), rows * hid)?;
        let b_ih_f = self.read_len(&format!("{prefix}.bias_ih_l0"), rows)?;
        let b_hh_f = self.read_len(&format!("{prefix}.bias_hh_l0"), rows)?;
        let w_ih_r = self.read_len(&format!("{prefix}.weight_ih_l0_reverse"), rows * inp)?;
        let w_hh_r = self.read_len(&format!("{prefix}.weight_hh_l0_reverse"), rows * hid)?;
        let b_ih_r = self.read_len(&format!("{prefix}.bias_ih_l0_reverse"), rows)?;
        let b_hh_r = self.read_len(&format!("{prefix}.bias_hh_l0_reverse"), rows)?;
        Ok(Lstm {
            inp,
            hid,
            w_ih_f,
            w_hh_f,
            b_ih_f,
            b_hh_f,
            w_ih_r,
            w_hh_r,
            b_ih_r,
            b_hh_r,
        })
    }

    /// Load LayerNorm affine parameters (`gamma`/`beta` names in Kokoro).
    ///
    /// ..
    fn layer_norm(&self, prefix: &str, channels: usize, eps: f32) -> Result<LayerNormParams, String> {
        let gamma = self.read_len(&format!("{prefix}.gamma"), channels)?;
        let beta = self.read_len(&format!("{prefix}.beta"), channels)?;
        Ok(LayerNormParams { gamma, beta, eps })
    }

    /// Load a standard transformer LayerNorm (`weight`/`bias` names).
    ///
    /// ..
    fn std_layer_norm(
        &self,
        prefix: &str,
        channels: usize,
        eps: f32,
    ) -> Result<LayerNormParams, String> {
        let gamma = self.read_len(&format!("{prefix}.weight"), channels)?;
        let beta = self.read_len(&format!("{prefix}.bias"), channels)?;
        Ok(LayerNormParams { gamma, beta, eps })
    }
}

/// One shared ALBERT transformer layer with post-LayerNorm attention + FFN.
struct AlbertLayer {
    q: Linear,
    k: Linear,
    v: Linear,
    dense: Linear,
    attn_ln: LayerNormParams,
    ffn: Linear,
    ffn_out: Linear,
    full_ln: LayerNormParams,
}

/// ALBERT encoder: factorized embeddings + 12 passes through one shared layer.
struct Albert {
    word_emb: Vec<f32>,
    pos_emb: Vec<f32>,
    type_emb: Vec<f32>,
    emb_ln: LayerNormParams,
    mapping: Linear,
    layer: AlbertLayer,
}

impl Albert {
    /// Load all ALBERT parameters from the converted checkpoint.
    ///
    /// ..
    fn load(ld: &Loader) -> Result<Self, String> {
        let vocab = 178usize;
        let emb = 128usize;
        let word_emb = ld.read_len("bert.embeddings.word_embeddings.weight", vocab * emb)?;
        let pos_emb = ld.read_len("bert.embeddings.position_embeddings.weight", 512 * emb)?;
        let type_emb = ld.read_len("bert.embeddings.token_type_embeddings.weight", 2 * emb)?;
        let emb_ln = ld.std_layer_norm("bert.embeddings.LayerNorm", emb, 1e-12)?;
        let mapping = ld.linear(
            "bert.encoder.embedding_hidden_mapping_in",
            768,
            128,
            true,
        )?;
        let p = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        let q = ld.linear(&format!("{p}.attention.query"), 768, 768, true)?;
        let k = ld.linear(&format!("{p}.attention.key"), 768, 768, true)?;
        let v = ld.linear(&format!("{p}.attention.value"), 768, 768, true)?;
        let dense = ld.linear(&format!("{p}.attention.dense"), 768, 768, true)?;
        let attn_ln = ld.std_layer_norm(&format!("{p}.attention.LayerNorm"), 768, 1e-12)?;
        let ffn = ld.linear(&format!("{p}.ffn"), 2048, 768, true)?;
        let ffn_out = ld.linear(&format!("{p}.ffn_output"), 768, 2048, true)?;
        let full_ln = ld.std_layer_norm(&format!("{p}.full_layer_layer_norm"), 768, 1e-12)?;
        Ok(Self {
            word_emb,
            pos_emb,
            type_emb,
            emb_ln,
            mapping,
            layer: AlbertLayer {
                q,
                k,
                v,
                dense,
                attn_ln,
                ffn,
                ffn_out,
                full_ln,
            },
        })
    }

    /// Run the 12-layer shared ALBERT encoder over token ids, returning `[T, 768]`.
    ///
    /// ..
    fn forward(&self, ids: &[usize]) -> Vec<f32> {
        let t = ids.len();
        let mut e = vec![0.0f32; t * 128];
        for (ti, &id) in ids.iter().enumerate() {
            for j in 0..128 {
                e[ti * 128 + j] =
                    self.word_emb[id * 128 + j] + self.pos_emb[ti * 128 + j] + self.type_emb[j];
            }
        }
        self.emb_ln.apply_rows(&mut e, t, 128);
        let mut hidden = self.mapping.forward_seq(&e, t);
        let heads = 12usize;
        let hd = 64usize;
        let scale = 1.0 / (hd as f32).sqrt();
        for _ in 0..12 {
            let q = self.layer.q.forward_seq(&hidden, t);
            let k = self.layer.k.forward_seq(&hidden, t);
            let v = self.layer.v.forward_seq(&hidden, t);
            let mut ctx = vec![0.0f32; t * 768];
            let mut scores = vec![0.0f32; t];
            for h in 0..heads {
                let hoff = h * hd;
                for qi in 0..t {
                    let qrow = &q[qi * 768 + hoff..qi * 768 + hoff + hd];
                    for ki in 0..t {
                        let krow = &k[ki * 768 + hoff..ki * 768 + hoff + hd];
                        scores[ki] = Ops::dot(qrow, krow) * scale;
                    }
                    let mut maxs = f32::NEG_INFINITY;
                    for &s in scores.iter() {
                        if s > maxs {
                            maxs = s;
                        }
                    }
                    let mut sum = 0.0f32;
                    for s in scores.iter_mut() {
                        *s = (*s - maxs).exp();
                        sum += *s;
                    }
                    for s in scores.iter_mut() {
                        *s /= sum;
                    }
                    let out = &mut ctx[qi * 768 + hoff..qi * 768 + hoff + hd];
                    for ki in 0..t {
                        let p = scores[ki];
                        let vrow = &v[ki * 768 + hoff..ki * 768 + hoff + hd];
                        for d in 0..hd {
                            out[d] += p * vrow[d];
                        }
                    }
                }
            }
            let attn = self.layer.dense.forward_seq(&ctx, t);
            for i in 0..hidden.len() {
                hidden[i] += attn[i];
            }
            self.layer.attn_ln.apply_rows(&mut hidden, t, 768);
            let mut f = self.layer.ffn.forward_seq(&hidden, t);
            for v in f.iter_mut() {
                *v = Ops::gelu_new(*v);
            }
            let fo = self.layer.ffn_out.forward_seq(&f, t);
            for i in 0..hidden.len() {
                hidden[i] += fo[i];
            }
            self.layer.full_ln.apply_rows(&mut hidden, t, 768);
        }
        hidden
    }
}

/// Instance-norm AdaIN transform with a style-to-(gamma,beta) linear projection.
struct AdaIn1d {
    channels: usize,
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
}

impl AdaIn1d {
    /// Load an AdaIN layer from `<prefix>.fc.weight` and `<prefix>.fc.bias`.
    ///
    /// ..
    fn load(ld: &Loader, prefix: &str, channels: usize) -> Result<Self, String> {
        let fc_w = ld.read_len(&format!("{prefix}.fc.weight"), channels * 2 * STYLE_DIM)?;
        let fc_b = ld.read_len(&format!("{prefix}.fc.bias"), channels * 2)?;
        Ok(Self {
            channels,
            fc_w,
            fc_b,
        })
    }

    /// Apply instance norm + style affine to channel-major `[C, L]`.
    ///
    /// ..
    fn forward(&self, x: &[f32], l: usize, s: &[f32]) -> Vec<f32> {
        let c = self.channels;
        let mut h = vec![0.0f32; c * 2];
        for o in 0..c * 2 {
            let row = &self.fc_w[o * STYLE_DIM..(o + 1) * STYLE_DIM];
            h[o] = Ops::dot(row, s) + self.fc_b[o];
        }
        let mut y = vec![0.0f32; c * l];
        let eps = 1e-5f32;
        for ch in 0..c {
            let row = &x[ch * l..(ch + 1) * l];
            let mut mean = 0.0f32;
            for &v in row {
                mean += v;
            }
            mean /= l as f32;
            let mut var = 0.0f32;
            for &v in row {
                let d = v - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / l as f32 + eps).sqrt();
            let gamma = 1.0 + h[ch];
            let beta = h[c + ch];
            let dst = &mut y[ch * l..(ch + 1) * l];
            for ti in 0..l {
                dst[ti] = (row[ti] - mean) * inv * gamma + beta;
            }
        }
        y
    }
}

/// Snake activation `x + (1/a) * sin(a*x)^2` with per-channel alpha.
///
/// ..
fn snake_in_place(x: &mut [f32], channels: usize, l: usize, alpha: &[f32]) {
    for c in 0..channels {
        let a = alpha[c];
        let inv = 1.0 / a;
        let row = &mut x[c * l..(c + 1) * l];
        for v in row.iter_mut() {
            let s = (a * *v).sin();
            *v += inv * s * s;
        }
    }
}

/// StyleTTS2 AdaIN residual block with dilated convs and Snake activations.
struct AdaInBlock1 {
    convs1: Vec<Conv1d>,
    convs2: Vec<Conv1d>,
    adain1: Vec<AdaIn1d>,
    adain2: Vec<AdaIn1d>,
    alpha1: Vec<Vec<f32>>,
    alpha2: Vec<Vec<f32>>,
    channels: usize,
}

impl AdaInBlock1 {
    /// Load an AdaINResBlock1 at `prefix` with kernel size `k` and dilations.
    ///
    /// ..
    fn load(ld: &Loader, prefix: &str, channels: usize, k: usize) -> Result<Self, String> {
        let dil = [1usize, 3, 5];
        let mut convs1 = Vec::with_capacity(3);
        let mut convs2 = Vec::with_capacity(3);
        let mut adain1 = Vec::with_capacity(3);
        let mut adain2 = Vec::with_capacity(3);
        let mut alpha1 = Vec::with_capacity(3);
        let mut alpha2 = Vec::with_capacity(3);
        for i in 0..3 {
            let pad1 = ((k * dil[i]) - dil[i]) / 2;
            convs1.push(ld.conv(
                &format!("{prefix}.convs1.{i}"),
                channels,
                channels,
                k,
                1,
                pad1,
                dil[i],
                true,
            )?);
            convs2.push(ld.conv(
                &format!("{prefix}.convs2.{i}"),
                channels,
                channels,
                k,
                1,
                (k - 1) / 2,
                1,
                true,
            )?);
            adain1.push(AdaIn1d::load(ld, &format!("{prefix}.adain1.{i}"), channels)?);
            adain2.push(AdaIn1d::load(ld, &format!("{prefix}.adain2.{i}"), channels)?);
            alpha1.push(ld.read_len(&format!("{prefix}.alpha1.{i}"), channels)?);
            alpha2.push(ld.read_len(&format!("{prefix}.alpha2.{i}"), channels)?);
        }
        Ok(Self {
            convs1,
            convs2,
            adain1,
            adain2,
            alpha1,
            alpha2,
            channels,
        })
    }

    /// Run the three residual Snake+AdaIN+conv stages on `[C, L]`.
    ///
    /// ..
    fn forward(&self, x: &[f32], l: usize, s: &[f32]) -> Vec<f32> {
        let mut cur = x.to_vec();
        for i in 0..3 {
            let mut xt = self.adain1[i].forward(&cur, l, s);
            snake_in_place(&mut xt, self.channels, l, &self.alpha1[i]);
            let (mut c1, _) = self.convs1[i].forward(&xt, l);
            let l2 = l;
            let mut n2 = self.adain2[i].forward(&c1, l2, s);
            snake_in_place(&mut n2, self.channels, l2, &self.alpha2[i]);
            let (c2, _) = self.convs2[i].forward(&n2, l2);
            for j in 0..cur.len() {
                cur[j] = c2[j] + cur[j];
            }
            c1.clear();
        }
        cur
    }
}

/// StyleTTS2 residual block with optional nearest-upsample shortcut and pooling.
struct AdainResBlk {
    conv1: Conv1d,
    conv2: Conv1d,
    norm1: AdaIn1d,
    norm2: AdaIn1d,
    conv1x1: Option<Conv1d>,
    pool: Option<ConvTranspose1d>,
    upsample: bool,
    learned_sc: bool,
}

impl AdainResBlk {
    /// Load an AdainResBlk1d with explicit input/output channel counts.
    ///
    /// ..
    #[allow(clippy::too_many_arguments)]
    fn load(
        ld: &Loader,
        prefix: &str,
        dim_in: usize,
        dim_out: usize,
        upsample: bool,
    ) -> Result<Self, String> {
        let conv1 = ld.conv(&format!("{prefix}.conv1"), dim_out, dim_in, 3, 1, 1, 1, true)?;
        let conv2 = ld.conv(&format!("{prefix}.conv2"), dim_out, dim_out, 3, 1, 1, 1, true)?;
        let norm1 = AdaIn1d::load(ld, &format!("{prefix}.norm1"), dim_in)?;
        let norm2 = AdaIn1d::load(ld, &format!("{prefix}.norm2"), dim_out)?;
        let learned_sc = dim_in != dim_out;
        let conv1x1 = if learned_sc {
            Some(ld.conv(
                &format!("{prefix}.conv1x1"),
                dim_out,
                dim_in,
                1,
                1,
                0,
                1,
                false,
            )?)
        } else {
            None
        };
        let pool = if upsample {
            Some(ld.convt(
                &format!("{prefix}.pool"),
                dim_in,
                dim_in,
                dim_in,
                3,
                2,
                1,
                1,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv1,
            conv2,
            norm1,
            norm2,
            conv1x1,
            pool,
            upsample,
            learned_sc,
        })
    }

    /// Apply the residual block to `[dim_in, L]`, returning `[dim_out, L or 2L]`.
    ///
    /// ..
    fn forward(&self, x: &[f32], l: usize, s: &[f32]) -> (Vec<f32>, usize) {
        // Shortcut branch.
        let (mut short, l2) = if self.upsample {
            let up = Ops::nearest_upsample(x, self.conv1.in_c, l, 2);
            if self.learned_sc {
                self.conv1x1.as_ref().unwrap().forward(&up, l * 2)
            } else {
                (up, l * 2)
            }
        } else if self.learned_sc {
            self.conv1x1.as_ref().unwrap().forward(x, l)
        } else {
            (x.to_vec(), l)
        };
        // Residual branch.
        let mut n1 = self.norm1.forward(x, l, s);
        Ops::leaky_relu_in_place(&mut n1, 0.2);
        let (pooled, lp) = if let Some(p) = &self.pool {
            p.forward(&n1, l)
        } else {
            (n1, l)
        };
        let (mut c1, lc1) = self.conv1.forward(&pooled, lp);
        let mut n2 = self.norm2.forward(&c1, lc1, s);
        Ops::leaky_relu_in_place(&mut n2, 0.2);
        let (res, lr) = self.conv2.forward(&n2, lc1);
        let scale = std::f32::consts::FRAC_1_SQRT_2;
        for i in 0..res.len() {
            short[i] = (res[i] + short[i]) * scale;
        }
        c1.clear();
        let _ = l2;
        (short, lr)
    }
}

/// Text encoder: symbol embedding, 3 conv/LayerNorm/LeakyReLU blocks, then BiLSTM.
struct TextEncoder {
    embedding: Vec<f32>,
    convs: Vec<Conv1d>,
    norms: Vec<LayerNormParams>,
    lstm: Lstm,
}

impl TextEncoder {
    /// Load the text encoder weights from the converted checkpoint.
    ///
    /// ..
    fn load(ld: &Loader) -> Result<Self, String> {
        let embedding = ld.read_len("text_encoder.embedding.weight", 178 * HIDDEN)?;
        let mut convs = Vec::with_capacity(3);
        let mut norms = Vec::with_capacity(3);
        for i in 0..3 {
            convs.push(ld.conv(
                &format!("text_encoder.cnn.{i}.0"),
                HIDDEN,
                HIDDEN,
                5,
                1,
                2,
                1,
                true,
            )?);
            norms.push(ld.layer_norm(
                &format!("text_encoder.cnn.{i}.1"),
                HIDDEN,
                1e-5,
            )?);
        }
        let lstm = ld.lstm("text_encoder.lstm", HIDDEN, HIDDEN / 2)?;
        Ok(Self {
            embedding,
            convs,
            norms,
            lstm,
        })
    }

    /// Encode token ids into channel-major `[512, T]` features.
    ///
    /// ..
    fn forward(&self, ids: &[usize]) -> Vec<f32> {
        let t = ids.len();
        let mut x_cm = vec![0.0f32; HIDDEN * t];
        for (ti, &id) in ids.iter().enumerate() {
            let row = &self.embedding[id * HIDDEN..(id + 1) * HIDDEN];
            for c in 0..HIDDEN {
                x_cm[c * t + ti] = row[c];
            }
        }
        let mut cur = x_cm;
        for i in 0..3 {
            let (mut y, l) = self.convs[i].forward(&cur, t);
            self.norms[i].apply_channels(&mut y, HIDDEN, l);
            Ops::leaky_relu_in_place(&mut y, 0.2);
            cur = y;
        }
        let mut toks = vec![0.0f32; t * HIDDEN];
        for c in 0..HIDDEN {
            for ti in 0..t {
                toks[ti * HIDDEN + c] = cur[c * t + ti];
            }
        }
        let enc = self.lstm.forward(&toks, t);
        let mut out = vec![0.0f32; HIDDEN * t];
        for ti in 0..t {
            for c in 0..HIDDEN {
                out[c * t + ti] = enc[ti * HIDDEN + c];
            }
        }
        out
    }
}

/// AdaLayerNorm variant used inside the duration encoder (no affine, style gain).
struct StyleLayerNorm {
    channels: usize,
    fc_w: Vec<f32>,
    fc_b: Vec<f32>,
}

impl StyleLayerNorm {
    /// Load the style projection `fc` for a duration AdaLayerNorm.
    ///
    /// ..
    fn load(ld: &Loader, prefix: &str, channels: usize) -> Result<Self, String> {
        let fc_w = ld.read_len(&format!("{prefix}.fc.weight"), channels * 2 * STYLE_DIM)?;
        let fc_b = ld.read_len(&format!("{prefix}.fc.bias"), channels * 2)?;
        Ok(Self {
            channels,
            fc_w,
            fc_b,
        })
    }

    /// Normalize channel-major `[C, L]` then apply style gamma/beta.
    ///
    /// ..
    fn forward(&self, x: &[f32], l: usize, s: &[f32]) -> Vec<f32> {
        let c = self.channels;
        let mut h = vec![0.0f32; c * 2];
        for o in 0..c * 2 {
            let row = &self.fc_w[o * STYLE_DIM..(o + 1) * STYLE_DIM];
            h[o] = Ops::dot(row, s) + self.fc_b[o];
        }
        let mut y = vec![0.0f32; c * l];
        let eps = 1e-5f32;
        for t in 0..l {
            let mut mean = 0.0f32;
            for ch in 0..c {
                mean += x[ch * l + t];
            }
            mean /= c as f32;
            let mut var = 0.0f32;
            for ch in 0..c {
                let d = x[ch * l + t] - mean;
                var += d * d;
            }
            let inv = 1.0 / (var / c as f32 + eps).sqrt();
            for ch in 0..c {
                let norm = (x[ch * l + t] - mean) * inv;
                y[ch * l + t] = (1.0 + h[ch]) * norm + h[c + ch];
            }
        }
        y
    }
}

/// Prosody duration encoder: three BiLSTM + AdaLayerNorm stages.
struct DurationEncoder {
    lstms: Vec<Lstm>,
    norms: Vec<StyleLayerNorm>,
}

impl DurationEncoder {
    /// Load the duration encoder stages from `predictor.text_encoder`.
    ///
    /// ..
    fn load(ld: &Loader) -> Result<Self, String> {
        let mut lstms = Vec::with_capacity(3);
        let mut norms = Vec::with_capacity(3);
        for i in 0..3 {
            lstms.push(ld.lstm(
                &format!("predictor.text_encoder.lstms.{}", 2 * i),
                640,
                256,
            )?);
            norms.push(StyleLayerNorm::load(
                ld,
                &format!("predictor.text_encoder.lstms.{}", 2 * i + 1),
                512,
            )?);
        }
        Ok(Self { lstms, norms })
    }

    /// Run the duration encoder, returning token-major `[T, 640]`.
    ///
    /// ..
    fn forward(&self, d_en: &[f32], l: usize, s: &[f32]) -> Vec<f32> {
        let mut cur = d_en.to_vec(); // [512, T]
        let mut xt = vec![0.0f32; l * 640];
        for stage in 0..3 {
            for t in 0..l {
                let row = &mut xt[t * 640..(t + 1) * 640];
                for c in 0..512 {
                    row[c] = cur[c * l + t];
                }
                row[512..640].copy_from_slice(s);
            }
            let enc = self.lstms[stage].forward(&xt, l); // [T, 512]
            let mut cm = vec![0.0f32; 512 * l];
            for t in 0..l {
                for c in 0..512 {
                    cm[c * l + t] = enc[t * 512 + c];
                }
            }
            cur = self.norms[stage].forward(&cm, l, s);
        }
        // Final [T, 640] = concat(norm output [512], style [128]).
        let mut out = vec![0.0f32; l * 640];
        for t in 0..l {
            let row = &mut out[t * 640..(t + 1) * 640];
            for c in 0..512 {
                row[c] = cur[c * l + t];
            }
            row[512..640].copy_from_slice(s);
        }
        out
    }
}

/// Prosody predictor: duration, shared LSTM, F0/N residual branches.
struct Prosody {
    dur_enc: DurationEncoder,
    lstm: Lstm,
    dur_proj: Linear,
    shared: Lstm,
    f0_blocks: Vec<AdainResBlk>,
    n_blocks: Vec<AdainResBlk>,
    f0_proj: Conv1d,
    n_proj: Conv1d,
}

impl Prosody {
    /// Load all prosody predictor parameters.
    ///
    /// ..
    fn load(ld: &Loader) -> Result<Self, String> {
        let dur_enc = DurationEncoder::load(ld)?;
        let lstm = ld.lstm("predictor.lstm", 640, 256)?;
        let dur_proj = ld.linear("predictor.duration_proj.linear_layer", 50, 512, true)?;
        let shared = ld.lstm("predictor.shared", 640, 256)?;
        let f0_blocks = vec![
            AdainResBlk::load(ld, "predictor.F0.0", 512, 512, false)?,
            AdainResBlk::load(ld, "predictor.F0.1", 512, 256, true)?,
            AdainResBlk::load(ld, "predictor.F0.2", 256, 256, false)?,
        ];
        let n_blocks = vec![
            AdainResBlk::load(ld, "predictor.N.0", 512, 512, false)?,
            AdainResBlk::load(ld, "predictor.N.1", 512, 256, true)?,
            AdainResBlk::load(ld, "predictor.N.2", 256, 256, false)?,
        ];
        let f0_proj = ld.conv("predictor.F0_proj", 1, 256, 1, 1, 0, 1, true)?;
        let n_proj = ld.conv("predictor.N_proj", 1, 256, 1, 1, 0, 1, true)?;
        Ok(Self {
            dur_enc,
            lstm,
            dur_proj,
            shared,
            f0_blocks,
            n_blocks,
            f0_proj,
            n_proj,
        })
    }

    /// Predict integer per-token durations from token-major `[T, 512]` encoder state.
    ///
    /// ..
    fn predict_durations(
        &self,
        d_en: &[f32],
        l: usize,
        s: &[f32],
        speed: f32,
    ) -> (Vec<usize>, Vec<f32>) {
        let enc = self.dur_enc.forward(d_en, l, s); // [T, 640]
        let x = self.lstm.forward(&enc, l); // [T, 512]
        let proj = self.dur_proj.forward_seq(&x, l); // [T, 50]
        let mut out = Vec::with_capacity(l);
        for t in 0..l {
            let mut sum = 0.0f32;
            for k in 0..50 {
                sum += Ops::sigmoid(proj[t * 50 + k]);
            }
            let dur = (sum / speed).round_ties_even();
            out.push(if dur < 1.0 { 1 } else { dur as usize });
        }
        (out, enc)
    }

    /// Run the shared LSTM and F0/N branches on aligned features `[640, M]`.
    ///
    /// ..
    fn f0_n_train(&self, en_cm: &[f32], m: usize, s: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut toks = vec![0.0f32; m * 640];
        for c in 0..640 {
            for t in 0..m {
                toks[t * 640 + c] = en_cm[c * m + t];
            }
        }
        let sh = self.shared.forward(&toks, m); // [M, 512]
        let mut base = vec![0.0f32; 512 * m];
        for t in 0..m {
            for c in 0..512 {
                base[c * m + t] = sh[t * 512 + c];
            }
        }
        let mut f0 = base.clone();
        let mut l = m;
        for blk in &self.f0_blocks {
            let (y, l2) = blk.forward(&f0, l, s);
            f0 = y;
            l = l2;
        }
        let (f0_out, _) = self.f0_proj.forward(&f0, l);
        let mut n = base;
        let mut ln = m;
        for blk in &self.n_blocks {
            let (y, l2) = blk.forward(&n, ln, s);
            n = y;
            ln = l2;
        }
        let (n_out, _) = self.n_proj.forward(&n, ln);
        (f0_out, n_out)
    }
}

/// STFT excitation source generator (harmonic sine + noise through l_linear).
struct SourceGen {
    w: Vec<f32>,
    b: f32,
}

/// Deterministic splitmix64 PRNG for the stochastic excitation noise.
struct Rng {
    state: u64,
    spare: Option<f32>,
}

impl Rng {
    /// Seed the generator.
    ///
    /// ..
    fn new(seed: u64) -> Self {
        Self {
            state: seed.wrapping_add(0x9e37_79b9_7f4a_7c15),
            spare: None,
        }
    }

    /// Next splitmix64 word.
    ///
    /// ..
    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    /// Uniform sample in `[0, 1)`.
    ///
    /// ..
    fn uniform(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) / (1u32 << 24) as f32
    }

    /// Standard normal sample via Box-Muller with spare caching.
    ///
    /// ..
    fn normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let mut u1 = self.uniform();
        if u1 < 1e-7 {
            u1 = 1e-7;
        }
        let u2 = self.uniform();
        let r = (-2.0 * u1.ln()).sqrt();
        let th = 2.0 * std::f32::consts::PI * u2;
        self.spare = Some(r * th.sin());
        r * th.cos()
    }
}

impl SourceGen {
    /// Load the source module's 9-to-1 harmonic mixing linear layer.
    ///
    /// ..
    fn load(ld: &Loader) -> Result<Self, String> {
        let w = ld.read_len("decoder.generator.m_source.l_linear.weight", 9)?;
        let bv = ld.read_len("decoder.generator.m_source.l_linear.bias", 1)?;
        Ok(Self { w, b: bv[0] })
    }

    /// Compute the harmonic excitation source waveform of length `300 * l_curve`.
    ///
    /// ..
    fn excitation(&self, f0_curve: &[f32], noise_seed: Option<u64>) -> Vec<f32> {
        let l_curve = f0_curve.len(); // 2M
        let ups = 300usize; // prod(upsample_rates) * hop
        let l = l_curve * ups; // 600M
        let sr = 24000.0f32;
        let sine_amp = 0.1f32;
        let noise_std = 0.003f32;
        // rad_values downsampled by 300 samples both fall in the same constant
        // nearest-upsampled F0 segment, so rad_down = (f0*j/sr) % 1.
        let mut phase_in: Vec<f32> = vec![0.0f32; 9 * l_curve];
        for j in 0..9 {
            let mult = (j + 1) as f32;
            let mut cum = 0.0f32;
            for o in 0..l_curve {
                let rad = ((f0_curve[o] * mult) / sr) % 1.0;
                cum += rad;
                phase_in[j * l_curve + o] = cum * 2.0 * std::f32::consts::PI * 300.0;
            }
        }
        let mut rng = noise_seed.map(Rng::new);
        let mut out = vec![0.0f32; l];
        let inv_ups = 1.0f32 / ups as f32;
        let mut phases = [0.0f32; 9];
        for t in 0..l {
            // Linear interpolation align_corners=False from l_curve to l.
            let mut pos = (t as f32 + 0.5) * inv_ups - 0.5;
            if pos < 0.0 {
                pos = 0.0;
            }
            let last = (l_curve - 1) as f32;
            if pos > last {
                pos = last;
            }
            let x0 = pos.floor() as usize;
            let x1 = (x0 + 1).min(l_curve - 1);
            let frac = pos - x0 as f32;
            for j in 0..9 {
                let a = phase_in[j * l_curve + x0];
                let b = phase_in[j * l_curve + x1];
                phases[j] = (a + (b - a) * frac).sin() * sine_amp;
            }
            let f0t = f0_curve[t / ups];
            let uv = if f0t > 10.0 { 1.0f32 } else { 0.0f32 };
            let noise_amp = uv * noise_std + (1.0 - uv) * (sine_amp / 3.0);
            let mut acc = self.b;
            for j in 0..9 {
                let noise = if let Some(r) = rng.as_mut() {
                    noise_amp * r.normal()
                } else {
                    0.0
                };
                let sw = phases[j] * uv + noise;
                acc += self.w[j] * sw;
            }
            out[t] = acc.tanh();
        }
        out
    }
}

/// iSTFTNet generator: transposed-conv upsampling + Snake resblocks + 20-pt iSTFT.
struct Generator {
    source: SourceGen,
    noise_convs: Vec<Conv1d>,
    noise_res: Vec<AdaInBlock1>,
    ups: Vec<ConvTranspose1d>,
    resblocks: Vec<Vec<AdaInBlock1>>,
    conv_post: Conv1d,
}

/// Precomputed 20-point STFT/iSTFT constants and helpers.
struct Stft20;

impl Stft20 {
    /// Periodic Hann window of length 20.
    ///
    /// ..
    fn window() -> [f32; 20] {
        let mut w = [0.0f32; 20];
        for n in 0..20 {
            w[n] = 0.5 * (1.0 - (2.0 * std::f32::consts::PI * n as f32 / 20.0).cos());
        }
        w
    }

    /// Compute magnitude+phase STFT features `[22, frames]` from a source wave.
    ///
    /// ..
    fn transform(src: &[f32]) -> (Vec<f32>, usize) {
        let l = src.len();
        let frames = l / 5 + 1;
        let mut padded = vec![0.0f32; l + 20];
        for i in 0..10 {
            padded[i] = src[10 - i];
        }
        padded[10..10 + l].copy_from_slice(src);
        for i in 0..10 {
            padded[10 + l + i] = src[l - 2 - i];
        }
        let mut cos_tab = [[0.0f32; 20]; 11];
        let mut sin_tab = [[0.0f32; 20]; 11];
        for k in 0..11 {
            for n in 0..20 {
                let ang = 2.0 * std::f32::consts::PI * (k * n) as f32 / 20.0;
                cos_tab[k][n] = ang.cos();
                sin_tab[k][n] = ang.sin();
            }
        }
        let win = Self::window();
        let mut har = vec![0.0f32; 22 * frames];
        let mut frame = [0.0f32; 20];
        for f in 0..frames {
            let start = f * 5;
            for n in 0..20 {
                frame[n] = padded[start + n] * win[n];
            }
            for k in 0..11 {
                let mut re = 0.0f32;
                let mut im = 0.0f32;
                for n in 0..20 {
                    re += frame[n] * cos_tab[k][n];
                    im -= frame[n] * sin_tab[k][n];
                }
                har[k * frames + f] = (re * re + im * im).sqrt();
                har[(11 + k) * frames + f] = im.atan2(re);
            }
        }
        (har, frames)
    }

    /// Inverse STFT from 11-bin complex spectra, returning length `(frames-1)*5`.
    ///
    /// ..
    fn inverse(real: &[f32], imag: &[f32], frames: usize) -> Vec<f32> {
        let mut cos_tab = [[0.0f32; 20]; 11];
        let mut sin_tab = [[0.0f32; 20]; 11];
        for k in 0..11 {
            for n in 0..20 {
                let ang = 2.0 * std::f32::consts::PI * (k * n) as f32 / 20.0;
                cos_tab[k][n] = ang.cos();
                sin_tab[k][n] = ang.sin();
            }
        }
        let win = Self::window();
        let raw_len = 20 + frames.saturating_sub(1) * 5;
        let mut buf = vec![0.0f32; raw_len];
        let mut wsum = vec![0.0f32; raw_len];
        let scale = 1.0f32 / 20.0;
        for f in 0..frames {
            let off = f * 5;
            let mut fr = [0.0f32; 20];
            for n in 0..20 {
                let mut val = real[f] + real[10 * frames + f] * (std::f32::consts::PI * n as f32).cos();
                for k in 1..10 {
                    val += 2.0
                        * (real[k * frames + f] * cos_tab[k][n]
                            - imag[k * frames + f] * sin_tab[k][n]);
                }
                fr[n] = val * scale * win[n];
            }
            for n in 0..20 {
                buf[off + n] += fr[n];
                wsum[off + n] += win[n] * win[n];
            }
        }
        let out_len = frames.saturating_sub(1) * 5;
        let mut out = vec![0.0f32; out_len];
        for i in 0..out_len {
            let idx = i + 10;
            let ws = wsum[idx];
            out[i] = if ws > 1e-11 { buf[idx] / ws } else { 0.0 };
        }
        out
    }
}

impl Generator {
    /// Load all generator parameters from the converted checkpoint.
    ///
    /// ..
    fn load(ld: &Loader) -> Result<Self, String> {
        let source = SourceGen::load(ld)?;
        let noise_convs = vec![
            ld.conv("decoder.generator.noise_convs.0", 256, 22, 12, 6, 3, 1, true)?,
            ld.conv("decoder.generator.noise_convs.1", 128, 22, 1, 1, 0, 1, true)?,
        ];
        let noise_res = vec![
            AdaInBlock1::load(ld, "decoder.generator.noise_res.0", 256, 7)?,
            AdaInBlock1::load(ld, "decoder.generator.noise_res.1", 128, 11)?,
        ];
        let ups = vec![
            ld.convt("decoder.generator.ups.0", 512, 256, 1, 20, 10, 5, 0)?,
            ld.convt("decoder.generator.ups.1", 256, 128, 1, 12, 6, 3, 0)?,
        ];
        let kernels = [3usize, 7, 11];
        let mut resblocks = Vec::with_capacity(2);
        for stage in 0..2 {
            let ch = if stage == 0 { 256 } else { 128 };
            let mut blocks = Vec::with_capacity(3);
            for j in 0..3 {
                let idx = stage * 3 + j;
                blocks.push(AdaInBlock1::load(
                    ld,
                    &format!("decoder.generator.resblocks.{idx}"),
                    ch,
                    kernels[j],
                )?);
            }
            resblocks.push(blocks);
        }
        let conv_post = ld.conv("decoder.generator.conv_post", 22, 128, 7, 1, 3, 1, true)?;
        Ok(Self {
            source,
            noise_convs,
            noise_res,
            ups,
            resblocks,
            conv_post,
        })
    }

    /// Generate a waveform from decoder features `[512, 2M]`, style and F0 curve.
    ///
    /// ..
    fn forward(
        &self,
        x_in: &[f32],
        l_in: usize,
        s: &[f32],
        f0_curve: &[f32],
        noise_seed: Option<u64>,
    ) -> Vec<f32> {
        let src = self.source.excitation(f0_curve, noise_seed);
        let frames_src = src.len() / 5 + 1;
        let (har, _hframes) = Stft20::transform(&src);
        // Stage 0 noise branch.
        let (x_nc0, l_nc0) = self.noise_convs[0].forward(&har, frames_src);
        let x_source0 = self.noise_res[0].forward(&x_nc0, l_nc0, s);
        let mut x = x_in.to_vec();
        let mut l = l_in;
        // Stage 0 upsample + noise + resblocks.
        Ops::leaky_relu_in_place(&mut x, 0.1);
        let (up0, l0) = self.ups[0].forward(&x, l);
        x = up0;
        l = l0;
        for j in 0..x.len() {
            x[j] += x_source0[j];
        }
        x = self.resblock_avg(&self.resblocks[0], &x, l, s);
        // Stage 1 noise branch.
        let (x_nc1, l_nc1) = self.noise_convs[1].forward(&har, frames_src);
        let x_source1 = self.noise_res[1].forward(&x_nc1, l_nc1, s);
        // Stage 1 upsample + reflection pad + noise + resblocks.
        Ops::leaky_relu_in_place(&mut x, 0.1);
        let (up1, l1) = self.ups[1].forward(&x, l);
        let mut padded = vec![0.0f32; 128 * (l1 + 1)];
        for c in 0..128 {
            padded[c * (l1 + 1)] = up1[c * l1 + 1];
            padded[c * (l1 + 1) + 1..(c + 1) * (l1 + 1)]
                .copy_from_slice(&up1[c * l1..(c + 1) * l1]);
        }
        x = padded;
        l = l1 + 1;
        for j in 0..x.len() {
            x[j] += x_source1[j];
        }
        x = self.resblock_avg(&self.resblocks[1], &x, l, s);
        // Post conv -> 22 channels (11 magnitude logits + 11 phase logits).
        Ops::leaky_relu_in_place(&mut x, 0.01);
        let (post, lf) = self.conv_post.forward(&x, l);
        let frames = lf;
        let mut real = vec![0.0f32; 11 * frames];
        let mut imag = vec![0.0f32; 11 * frames];
        for k in 0..11 {
            for f in 0..frames {
                let mag = post[k * frames + f].exp();
                let ph = post[(11 + k) * frames + f].sin();
                real[k * frames + f] = mag * ph.cos();
                imag[k * frames + f] = mag * ph.sin();
            }
        }
        Stft20::inverse(&real, &imag, frames)
    }

    /// Run the three parallel resblocks of one upsample stage and average them.
    ///
    /// ..
    fn resblock_avg(&self, blocks: &[AdaInBlock1], x: &[f32], l: usize, s: &[f32]) -> Vec<f32> {
        let mut acc = vec![0.0f32; x.len()];
        for blk in blocks {
            let y = blk.forward(x, l, s);
            for i in 0..acc.len() {
                acc[i] += y[i];
            }
        }
        for v in acc.iter_mut() {
            *v /= blocks.len() as f32;
        }
        acc
    }
}

/// Decoder: F0/N downsampling, AdainResBlk stack, and iSTFTNet generator.
struct Decoder {
    f0_conv: Conv1d,
    n_conv: Conv1d,
    encode: AdainResBlk,
    decode: Vec<AdainResBlk>,
    asr_res: Conv1d,
    generator: Generator,
}

impl Decoder {
    /// Load the decoder and generator parameters.
    ///
    /// ..
    fn load(ld: &Loader) -> Result<Self, String> {
        let f0_conv = ld.conv("decoder.F0_conv", 1, 1, 3, 2, 1, 1, true)?;
        let n_conv = ld.conv("decoder.N_conv", 1, 1, 3, 2, 1, 1, true)?;
        let encode = AdainResBlk::load(ld, "decoder.encode", 514, 1024, false)?;
        let decode = vec![
            AdainResBlk::load(ld, "decoder.decode.0", 1090, 1024, false)?,
            AdainResBlk::load(ld, "decoder.decode.1", 1090, 1024, false)?,
            AdainResBlk::load(ld, "decoder.decode.2", 1090, 1024, false)?,
            AdainResBlk::load(ld, "decoder.decode.3", 1090, 512, true)?,
        ];
        let asr_res = ld.conv("decoder.asr_res.0", 64, 512, 1, 1, 0, 1, true)?;
        let generator = Generator::load(ld)?;
        Ok(Self {
            f0_conv,
            n_conv,
            encode,
            decode,
            asr_res,
            generator,
        })
    }

    /// Concatenate channel-major tensors along the channel axis at equal length.
    ///
    /// ..
    fn concat_channels(parts: &[&[f32]], l: usize) -> Vec<f32> {
        let total: usize = parts.iter().map(|p| p.len() / l).sum();
        let mut out = Vec::with_capacity(total * l);
        for p in parts {
            out.extend_from_slice(p);
        }
        out
    }

    /// Run the decoder from aligned asr/F0/N features to 24 kHz audio.
    ///
    /// ..
    fn forward(
        &self,
        asr: &[f32],
        asr_l: usize,
        f0_curve: &[f32],
        n_curve: &[f32],
        s: &[f32],
        noise_seed: Option<u64>,
    ) -> Vec<f32> {
        let (f0_ds, lf0) = self.f0_conv.forward(f0_curve, f0_curve.len());
        let (n_ds, ln) = self.n_conv.forward(n_curve, n_curve.len());
        let len_m = asr_l;
        let _ = (lf0, ln);
        let cat0 = Self::concat_channels(&[asr, &f0_ds, &n_ds], len_m);
        let (mut x, mut l) = self.encode.forward(&cat0, len_m, s);
        let (asr_res, _) = self.asr_res.forward(asr, asr_l);
        let mut use_res = true;
        for blk in &self.decode {
            if use_res {
                let cat = Self::concat_channels(&[&x, &asr_res, &f0_ds, &n_ds], l);
                let (y, l2) = blk.forward(&cat, l, s);
                x = y;
                l = l2;
            } else {
                let (y, l2) = blk.forward(&x, l, s);
                x = y;
                l = l2;
            }
            if blk.upsample {
                use_res = false;
            }
        }
        self.generator.forward(&x, l, s, f0_curve, noise_seed)
    }
}

/// Complete loaded Kokoro-82M network weights.
struct ModelWeights {
    bert: Albert,
    bert_encoder: Linear,
    predictor: Prosody,
    text_encoder: TextEncoder,
    decoder: Decoder,
}

impl ModelWeights {
    /// Load every network component from a converted model safetensors file.
    ///
    /// ..
    fn load(path: &Path) -> Result<Self, String> {
        let ld = Loader::open(path)?;
        let bert = Albert::load(&ld)?;
        let bert_encoder = ld.linear("bert_encoder", 512, 768, true)?;
        let predictor = Prosody::load(&ld)?;
        let text_encoder = TextEncoder::load(&ld)?;
        let decoder = Decoder::load(&ld)?;
        Ok(Self {
            bert,
            bert_encoder,
            predictor,
            text_encoder,
            decoder,
        })
    }

    /// Run the full network on an id sequence and style vector, returning audio + durations.
    ///
    /// ..
    fn forward(
        &self,
        ids: &[usize],
        ref_s: &[f32],
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Result<(Vec<f32>, Vec<usize>), String> {
        let t = ids.len();
        if t > 512 {
            return Err(format!("phoneme id sequence too long: {} > 512", t));
        }
        let s_dec = &ref_s[0..STYLE_DIM];
        let s_pred = &ref_s[STYLE_DIM..2 * STYLE_DIM];
        let bert_dur = self.bert.forward(ids); // [T, 768]
        let d_tok = self.bert_encoder.forward_seq(&bert_dur, t); // [T, 512]
        let mut d_en = vec![0.0f32; HIDDEN * t];
        for ti in 0..t {
            for c in 0..HIDDEN {
                d_en[c * t + ti] = d_tok[ti * HIDDEN + c];
            }
        }
        let (pred_dur, d_enc) = self.predictor.predict_durations(&d_en, t, s_pred, speed);
        let m: usize = pred_dur.iter().sum();
        if m == 0 {
            return Err("predicted zero duration".to_string());
        }
        let mut src_tokens = Vec::with_capacity(m);
        for (ti, &dur) in pred_dur.iter().enumerate() {
            for _ in 0..dur {
                src_tokens.push(ti);
            }
        }
        let mut en_cm = vec![0.0f32; 640 * m];
        for (n, &tok) in src_tokens.iter().enumerate() {
            let src = &d_enc[tok * 640..(tok + 1) * 640];
            for c in 0..640 {
                en_cm[c * m + n] = src[c];
            }
        }
        let (f0_curve, n_curve) = self.predictor.f0_n_train(&en_cm, m, s_pred);
        let t_en = self.text_encoder.forward(ids); // [512, T]
        let mut asr = vec![0.0f32; 512 * m];
        for (n, &tok) in src_tokens.iter().enumerate() {
            for c in 0..512 {
                asr[c * m + n] = t_en[c * t + tok];
            }
        }
        let audio = self
            .decoder
            .forward(&asr, m, &f0_curve, &n_curve, s_dec, noise_seed);
        Ok((audio, pred_dur))
    }
}

/// Embedded common-English word -> Kokoro IPA lexicon (`word\tphonemes` lines).
const LEXICON_TSV: &str = r#"
a	A
able	ˈAbᵊl
about	əbˈWt
above	əbˈʌv
accept	əksˈɛpt
according	əkˈɔɹdɪŋ
account	əkˈWnt
across	əkɹˈɔs
act	ˈækt
action	ˈækʃən
actually	ˈækʧəwəli
add	ˈæd
address	ədɹˈɛs
administration	ədmˌɪnəstɹˈAʃən
admit	ədmˈɪt
adult	ədˈʌlt
affect	ˈæfˌɛkt
after	ˈæftəɹ
afternoon	ˌæftəɹnˈun
again	əɡˈɛn
against	əɡˈɛnst
age	ˈAʤ
agency	ˈAʤənsi
agent	ˈAʤᵊnt
ago	əɡˈO
agree	əɡɹˈi
agreement	əɡɹˈimᵊnt
ahead	əhˈɛd
air	ˈɛɹ
alarm	əlˈɑɹm
all	ˈɔl
allow	əlˈW
almost	ˈɔlmOst
alone	əlˈOn
along	əlˈɔŋ
already	ˌɔlɹˈɛdi
also	ˈɔlsO
although	ɔlðˈO
always	ˈɔlwˌAz
am	æm
amazing	əmˈAzɪŋ
among	əmˈʌŋ
amount	əmˈWnt
analysis	ənˈæləsɪs
and	ænd
angry	ˈæŋɡɹi
animal	ˈænəmᵊl
another	ənˈʌðəɹ
answer	ˈænsəɹ
any	ˈɛni
anyone	ˈɛniwˌʌn
anything	ˈɛniθˌɪŋ
anywhere	ˈɛniwˌɛɹ
appear	əpˈɪɹ
apple	ˈæpᵊl
apply	əplˈI
approach	əpɹˈOʧ
april	ˈApɹəl
are	ɑɹ
area	ˈɛɹiə
aren't	ˌɑɹnt
argue	ˈɑɹɡju
arm	ˈɑɹm
around	əɹˈWnd
arrive	əɹˈIv
art	ˈɑɹt
article	ˈɑɹɾəkᵊl
as	æz
ask	ˈæsk
assume	əsˈum
at	æt
attack	ətˈæk
attention	ətˈɛnʧən
attorney	ətˈɜɹni
audience	ˈɔdiəns
audio	ˈɔdiO
august	ɔɡˈʌst
author	ˈɔθəɹ
available	əvˈAləbᵊl
avoid	əvˈYd
away	əwˈA
awesome	ˈɔsəm
baby	bˈAbi
back	bˈæk
backward	bˈækwəɹd
bad	bˈæd
bag	bˈæɡ
ball	bˈɔl
banana	bənˈænə
bank	bˈæŋk
bar	bˈɑɹ
base	bˈAs
bathroom	bˈæθɹˌum
be	bi
beat	bˈit
beautiful	bjˈuɾəfəl
because	bəkˈʌz
become	bəkˈʌm
bed	bˈɛd
bedroom	bˈɛdɹˌum
been	bɪn
before	bəfˈɔɹ
begin	bəɡˈɪn
behavior	bəhˈAvjəɹ
behind	bəhˈInd
being	bˈiɪŋ
believe	bəlˈiv
benefit	bˈɛnəfɪt
best	bˈɛst
better	bˈɛɾəɹ
between	bətwˈin
beyond	bijˈɑnd
big	bˈɪɡ
bill	bˈɪl
billion	bˈɪljən
bit	bˈɪt
black	blˈæk
blood	blˈʌd
blue	blˈu
board	bˈɔɹd
body	bˈɑdi
book	bˈʊk
born	bˈɔɹn
both	bˈOθ
box	bˈɑks
boy	bˈY
bread	bɹˈɛd
break	bɹˈAk
breakfast	bɹˈɛkfəst
bring	bɹˈɪŋ
brother	bɹˈʌðəɹ
brown	bɹˈWn
budget	bˈʌʤət
build	bˈɪld
building	bˈɪldɪŋ
business	bˈɪznəs
but	bˌʌt
buy	bˈI
by	bI
bye	bˈI
call	kˈɔl
camera	kˈæməɹə
campaign	kæmpˈAn
can	kæn
can't	kˈænt
cancer	kˈænsəɹ
candidate	kˈændədˌAt
capital	kˈæpəɾᵊl
car	kˈɑɹ
card	kˈɑɹd
care	kˈɛɹ
career	kəɹˈɪɹ
carry	kˈɛɹi
case	kˈAs
catch	kˈɛʧ
cause	kˈɔz
cell	sˈɛl
center	sˈɛntəɹ
central	sˈɛntɹəl
century	sˈɛnʧəɹi
certain	sˈɜɹʔn
certainly	sˈɜɹʔnli
chair	ʧˈɛɹ
challenge	ʧˈælənʤ
chance	ʧˈæns
change	ʧˈAnʤ
character	kˈɛɹəktəɹ
charge	ʧˈɑɹʤ
check	ʧˈɛk
child	ʧˈIld
children	ʧˈɪldɹᵊn
choice	ʧˈYs
choose	ʧˈuz
church	ʧˈɜɹʧ
citizen	sˈɪɾəzᵊn
city	sˈɪɾi
civil	sˈɪvəl
claim	klˈAm
class	klˈæs
clear	klˈɪɹ
clearly	klˈɪɹli
clock	klˈɑk
close	klˈOs
cloudy	klˈWdi
coach	kˈOʧ
coffee	kˈɔfi
cold	kˈOld
collection	kəlˈɛkʃən
college	kˈɑlɪʤ
color	kˈʌləɹ
colors	kˈʌləɹz
come	kˈʌm
commercial	kəmˈɜɹʃəl
common	kˈɑmən
community	kəmjˈunəɾi
company	kˈʌmpᵊni
compare	kəmpˈɛɹ
computer	kəmpjˈuɾəɹ
concern	kənsˈɜɹn
condition	kəndˈɪʃən
conference	kˈɑnfəɹəns
congress	kˈɑŋɡɹəs
consider	kənsˈɪdəɹ
contain	kəntˈAn
continue	kəntˈɪnju
control	kəntɹˈOl
cool	kˈul
cost	kˈɔst
could	kʊd
couldn't	kˌʊdᵊnt
country	kˈʌntɹi
couple	kˈʌpᵊl
course	kˈɔɹs
court	kˈɔɹt
cover	kˈʌvəɹ
create	kɹiˈAt
crime	kɹˈIm
cultural	kˈʌlʧəɹəl
culture	kˈʌlʧəɹ
cup	kˈʌp
current	kˈɜɹənt
customer	kˈʌstəməɹ
cut	kˈʌt
dad	dˈæd
dark	dˈɑɹk
data	dˈAɾə
daughter	dˈɔɾəɹ
day	dˈA
days	dˈAz
dead	dˈɛd
deal	dˈil
death	dˈɛθ
debate	dəbˈAt
decade	dˈɛkˌAd
december	disˈɛmbəɹ
decide	dəsˈId
decision	dəsˈɪʒᵊn
deep	dˈip
defense	dəfˈɛns
degree	dəɡɹˈi
delete	dəlˈit
describe	dəskɹˈIb
design	dəzˈIn
despite	dəspˈIt
detail	dətˈAl
determine	dətˈɜɹmən
develop	dəvˈɛləp
development	dəvˈɛləpmənt
device	dəvˈIs
did	dˈɪd
didn't	dˈɪdᵊnt
die	dˈI
difference	dˈɪfəɹəns
different	dˈɪfəɹənt
difficult	dˈɪfəkəlt
dinner	dˈɪnəɹ
direction	dəɹˈɛkʃən
director	dəɹˈɛktəɹ
discover	dəskˈʌvəɹ
discuss	dəskˈʌs
discussion	dəskˈʌʃən
disease	dəzˈiz
do	dˈu
doctor	dˈɑktəɹ
does	dˈʌz
doesn't	dˈʌzᵊnt
dog	dˈɔɡ
don't	dˈOnt
done	dˈʌn
door	dˈɔɹ
down	dˌWn
draw	dɹˈɔ
dream	dɹˈim
drink	dɹˈɪŋk
drive	dɹˈIv
drop	dɹˈɑp
drug	dɹˈʌɡ
during	dˈʊɹɪŋ
each	ˈiʧ
early	ˈɜɹli
east	ˈist
easy	ˈizi
eat	ˈit
economic	ˌɛkənˈɑmɪk
economy	ikˈɑnəmi
edge	ˈɛʤ
education	ˌɛʤəkˈAʃən
effect	əfˈɛkt
effort	ˈɛfəɹt
eight	ˈAt
eighteen	ˌAtˈin
eighty	ˈAɾi
either	ˈiðəɹ
election	əlˈɛkʃən
eleven	əlˈɛvᵊn
else	ˈɛls
email	ˈimˌAl
employee	ˌɛmplˌYˈi
end	ˈɛnd
energy	ˈɛnəɹʤi
enjoy	ɪnʤˈY
enough	ɪnˈʌf
enter	ˈɛntəɹ
entire	əntˈIəɹ
environment	ənvˈIɹənmᵊnt
especially	əspˈɛʃəli
establish	əstˈæblɪʃ
even	ˈivən
evening	ˈivnɪŋ
event	əvˈɛnt
ever	ˈɛvəɹ
every	ˈɛvəɹi
everybody	ˈɛvɹibədi
everyone	ˈɛvɹiwən
everything	ˈɛvəɹiθˌɪŋ
everywhere	ˈɛvɹiwˌɛɹ
evidence	ˈɛvədᵊns
exactly	ɪɡzˈæktli
example	ɪɡzˈæmpəl
excited	ɪksˈIɾᵻd
excuse	ɪkskjˈuz
executive	ɪɡzˈɛkjəɾɪv
exist	ɪɡzˈɪst
expect	ɪkspˈɛkt
experience	ɪkspˈɪɹiəns
expert	ˈɛkspˌɜɹt
explain	ɪksplˈAn
eye	ˈI
face	fˈAs
fact	fˈækt
factor	fˈæktəɹ
fail	fˈAl
fall	fˈɔl
family	fˈæmᵊli
far	fˈɑɹ
fast	fˈæst
faster	fˈæstəɹ
father	fˈɑðəɹ
fear	fˈɪɹ
february	fˈɛbjəwˌɛɹi
federal	fˈɛdəɹəl
feel	fˈil
feeling	fˈilɪŋ
few	fjˈu
field	fˈild
fifteen	fˌɪftˈin
fifty	fˈɪfti
fight	fˈIt
figure	fˈɪɡjəɹ
fill	fˈɪl
film	fˈɪlm
final	fˈInᵊl
finally	fˈInᵊli
financial	fənˈænʃᵊl
find	fˈInd
fine	fˈIn
finger	fˈɪŋɡəɹ
finish	fˈɪnəʃ
fire	fˈIəɹ
firm	fˈɜɹm
first	fˈɜɹst
fish	fˈɪʃ
five	fˈIv
floor	flˈɔɹ
fly	flˈI
focus	fˈOkəs
follow	fˈɑlO
food	fˈud
foot	fˈʊt
for	fɔɹ
force	fˈɔɹs
foreign	fˈɔɹən
forget	fəɹɡˈɛt
form	fˈɔɹm
former	fˈɔɹməɹ
forty	fˈɔɹɾi
forward	fˈɔɹwəɹd
four	fˈɔɹ
fourteen	fˌɔɹtˈin
free	fɹˈi
friday	fɹˈIdˌA
friend	fɹˈɛnd
friends	fɹˈɛndz
from	fɹʌm
front	fɹˈʌnt
full	fˈʊl
fund	fˈʌnd
future	fjˈuʧəɹ
game	ɡˈAm
garden	ɡˈɑɹdən
gas	ɡˈæs
general	ʤˈɛnəɹəl
generation	ʤˌɛnəɹˈAʃən
get	ɡɛt
girl	ɡˈɜɹl
give	ɡˈɪv
glass	ɡlˈæs
go	ɡˌO
goal	ɡˈOl
good	ɡˈʊd
goodbye	ɡˌʊdbˈI
government	ɡˈʌvəɹnmənt
gray	ɡɹˈA
great	ɡɹˈAt
green	ɡɹˈin
ground	ɡɹˈWnd
group	ɡɹˈup
grow	ɡɹˈO
growth	ɡɹˈOθ
guess	ɡˈɛs
gun	ɡˈʌn
guy	ɡˈI
had	hæd
hair	hˈɛɹ
half	hˈæf
hand	hˈænd
hang	hˈæŋ
happen	hˈæpən
happy	hˈæpi
hard	hˈɑɹd
has	hæz
have	hæv
he	hi
he's	hiz
head	hˈɛd
health	hˈɛlθ
hear	hˈɪɹ
heart	hˈɑɹt
heat	hˈit
heavy	hˈɛvi
hello	həlˈO
help	hˈɛlp
her	hɜɹ
here	hˈɪɹ
hers	hɜɹz
herself	həɹsˈɛlf
hey	hˈA
hi	hˈI
high	hˈI
him	hˌɪm
himself	hɪmsˈɛlf
his	hɪz
history	hˈɪstəɹi
hit	hˈɪt
hold	hˈOld
home	hˈOm
hope	hˈOp
hospital	hˈɑspˌɪɾᵊl
hot	hˈɑt
hotel	hOtˈɛl
hour	ˈWəɹ
hours	ˈWəɹz
house	hˈWs
how	hˌW
however	hWˈɛvəɹ
huge	hjˈuʤ
human	hjˈumən
hundred	hˈʌndɹəd
hungry	hˈʌŋɡɹi
husband	hˈʌzbᵊnd
i	ˈI
idea	Idˈiə
identify	IdˈɛntəfˌI
if	ɪf
image	ˈɪmɪʤ
imagine	ɪmˈæʤən
impact	ˈɪmpˌækt
important	ɪmpˈɔɹtᵊnt
improve	ɪmpɹˈuv
in	ɪn
include	ɪnklˈud
including	ɪnklˈudɪŋ
increase	ɪnkɹˈis
indeed	ɪndˈid
indicate	ˈɪndəkˌAt
individual	ˌɪndəvˈɪʤəwəl
industry	ˈɪndəstɹi
information	ˌɪnfəɹmˈAʃən
inside	ɪnsˈId
instead	ɪnstˈɛd
institution	ˌɪnstətˈuʃən
interest	ˈɪntɹəst
interesting	ˈɪntɹəstɪŋ
international	ˌɪntəɹnˈæʃᵊnəl
internet	ˈɪntəɹnˌɛt
interview	ˈɪntəɹvjˌu
into	ˈɪntu
investment	ɪnvˈɛstmᵊnt
involve	ɪnvˈɑlv
is	ɪz
isn't	ˈɪzᵊnt
issue	ˈɪʃu
it	ɪt
it's	ɪts
item	ˈIɾəm
its	ɪts
itself	ɪtsˈɛlf
january	ʤˈænjəwˌɛɹi
job	ʤˈɑb
join	ʤˈYn
july	ʤəlˈI
jump	ʤˈʌmp
jumps	ʤˈʌmps
june	ʤˈun
just	ʤˈʌst
keep	kˈip
key	kˈi
keyboard	kˈibˌɔɹd
kid	kˈɪd
kill	kˈɪl
kind	kˈInd
kitchen	kˈɪʧᵊn
know	nˈO
knowledge	nˈɑləʤ
lamp	lˈæmp
land	lˈænd
language	lˈæŋɡwɪʤ
large	lˈɑɹʤ
last	lˈæst
late	lˈAt
later	lˈAɾəɹ
laugh	lˈæf
law	lˈɔ
lawyer	lˈYəɹ
lay	lˈA
lead	lˈid
learn	lˈɜɹn
least	lˈist
leave	lˈiv
left	lˈɛft
leg	lˈɛɡ
legal	lˈiɡəl
less	lˈɛs
let	lˈɛt
let's	lˈɛts
letter	lˈɛɾəɹ
level	lˈɛvᵊl
lie	lˈI
life	lˈIf
light	lˈIt
lights	lˈIts
like	lˈIk
likely	lˈIkli
line	lˈIn
list	lˈɪst
listen	lˈɪsᵊn
little	lˈɪɾᵊl
live	lˈIv
local	lˈOkəl
long	lˈɔŋ
look	lˈʊk
lose	lˈuz
loss	lˈɔs
lot	lˈɑt
louder	lˈWdəɹ
love	lˈʌv
low	lˈO
lunch	lˈʌnʧ
machine	məʃˈin
magazine	mˈæɡəzˌin
main	mˈAn
maintain	mAntˈAn
major	mˈAʤəɹ
make	mˌAk
man	mˈæn
manage	mˈænɪʤ
management	mˈænɪʤmənt
manager	mˈænɪʤəɹ
many	mˈɛni
march	mˈɑɹʧ
market	mˈɑɹkət
marriage	mˈɛɹɪʤ
material	mətˈɪɹiəl
matter	mˈæɾəɹ
may	mˈA
maybe	mˈAbi
me	mˌi
mean	mˈin
measure	mˈɛʒəɹ
media	mˈidiə
medical	mˈɛdəkᵊl
meet	mˈit
meeting	mˈiɾɪŋ
member	mˈɛmbəɹ
memory	mˈɛməɹi
mention	mˈɛnʧᵊn
message	mˈɛsɪʤ
method	mˈɛθəd
microphone	mˈIkɹəfˌOn
middle	mˈɪdᵊl
might	mˌIt
military	mˈɪlətˌɛɹi
milk	mˈɪlk
million	mˈɪljᵊn
mind	mˈInd
mine	mˈIn
minute	mˈɪnət
miss	mˈɪs
mission	mˈɪʃən
model	mˈɑdᵊl
modern	mˈɑdəɹn
mom	mˈɑm
moment	mˈOmᵊnt
monday	mˈʌndˌA
money	mˈʌni
month	mˈʌnθ
months	mˈʌnθs
more	mˈɔɹ
morning	mˈɔɹnɪŋ
most	mˈOst
mother	mˈʌðəɹ
mouse	mˈWs
mouth	mˈWθ
move	mˈuv
movement	mˈuvmᵊnt
movie	mˈuvi
much	mˈʌʧ
music	mjˈuzɪk
must	mˈʌst
my	mI
myself	mIsˈɛlf
name	nˈAm
nation	nˈAʃən
national	nˈæʃənᵊl
natural	nˈæʧəɹᵊl
nature	nˈAʧəɹ
near	nˌɪɹ
nearly	nˈɪɹli
necessary	nˈɛsəsˌɛɹi
need	nˈid
network	nˈɛtwˌɜɹk
neural	nˈʊɹᵊl
never	nˈɛvəɹ
new	nˈu
news	nˈuz
newspaper	nˈuzpˌApəɹ
next	nˈɛkst
nice	nˈIs
night	nˈIt
nine	nˈIn
nineteen	nˌIntˈin
ninety	nˈIndi
no	nˈO
none	nˈʌn
nor	nˈɔɹ
north	nˈɔɹθ
not	nˌɑt
note	nˈOt
nothing	nˈʌθɪŋ
notice	nˈOɾəs
november	nOvˈɛmbəɹ
now	nˈW
nowhere	nˈOhwˌɛɹ
number	nˈʌmbəɹ
occur	əkˈɜɹ
october	ɑktˈObəɹ
of	ʌv
off	ˈɔf
offer	ˈɔfəɹ
office	ˈɔfəs
officer	ˈɔfəsəɹ
official	əfˈɪʃᵊl
often	ˈɔfᵊn
oil	ˈYl
ok	ˌOkˈA
okay	ˌOkˈA
old	ˈOld
on	ˌɔn
once	wˈʌns
one	wˈʌn
only	ˈOnli
onto	ˈɑntˌu
open	ˈOpᵊn
operation	ˌɑpəɹˈAʃən
opportunity	ˌɑpəɹtˈunəɾi
option	ˈɑpʃən
or	ɔɹ
orange	ˈɔɹᵊnʤ
order	ˈɔɹdəɹ
organization	ˌɔɹɡənəzˈAʃən
other	ˈʌðəɹ
others	ˈʌðəɹz
our	ˌWəɹ
ours	ˈWəɹz
ourselves	Wɹsˈɛlvz
out	ˈWt
outside	ˌWtsˈId
over	ˈOvəɹ
own	ˈOn
owner	ˈOnəɹ
page	pˈAʤ
pain	pˈAn
painting	pˈAntɪŋ
paper	pˈApəɹ
pardon	pˈɑɹdᵊn
parent	pˈɛɹᵊnt
part	pˈɑɹt
participant	pɑɹtˈɪsəpᵊnt
particular	pəɹtˈɪkjələɹ
particularly	pəɹtˈɪkjələɹli
partner	pˈɑɹtnəɹ
party	pˈɑɹɾi
pass	pˈæs
past	pˈæst
patient	pˈAʃənt
pattern	pˈæɾəɹn
pause	pˈɔz
pay	pˈA
peace	pˈis
people	pˈipᵊl
per	pɜɹ
perform	pəɹfˈɔɹm
performance	pəɹfˈɔɹməns
perhaps	pəɹhˈæps
period	pˈɪɹiəd
person	pˈɜɹsᵊn
personal	pˈɜɹsᵊnəl
phone	fˈOn
phoneme	fˈOnˌim
physical	fˈɪzəkᵊl
pick	pˈɪk
picture	pˈɪkʧəɹ
piece	pˈis
pink	pˈɪŋk
place	plˈAs
plan	plˈæn
plant	plˈænt
play	plˈA
player	plˈAəɹ
please	plˈiz
point	pˈYnt
police	pəlˈis
policy	pˈɑləsi
political	pəlˈɪɾəkᵊl
politics	pˈɑlətˌɪks
poor	pˈʊɹ
popular	pˈɑpjələɹ
population	pˌɑpjəlˈAʃən
position	pəzˈɪʃən
positive	pˈɑzəɾɪv
possible	pˈɑsəbᵊl
power	pˈWəɹ
practice	pɹˈæktəs
prepare	pɹipˈɛɹ
present	pɹˈɛzᵊnt
president	pɹˈɛzədˌɛnt
pressure	pɹˈɛʃəɹ
pretty	pɹˈɪɾi
prevent	pɹivˈɛnt
previous	pɹˈiviəs
price	pɹˈIs
private	pɹˈIvət
probably	pɹˈɑbəbli
problem	pɹˈɑbləm
process	pɹˈɑsˌɛs
produce	pɹədˈus
product	pɹˈɑdˌʌkt
production	pɹədˈʌkʃən
professional	pɹəfˈɛʃᵊnəl
professor	pɹəfˈɛsəɹ
program	pɹˈOɡɹˌæm
project	pɹˈɑʤˌɛkt
property	pɹˈɑpəɹɾi
protect	pɹətˈɛkt
prove	pɹˈuv
provide	pɹəvˈId
public	pˈʌblɪk
pull	pˈʊl
purple	pˈɜɹpᵊl
purpose	pˈɜɹpəs
push	pˈʊʃ
put	pˌʊt
python	pˈIθˌɑn
quality	kwˈɑləɾi
question	kwˈɛsʧᵊn
quickly	kwˈɪkli
quieter	kwˈIəɾəɹ
quite	kwˈIt
race	ɹˈAs
radio	ɹˈAdiO
rain	ɹˈAn
raise	ɹˈAz
range	ɹˈAnʤ
rate	ɹˈAt
rather	ɹˈæðəɹ
reach	ɹˈiʧ
read	ɹˈid
ready	ɹˈɛdi
real	ɹˈiᵊl
reality	ɹiˈæləɾi
realize	ɹˈiəlˌIz
really	ɹˈiᵊli
reason	ɹˈizᵊn
receive	ɹəsˈiv
recent	ɹˈisᵊnt
recently	ɹˈisᵊntli
recognize	ɹˈɛkəɡnˌIz
record	ɹˈɛkəɹd
red	ɹˈɛd
reduce	ɹədˈus
reflect	ɹəflˈɛkt
region	ɹˈiʤᵊn
relate	ɹəlˈAt
relationship	ɹəlˈAʃənʃˌɪp
religious	ɹəlˈɪʤəs
remain	ɹəmˈAn
remember	ɹəmˈɛmbəɹ
remove	ɹəmˈuv
report	ɹəpˈɔɹt
represent	ɹˌɛpɹəzˈɛnt
republican	ɹəpˈʌbləkᵊn
require	ɹəkwˈIəɹ
research	ɹˈisˌɜɹʧ
resource	ɹˈisˌɔɹs
respond	ɹəspˈɑnd
response	ɹəspˈɑns
responsibility	ɹəspˌɑnsəbˈɪləɾi
rest	ɹˈɛst
result	ɹəzˈʌlt
resume	ɹəzˈum
return	ɹətˈɜɹn
reveal	ɹəvˈil
rich	ɹˈɪʧ
right	ɹˈIt
rise	ɹˈIz
risk	ɹˈɪsk
road	ɹˈOd
rock	ɹˈɑk
role	ɹˈOl
room	ɹˈum
rule	ɹˈul
run	ɹˈʌn
rust	ɹˈʌst
sad	sˈæd
safe	sˈAf
same	sˈAm
saturday	sˈæɾəɹdˌA
save	sˈAv
say	sˈA
scene	sˈin
school	skˈul
science	sˈIəns
scientist	sˈIəntɪst
score	skˈɔɹ
screen	skɹˈin
sea	sˈi
season	sˈizᵊn
seat	sˈit
second	sˈɛkənd
seconds	sˈɛkəndz
section	sˈɛkʃən
security	səkjˈʊɹəɾi
see	sˈi
seek	sˈik
seem	sˈim
sell	sˈɛl
send	sˈɛnd
senior	sˈinjəɹ
sense	sˈɛns
sentence	sˈɛntᵊns
september	sɛptˈɛmbəɹ
series	sˈɪɹiz
serious	sˈɪɹiəs
serve	sˈɜɹv
service	sˈɜɹvəs
set	sˈɛt
seven	sˈɛvən
seventeen	sˌɛvəntˈin
seventy	sˈɛvənti
several	sˈɛvəɹəl
sex	sˈɛks
sexual	sˈɛkʃəwəl
shake	ʃˈAk
shall	ʃˌæl
share	ʃˈɛɹ
she	ʃi
she's	ʃiz
shoot	ʃˈut
short	ʃˈɔɹt
shot	ʃˈɑt
should	ʃˌʊd
shoulder	ʃˈOldəɹ
shouldn't	ʃˈʊdᵊnt
show	ʃˈO
side	sˈId
sign	sˈIn
significant	səɡnˈɪfəkᵊnt
similar	sˈɪmᵊləɹ
simple	sˈɪmpəl
simply	sˈɪmpli
since	sˈɪns
sing	sˈɪŋ
single	sˈɪŋɡᵊl
sister	sˈɪstəɹ
sit	sˈɪt
site	sˈIt
situation	sˌɪʧəwˈAʃən
six	sˈɪks
sixteen	sˌɪkstˈin
sixty	sˈɪksti
size	sˈIz
skill	skˈɪl
skin	skˈɪn
slow	slˈO
slower	slˈOəɹ
small	smˈɔl
smile	smˈIl
snow	snˈO
so	sˌO
social	sˈOʃᵊl
society	səsˈIəɾi
soldier	sˈOlʤəɹ
solution	səlˈuʃən
some	sˌʌm
somebody	sˈʌmbədi
someone	sˈʌmwˌʌn
something	sˈʌmθˌɪŋ
sometimes	sˈʌmtˌImz
somewhere	sˈʌmhwˌɛɹ
son	sˈʌn
song	sˈɔŋ
soon	sˈun
sorry	sˈɔɹi
sort	sˈɔɹt
sound	sˈWnd
source	sˈɔɹs
south	sˈWθ
southern	sˈʌðəɹn
space	spˈAs
speak	spˈik
speaker	spˈikəɹ
special	spˈɛʃᵊl
specific	spəsˈɪfɪk
speech	spˈiʧ
spend	spˈɛnd
sport	spˈɔɹt
spring	spɹˈɪŋ
staff	stˈæf
stage	stˈAʤ
stand	stˈænd
standard	stˈændəɹd
star	stˈɑɹ
start	stˈɑɹt
state	stˈAt
statement	stˈAtmənt
station	stˈAʃən
stay	stˈA
step	stˈɛp
still	stˈɪl
stock	stˈɑk
stop	stˈɑp
store	stˈɔɹ
storm	stˈɔɹm
story	stˈɔɹi
strategy	stɹˈæɾəʤi
street	stɹˈit
strong	stɹˈɔŋ
structure	stɹˈʌkʧəɹ
student	stˈudᵊnt
study	stˈʌdi
stuff	stˈʌf
style	stˈIl
subject	sˈʌbʤɛkt
success	səksˈɛs
successful	səksˈɛsfᵊl
such	sˈʌʧ
suddenly	sˈʌdᵊnli
suffer	sˈʌfəɹ
suggest	səɡʤˈɛst
summer	sˈʌməɹ
sun	sˈʌn
sunday	sˈʌndˌA
sunny	sˈʌni
support	səpˈɔɹt
sure	ʃˈʊɹ
surface	sˈɜɹfəs
switch	swˈɪʧ
synthesis	sˈɪnθəsɪs
system	sˈɪstəm
table	tˈAbᵊl
take	tˈAk
talk	tˈɔk
tall	tˈɔl
task	tˈæsk
tax	tˈæks
tea	tˈi
teach	tˈiʧ
teacher	tˈiʧəɹ
team	tˈim
technology	tɛknˈɑləʤi
television	tˈɛləvˌɪʒən
tell	tˈɛl
temperature	tˈɛmpɹəʧəɹ
ten	tˈɛn
tend	tˈɛnd
term	tˈɜɹm
terrible	tˈɛɹəbᵊl
test	tˈɛst
testing	tˈɛstɪŋ
text	tˈɛkst
than	ðən
thank	θˈæŋk
thanks	θˈæŋks
that	ðæt
the	ði
their	ðɛɹ
theirs	ðˈɛɹz
them	ðˌɛm
themselves	ðəmsˈɛlvz
then	ðˈɛn
theory	θˈɪɹi
there	ðɛɹ
these	ðiz
they	ðA
they're	ðɛɹ
they've	ðAv
thing	θˈɪŋ
think	θˈɪŋk
third	θˈɜɹd
thirsty	θˈɜɹsti
thirteen	θˌɜɹtˈin
thirty	θˈɜɹɾi
this	ðɪs
those	ðOz
though	ðˌO
thought	θˈɔt
thousand	θˈWzᵊnd
threat	θɹˈɛt
three	θɹˈi
through	θɹu
throughout	θɹuˈWt
throw	θɹˈO
thursday	θˈɜɹzdˌA
thus	ðˈʌs
time	tˈIm
timer	tˈIməɹ
tired	tˈIəɹd
to	tu
today	tədˈA
together	təɡˈɛðəɹ
tomorrow	təmˈɑɹO
tonight	tənˈIt
too	tˈu
top	tˈɑp
total	tˈOɾᵊl
tough	tˈʌf
toward	tˈɔɹd
town	tˈWn
trade	tɹˈAd
traditional	tɹədˈɪʃᵊnəl
training	tɹˈAnɪŋ
travel	tɹˈævᵊl
treat	tɹˈit
treatment	tɹˈitmənt
tree	tɹˈi
trial	tɹˈIᵊl
trip	tɹˈɪp
trouble	tɹˈʌbᵊl
true	tɹˈu
truth	tɹˈuθ
try	tɹˈI
tuesday	tˈuzdˌA
turn	tˈɜɹn
twelve	twˈɛlv
twenty	twˈɛnti
twice	twˈIs
two	tˈu
type	tˈIp
under	ˈʌndəɹ
understand	ˌʌndəɹstˈænd
unit	jˈunət
until	ˌʌntˈɪl
up	ˌʌp
update	ˈʌpdˌAt
upon	əpˈɑn
us	ˌʌs
use	jˈuz
usually	jˈuʒəwəli
value	vˈælju
various	vˈɛɹiəs
very	vˈɛɹi
victim	vˈɪktəm
view	vjˈu
violence	vˈIᵊləns
visit	vˈɪzət
voice	vˈYs
volume	vˈɑljˌum
vote	vˈOt
wait	wˈAt
walk	wˈɔk
wall	wˈɔl
want	wˈɑnt
war	wˈɔɹ
warm	wˈɔɹm
was	wʌz
wasn't	wˈʌzᵊnt
watch	wˈɑʧ
water	wˈɔɾəɹ
way	wˈA
we	wi
we're	wɪɹ
we've	wiv
wear	wˈɛɹ
weather	wˈɛðəɹ
website	wˈɛbsˌIt
wednesday	wˈɛnzdˌA
week	wˈik
weeks	wˈiks
weight	wˈAt
welcome	wˈɛlkəm
well	wˈɛl
were	wɜɹ
weren't	wˌɜɹnt
west	wˈɛst
western	wˈɛstəɹn
what	wˌʌt
whatever	wəɾˈɛvəɹ
when	wˌɛn
where	wˌɛɹ
whether	wˈɛðəɹ
which	wˌɪʧ
while	wˌIl
white	wˈIt
who	hˌu
whole	hˈOl
whom	hˈum
whose	hˌuz
why	wˌI
wide	wˈId
wife	wˈIf
will	wɪl
win	wˈɪn
wind	wˈɪnd
window	wˈɪndO
wish	wˈɪʃ
with	wɪð
within	wɪðˈɪn
without	wɪðˈWt
woman	wˈʊmən
won't	wOnt
wonder	wˈʌndəɹ
wonderful	wˈʌndəɹfᵊl
word	wˈɜɹd
work	wˈɜɹk
worker	wˈɜɹkəɹ
world	wˈɜɹld
worry	wˈɜɹi
would	wʊd
wouldn't	wˈʊdᵊnt
write	ɹˈIt
writer	ɹˈIɾəɹ
wrong	ɹˈɔŋ
yard	jˈɑɹd
yeah	jˈɛə
year	jˈɪɹ
years	jˈɪɹz
yellow	jˈɛlO
yes	jˈɛs
yesterday	jˈɛstəɹdˌA
yet	jˈɛt
you	ju
you'll	jul
you're	jʊɹ
you've	juv
young	jˈʌŋ
your	jʊɹ
yours	jˈɔɹz
yourself	jəɹsˈɛlf
zero	zˈɪɹO
"#;

/// Compact English grapheme-to-phoneme converter for Kokoro IPA.
struct EnglishG2p;

impl EnglishG2p {
    /// Lazily parsed word-to-phoneme table from the embedded lexicon.
    ///
    /// ..
    fn lexicon() -> &'static HashMap<&'static str, &'static str> {
        static LEX: OnceLock<HashMap<&'static str, &'static str>> = OnceLock::new();
        LEX.get_or_init(|| {
            let mut m = HashMap::new();
            for line in LEXICON_TSV.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }
                if let Some((w, p)) = line.split_once('\t') {
                    m.insert(w, p);
                }
            }
            m
        })
    }

    /// Convert plain English text into a Kokoro-compatible IPA phoneme string.
    ///
    /// ..
    fn phonemize(text: &str) -> String {
        let lex = Self::lexicon();
        let mut out: Vec<String> = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        let mut i = 0usize;
        let mut pending_open = String::new();
        while i < chars.len() {
            let ch = chars[i];
            let ch_norm = match ch {
                '\u{2018}' | '\u{2019}' => '\'',
                '\u{2013}' | '\u{2014}' => '—',
                c => c,
            };
            if ch_norm.is_ascii_alphabetic() || ch_norm == '\'' {
                let mut word = String::new();
                while i < chars.len() {
                    let c = chars[i];
                    let c = match c {
                        '\u{2018}' | '\u{2019}' => '\'',
                        other => other,
                    };
                    if c.is_ascii_alphabetic() || c == '\'' {
                        word.push(c.to_ascii_lowercase());
                        i += 1;
                    } else {
                        break;
                    }
                }
                let mut ps = Self::word(&word, lex, &chars, i);
                if !pending_open.is_empty() {
                    ps = format!("{}{}", pending_open, ps);
                    pending_open.clear();
                }
                if !ps.is_empty() {
                    out.push(ps);
                }
                continue;
            }
            if ch_norm.is_ascii_digit() {
                let name = Self::digit_word(ch_norm);
                out.push(Self::word(name, lex, &chars, i + 1));
                i += 1;
                continue;
            }
            if ch_norm.is_ascii_whitespace() {
                i += 1;
                continue;
            }
            match ch_norm {
                '(' | '[' => {
                    pending_open.push('(');
                    i += 1;
                }
                ')' | ']' => {
                    if let Some(last) = out.last_mut() {
                        last.push(')');
                    }
                    i += 1;
                }
                '"' => {
                    if let Some(last) = out.last_mut() {
                        last.push('"');
                    } else {
                        pending_open.push('"');
                    }
                    i += 1;
                }
                '“' => {
                    pending_open.push('“');
                    i += 1;
                }
                '”' => {
                    if let Some(last) = out.last_mut() {
                        last.push('”');
                    }
                    i += 1;
                }
                '.' | ',' | '!' | '?' | ';' | ':' | '—' | '…' => {
                    if let Some(last) = out.last_mut() {
                        last.push(ch_norm);
                    } else {
                        out.push(ch_norm.to_string());
                    }
                    i += 1;
                }
                '-' => {
                    // Hyphen separates compounds; treat as word boundary.
                    i += 1;
                }
                _ => {
                    i += 1;
                }
            }
        }
        out.join(" ")
    }

    /// Map a single ASCII digit to its English word.
    ///
    /// ..
    fn digit_word(d: char) -> &'static str {
        match d {
            '0' => "zero",
            '1' => "one",
            '2' => "two",
            '3' => "three",
            '4' => "four",
            '5' => "five",
            '6' => "six",
            '7' => "seven",
            '8' => "eight",
            '9' => "nine",
            _ => "",
        }
    }

    /// Look up or rule-phonemize one lowercased word.
    ///
    /// ..
    fn word(word: &str, lex: &HashMap<&'static str, &'static str>, chars: &[char], next_i: usize) -> String {
        if word.is_empty() {
            return String::new();
        }
        if word == "a" {
            return "ɐ".to_string();
        }
        if word == "i" {
            return "ˌI".to_string();
        }
        if word == "the" {
            let mut j = next_i;
            while j < chars.len() && !chars[j].is_ascii_alphabetic() {
                j += 1;
            }
            let mut vowel = false;
            if j < chars.len() {
                let c = chars[j].to_ascii_lowercase();
                vowel = matches!(c, 'a' | 'e' | 'i' | 'o' | 'u');
            }
            return if vowel { "ði".to_string() } else { "ðə".to_string() };
        }
        if word == "to" {
            let mut j = next_i;
            while j < chars.len() && !chars[j].is_ascii_alphabetic() {
                j += 1;
            }
            let mut vowel = false;
            if j < chars.len() {
                let c = chars[j].to_ascii_lowercase();
                vowel = matches!(c, 'a' | 'e' | 'i' | 'o' | 'u');
            }
            return if vowel { "tʊ".to_string() } else { "tə".to_string() };
        }
        if let Some(p) = lex.get(word) {
            return (*p).to_string();
        }
        // Simple contraction fallback: try stripping apostrophe or common clitics.
        if let Some(base) = word.strip_suffix("'s") {
            let mut b = Self::rules(base);
            b.push_str(if base.ends_with('s')
                || base.ends_with("sh")
                || base.ends_with("ch")
                || base.ends_with('x')
                || base.ends_with('z')
            {
                "ɪz"
            } else {
                "z"
            });
            return b;
        }
        if let Some(base) = word.strip_suffix("n't") {
            let mut b = Self::rules(base);
            b.push_str("ənt");
            return b;
        }
        if word.contains('\'') {
            let cleaned: String = word.chars().filter(|&c| c != '\'').collect();
            if let Some(p) = lex.get(cleaned.as_str()) {
                return (*p).to_string();
            }
            return Self::rules(&cleaned);
        }
        Self::rules(word)
    }

    /// Heuristic letter-to-sound fallback for words outside the lexicon.
    ///
    /// ..
    fn rules(word: &str) -> String {
        let b = word.as_bytes();
        let n = b.len();
        let mut out = String::new();
        let mut i = 0usize;
        let mut stressed = false;
        while i < n {
            let c = b[i] as char;
            // Multi-letter consonant patterns.
            let rest = &word[i..];
            if rest.starts_with("tion") {
                out.push_str("ʃən");
                i += 4;
                continue;
            }
            if rest.starts_with("sion") {
                out.push_str("ʒən");
                i += 4;
                continue;
            }
            if rest.starts_with("tch") {
                out.push_str("ʧ");
                i += 3;
                continue;
            }
            if rest.starts_with("dge") {
                out.push_str("ʤ");
                i += 3;
                continue;
            }
            if rest.starts_with("igh") {
                if !stressed {
                    out.push('ˈ');
                    stressed = true;
                }
                out.push('I');
                i += 3;
                continue;
            }
            if rest.starts_with("eigh") {
                if !stressed {
                    out.push('ˈ');
                    stressed = true;
                }
                out.push('A');
                i += 4;
                continue;
            }
            if rest.starts_with("ough") || rest.starts_with("augh") {
                out.push('ɔ');
                i += 4;
                continue;
            }
            if rest.starts_with("sh") {
                out.push('ʃ');
                i += 2;
                continue;
            }
            if rest.starts_with("ch") {
                out.push('ʧ');
                i += 2;
                continue;
            }
            if rest.starts_with("th") {
                out.push('θ');
                i += 2;
                continue;
            }
            if rest.starts_with("ph") {
                out.push('f');
                i += 2;
                continue;
            }
            if rest.starts_with("wh") {
                out.push('w');
                i += 2;
                continue;
            }
            if rest.starts_with("ck") {
                out.push('k');
                i += 2;
                continue;
            }
            if rest.starts_with("ng") {
                out.push('ŋ');
                i += 2;
                continue;
            }
            if rest.starts_with("qu") {
                out.push_str("kw");
                i += 2;
                continue;
            }
            if rest.starts_with("kn") && i == 0 {
                out.push('n');
                i += 2;
                continue;
            }
            if rest.starts_with("wr") && i == 0 {
                out.push('ɹ');
                i += 2;
                continue;
            }
            if rest.starts_with("gh") {
                // silent in most words; keep f for -gh borrowings
                if i == 0 {
                    out.push_str("ɡh");
                }
                i += 2;
                continue;
            }
            // Vowel clusters and single vowels.
            if matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y') {
                // y at word start before a vowel acts as consonant /j/.
                if c == 'y' && i == 0 && i + 1 < n && Self::is_vowel(b[i + 1] as char) {
                    out.push('j');
                    i += 1;
                    continue;
                }
                if c == 'y' && i + 1 < n && Self::is_vowel(b[i + 1] as char) && i > 0 {
                    // "yes"/"beyond" handled at start; elsewhere y + vowel usually /j/
                    out.push('j');
                    i += 1;
                    continue;
                }
                let (ph, adv) = Self::vowel_cluster(word, i);
                if Self::is_vowel(ph.chars().next().unwrap_or('a')) && !stressed && adv > 0 {
                    // stress first vowel of the word
                }
                if !stressed && !ph.is_empty() {
                    // Insert primary stress if the output symbol is a vowel.
                    if let Some(first) = ph.chars().next() {
                        if Self::is_ipa_vowel(first) {
                            out.push('ˈ');
                            stressed = true;
                        }
                    }
                }
                out.push_str(&ph);
                i += adv.max(1);
                continue;
            }
            // Single consonants.
            let next = if i + 1 < n { b[i + 1] as char } else { ' ' };
            match c {
                'c' => out.push(if matches!(next, 'e' | 'i' | 'y') { 's' } else { 'k' }),
                'g' => out.push(if matches!(next, 'e' | 'i' | 'y') { 'ʤ' } else { 'ɡ' }),
                'q' => out.push('k'),
                'r' => out.push('ɹ'),
                'x' => out.push_str("ks"),
                'j' => out.push('ʤ'),
                's' => {
                    let prev = if i > 0 { b[i - 1] as char } else { ' ' };
                    if i == n - 1 && Self::is_voiced(prev) && n > 3 {
                        out.push('z');
                    } else {
                        out.push('s');
                    }
                }
                'b' | 'd' | 'f' | 'h' | 'k' | 'l' | 'm' | 'n' | 'p' | 't' | 'v' | 'w' | 'z' => {
                    out.push(c);
                }
                _ => {}
            }
            i += 1;
        }
        if !stressed && !out.is_empty() {
            // No vowel found; leave as is.
        }
        out
    }

    /// Whether a character is an ASCII vowel letter (including `y`).
    ///
    /// ..
    fn is_vowel(c: char) -> bool {
        matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y')
    }

    /// Whether a character is a voiced consonant/vowel for plural `s` voicing.
    ///
    /// ..
    fn is_voiced(c: char) -> bool {
        matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'b' | 'd' | 'g' | 'l' | 'm' | 'n' | 'r' | 'v' | 'w' | 'y' | 'z')
    }

    /// Whether an IPA character belongs to the vowel set.
    ///
    /// ..
    fn is_ipa_vowel(c: char) -> bool {
        matches!(
            c,
            'a' | 'e' | 'i' | 'o' | 'u' | 'A' | 'I' | 'O' | 'W' | 'Y' | 'æ' | 'ɑ' | 'ɔ' | 'ə'
                | 'ɛ' | 'ɜ' | 'ɪ' | 'ʊ' | 'ʌ' | 'ᵻ' | 'ᵊ'
        )
    }

    /// Determine a vowel-cluster pronunciation and consumed length.
    ///
    /// ..
    fn vowel_cluster(word: &str, i: usize) -> (String, usize) {
        let b = word.as_bytes();
        let n = b.len();
        let rest = &word[i..];
        let next = |j: usize| -> Option<char> { b.get(j).map(|&x| x as char) };
        // r-colored and common digraphs first.
        let (ph, adv): (&str, usize) = if rest.starts_with("air") {
            ("ɛɹ", 3)
        } else if rest.starts_with("ear") || rest.starts_with("eer") {
            ("ɪɹ", 3)
        } else if rest.starts_with("ar") {
            ("ɑɹ", 2)
        } else if rest.starts_with("or") {
            ("ɔɹ", 2)
        } else if rest.starts_with("er") || rest.starts_with("ir") || rest.starts_with("ur") {
            if i + 2 >= n {
                ("ɚ", 2)
            } else {
                ("ɜɹ", 2)
            }
        } else if rest.starts_with("ee") || rest.starts_with("ea") {
            if rest.starts_with("ear") {
                ("ɪɹ", 3)
            } else {
                ("i", 2)
            }
        } else if rest.starts_with("ai") || rest.starts_with("ay") {
            ("A", 2)
        } else if rest.starts_with("au") || rest.starts_with("aw") {
            ("ɔ", 2)
        } else if rest.starts_with("oo") {
            ("u", 2)
        } else if rest.starts_with("ou") || rest.starts_with("ow") {
            ("W", 2)
        } else if rest.starts_with("oi") || rest.starts_with("oy") {
            ("Y", 2)
        } else if rest.starts_with("oa") || rest.starts_with("oe") {
            ("O", 2)
        } else if rest.starts_with("ie") {
            ("i", 2)
        } else if rest.starts_with("ue") || rest.starts_with("ui") {
            ("u", 2)
        } else if rest.starts_with("ey") {
            ("A", 2)
        } else if rest.starts_with("ew") {
            ("u", 2)
        } else {
            let c = b[i] as char;
            // Magic-e / open-syllable test on a single vowel.
            let mut adv = 1usize;
            let mut open = false;
            if let Some(nx) = next(i + 1) {
                if Self::is_vowel(nx) {
                    // Two-vowel fallback cluster e.g. "io", "ia"
                    adv = 1;
                } else if nx == 'r' {
                    // handled above normally
                } else {
                    // consonant follows: check single consonant + vowel or final e
                    let mut j = i + 1;
                    // one consonant cluster of length 1 or 2
                    if j + 1 < n && !Self::is_vowel(b[j + 1] as char) && b[j + 1] as char != 'e' {
                        // allow th/sh/ch etc handled earlier only at position i; here treat 2 consonants as closed
                    }
                    if j + 1 < n && Self::is_vowel(next(j + 1).unwrap()) && b[j + 1] as char != 'e' {
                        open = true;
                    } else if j + 1 < n && next(j + 1) == Some('e') {
                        // consonant + final e (or e + s/d)
                        let after = j + 2;
                        if after >= n || next(after) == Some('s') || next(after) == Some('d') {
                            open = true;
                        }
                    } else if j + 1 == n {
                        // vowel + consonant at end: closed
                        open = false;
                    }
                }
            } else {
                open = true;
            }
            let single = match c {
                'a' => if open { "A" } else { "æ" },
                'e' => if open || i + 1 == n { "i" } else { "ɛ" },
                'i' => if open { "I" } else { "ɪ" },
                'o' => if open { "O" } else { "ɑ" },
                'u' => if open { "u" } else { "ʌ" },
                'y' => if open || i + 1 == n { "i" } else { "ɪ" },
                _ => "ə",
            };
            (single, adv)
        };
        (ph.to_string(), adv)
    }
}

impl KokoroModel {
    /// Load the Kokoro network and a default voice from the converted cache.
    ///
    /// ..
    pub fn load(voice: &str) -> Result<Self, String> {
        let converted_dir = Self::converted_dir()?;
        let voice_name = if voice.trim().is_empty() {
            DEFAULT_VOICE.to_string()
        } else {
            voice.trim().to_string()
        };
        let model_path = converted_dir.join("model.safetensors");
        let first_voice = voice_name.split(',').next().unwrap_or(DEFAULT_VOICE).trim();
        let voice_path = converted_dir
            .join("voices")
            .join(format!("{first_voice}.safetensors"));
        if !model_path.is_file() || !voice_path.is_file() {
            Self::run_converter(&converted_dir, first_voice)?;
        }
        if !model_path.is_file() {
            return Err(format!(
                "kokoro converted model missing: {}",
                model_path.display()
            ));
        }
        let model = ModelWeights::load(&model_path)?;
        let vocab = Self::load_vocab(&converted_dir)?;
        let mut voices = HashMap::new();
        let tensor = Self::read_voice_file(&converted_dir, first_voice)?;
        voices.insert(first_voice.to_string(), tensor);
        Ok(Self {
            model,
            vocab,
            converted_dir,
            default_voice: voice_name,
            voices,
        })
    }

    /// Locate the converted safetensors directory (env override or HF cache).
    ///
    /// ..
    fn converted_dir() -> Result<PathBuf, String> {
        if let Ok(dir) = env::var("VOICERT_KOKORO_CONVERTED_DIR") {
            if !dir.trim().is_empty() {
                return Ok(PathBuf::from(dir));
            }
        }
        let hub = Self::hub_cache_dir();
        let repo = hub.join("models--hexgrad--Kokoro-82M");
        Ok(repo.join("kokoro_converted"))
    }

    /// Resolve the HuggingFace hub cache root following the standard env vars.
    ///
    /// ..
    fn hub_cache_dir() -> PathBuf {
        if let Ok(v) = env::var("HF_HUB_CACHE") {
            if !v.trim().is_empty() {
                return PathBuf::from(v);
            }
        }
        if let Ok(v) = env::var("HUGGINGFACE_HUB_CACHE") {
            if !v.trim().is_empty() {
                return PathBuf::from(v);
            }
        }
        if let Ok(v) = env::var("HF_HOME") {
            if !v.trim().is_empty() {
                return PathBuf::from(v).join("hub");
            }
        }
        let home = env::var("HOME").unwrap_or_else(|_| ".".to_string());
        PathBuf::from(home)
            .join(".cache")
            .join("huggingface")
            .join("hub")
    }

    /// Locate the HF snapshot directory for Kokoro-82M, if present.
    ///
    /// ..
    fn snapshot_dir() -> Option<PathBuf> {
        if let Ok(v) = env::var("VOICERT_KOKORO_SNAPSHOT") {
            let p = PathBuf::from(v);
            if p.is_dir() {
                return Some(p);
            }
        }
        let repo = Self::hub_cache_dir().join("models--hexgrad--Kokoro-82M");
        let ref_main = repo.join("refs").join("main");
        if let Ok(rev) = fs::read_to_string(&ref_main) {
            let p = repo.join("snapshots").join(rev.trim());
            if p.join("kokoro-v1_0.pth").is_file() {
                return Some(p);
            }
        }
        let snaps = repo.join("snapshots");
        let rd = fs::read_dir(&snaps).ok()?;
        let mut best: Option<(std::time::SystemTime, PathBuf)> = None;
        for ent in rd.flatten() {
            let p = ent.path();
            if !p.join("kokoro-v1_0.pth").is_file() {
                continue;
            }
            let mt = ent
                .metadata()
                .and_then(|m| m.modified())
                .unwrap_or(std::time::UNIX_EPOCH);
            if best.as_ref().map(|(t, _)| mt > *t).unwrap_or(true) {
                best = Some((mt, p));
            }
        }
        best.map(|(_, p)| p)
    }

    /// Read and parse config.json (`vocab`) from the converted cache or snapshot.
    ///
    /// ..
    fn load_vocab(converted_dir: &Path) -> Result<HashMap<char, usize>, String> {
        let mut candidates = vec![converted_dir.join("config.json")];
        if let Some(snap) = Self::snapshot_dir() {
            candidates.push(snap.join("config.json"));
        }
        let mut path_used = None;
        for c in candidates {
            if c.is_file() {
                path_used = Some(c);
                break;
            }
        }
        let path = path_used.ok_or_else(|| {
            "kokoro config.json not found in converted dir or HF snapshot".to_string()
        })?;
        let text = fs::read_to_string(&path).map_err(|e| format!("read {}: {e}", path.display()))?;
        let value: Value = serde_json::from_str(&text).map_err(|e| format!("config.json: {e}"))?;
        let obj = value
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or_else(|| "config.json missing vocab object".to_string())?;
        let mut vocab = HashMap::new();
        for (k, v) in obj {
            if let Some(ch) = k.chars().next() {
                if let Some(id) = v.as_u64() {
                    vocab.insert(ch, id as usize);
                }
            }
        }
        if vocab.is_empty() {
            return Err("kokoro vocab is empty".to_string());
        }
        Ok(vocab)
    }

    /// Find the converter script path, checking env, manifest dir, and cwd.
    ///
    /// ..
    fn converter_script() -> Option<PathBuf> {
        if let Ok(p) = env::var("VOICERT_KOKORO_SCRIPT") {
            let pb = PathBuf::from(p);
            if pb.is_file() {
                return Some(pb);
            }
        }
        let mut candidates = Vec::new();
        if let Ok(md) = env::var("CARGO_MANIFEST_DIR") {
            candidates.push(PathBuf::from(md).join("tools").join("convert_kokoro.py"));
        }
        if let Ok(cwd) = env::current_dir() {
            candidates.push(
                cwd.join("src")
                    .join("models")
                    .join("inference")
                    .join("tools")
                    .join("convert_kokoro.py"),
            );
            candidates.push(cwd.join("tools").join("convert_kokoro.py"));
        }
        candidates.into_iter().find(|p| p.is_file())
    }

    /// Find a Python executable that can run the converter (prefer project venv).
    ///
    /// ..
    fn converter_python(script: &Path) -> String {
        if let Ok(p) = env::var("VOICERT_PYTHON") {
            if !p.trim().is_empty() {
                return p;
            }
        }
        let mut starts: Vec<PathBuf> = Vec::new();
        if let Ok(md) = env::var("CARGO_MANIFEST_DIR") {
            starts.push(PathBuf::from(md));
        }
        if let Ok(cwd) = env::current_dir() {
            starts.push(cwd);
        }
        if let Some(parent) = script.parent() {
            starts.push(parent.to_path_buf());
        }
        for start in starts {
            let mut cur: Option<&Path> = Some(start.as_path());
            while let Some(dir) = cur {
                let py = dir.join(".venv").join("bin").join("python");
                if py.is_file() {
                    return py.to_string_lossy().to_string();
                }
                cur = dir.parent();
            }
        }
        "python3".to_string()
    }

    /// Run the Python converter for the model and one voice.
    ///
    /// ..
    fn run_converter(converted_dir: &Path, voice: &str) -> Result<(), String> {
        let script = Self::converter_script().ok_or_else(|| {
            "kokoro converter script tools/convert_kokoro.py not found".to_string()
        })?;
        let py = Self::converter_python(&script);
        let out = Command::new(&py)
            .arg(&script)
            .arg("--voice")
            .arg(voice)
            .env("VOICERT_KOKORO_CONVERTED_DIR", converted_dir)
            .output()
            .map_err(|e| format!("failed to spawn {py}: {e}"))?;
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            return Err(format!(
                "kokoro converter failed (status {:?}): {}",
                out.status.code(),
                stderr.trim()
            ));
        }
        Ok(())
    }

    /// Load a single voice safetensors file into a `[510, 256]` flat tensor.
    ///
    /// ..
    fn read_voice_file(converted_dir: &Path, voice: &str) -> Result<Vec<f32>, String> {
        let path = converted_dir
            .join("voices")
            .join(format!("{voice}.safetensors"));
        let st = SafeTensors::open(&path)?;
        st.read_f32("voice")
            .map_err(|e| format!("voice {voice}: {e}"))
    }

    /// Ensure a voice is loaded and return its 256-dim row for `phoneme_count`.
    ///
    /// ..
    fn voice_row(&mut self, voice: Option<&str>, phoneme_count: usize) -> Result<Vec<f32>, String> {
        let requested = match voice {
            Some(v) if !v.trim().is_empty() => v.trim().to_string(),
            _ => self.default_voice.clone(),
        };
        let names: Vec<String> = requested
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if names.is_empty() {
            return Err("kokoro: no voice name".to_string());
        }
        let mut acc = vec![0.0f32; VOICE_ROWS * 256];
        for name in &names {
            if !self.voices.contains_key(name) {
                let path = self
                    .converted_dir
                    .join("voices")
                    .join(format!("{name}.safetensors"));
                if !path.is_file() {
                    Self::run_converter(&self.converted_dir, name)?;
                }
                let t = Self::read_voice_file(&self.converted_dir, name)?;
                if t.len() != VOICE_ROWS * 256 {
                    return Err(format!(
                        "voice {name}: expected {} floats, got {}",
                        VOICE_ROWS * 256,
                        t.len()
                    ));
                }
                self.voices.insert(name.clone(), t);
            }
            let t = &self.voices[name];
            for i in 0..acc.len() {
                acc[i] += t[i];
            }
        }
        let inv = 1.0 / names.len() as f32;
        for v in acc.iter_mut() {
            *v *= inv;
        }
        let row = phoneme_count.saturating_sub(1).min(VOICE_ROWS - 1);
        Ok(acc[row * 256..(row + 1) * 256].to_vec())
    }

    /// Synthesize one phoneme chunk with explicit excitation noise control.
    ///
    /// `noise_seed = None` produces the deterministic zero-noise excitation used
    /// for network parity tests; `Some(seed)` enables PRNG excitation noise.
    ///
    /// ..
    pub fn synthesize_phonemes(
        &mut self,
        phonemes: &str,
        voice: Option<&str>,
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Result<Vec<f32>, String> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(format!("kokoro: invalid speed {speed}"));
        }
        let chunks = Self::split_chunks(phonemes);
        if chunks.is_empty() {
            return Err("kokoro: empty phoneme string".to_string());
        }
        let mut audio = Vec::new();
        for chunk in chunks {
            let out = self.synthesize_chunk(&chunk, voice, speed, noise_seed)?;
            audio.extend_from_slice(&out);
        }
        Ok(audio)
    }

    /// Run the network for one phoneme chunk (length <= 510 chars).
    ///
    /// ..
    fn synthesize_chunk(
        &mut self,
        phonemes: &str,
        voice: Option<&str>,
        speed: f32,
        noise_seed: Option<u64>,
    ) -> Result<Vec<f32>, String> {
        let pcount = phonemes.chars().count();
        if pcount == 0 {
            return Err("kokoro: empty phoneme chunk".to_string());
        }
        if pcount > 510 {
            return Err(format!("kokoro: phoneme chunk too long ({pcount} > 510)"));
        }
        let ref_s = self.voice_row(voice, pcount)?;
        let mut ids = Vec::with_capacity(pcount + 2);
        ids.push(0usize);
        for ch in phonemes.chars() {
            if let Some(&id) = self.vocab.get(&ch) {
                ids.push(id);
            }
        }
        ids.push(0usize);
        let (audio, _durs) = self.model.forward(&ids, &ref_s, speed, noise_seed)?;
        Ok(audio)
    }

    /// Split a phoneme string into <=510-char chunks at punctuation/space boundaries.
    ///
    /// ..
    fn split_chunks(ps: &str) -> Vec<String> {
        let chars: Vec<char> = ps.chars().collect();
        if chars.is_empty() {
            return Vec::new();
        }
        if chars.len() <= 510 {
            return vec![chars.iter().collect()];
        }
        let mut chunks = Vec::new();
        let mut start = 0usize;
        while start < chars.len() {
            let remaining = chars.len() - start;
            if remaining <= 510 {
                let s: String = chars[start..].iter().collect();
                if !s.trim().is_empty() {
                    chunks.push(s);
                }
                break;
            }
            let mut end = start + 510;
            for j in (start + 1..start + 510).rev() {
                let c = chars[j];
                if matches!(c, '.' | '!' | '?' | ',' | ';' | ':' | ' ') {
                    end = j + 1;
                    break;
                }
            }
            let s: String = chars[start..end].iter().collect();
            let s = s.trim().to_string();
            if !s.is_empty() {
                chunks.push(s);
            }
            start = end;
        }
        chunks
    }

    /// Convert English text to phonemes using the compact embedded G2P.
    ///
    /// ..
    pub fn phonemize(&self, text: &str) -> String {
        EnglishG2p::phonemize(text)
    }

    /// Speak raw Kokoro phonemes with natural (seeded) excitation noise.
    ///
    /// ..
    pub fn speak_phonemes(
        &mut self,
        phonemes: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<Vec<f32>, String> {
        self.synthesize_phonemes(phonemes, voice, speed, Some(DEFAULT_SEED))
    }

    /// Speak English text end-to-end, returning 24 kHz mono f32 samples.
    ///
    /// ..
    pub fn speak(&mut self, text: &str, voice: Option<&str>, speed: f32) -> Result<Vec<f32>, String> {
        let phonemes = self.phonemize(text);
        if phonemes.trim().is_empty() {
            return Err("kokoro: no speakable text".to_string());
        }
        self.synthesize_phonemes(&phonemes, voice, speed, Some(DEFAULT_SEED))
    }

    /// Return the output sample rate (24000 Hz).
    ///
    /// ..
    pub fn sample_rate(&self) -> u32 {
        SAMPLE_RATE
    }
}

/// Loaded Kokoro-82M model, vocabulary, and cached voices.
pub struct KokoroModel {
    model: ModelWeights,
    vocab: HashMap<char, usize>,
    converted_dir: PathBuf,
    default_voice: String,
    voices: HashMap<String, Vec<f32>>,
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Debug parity harness used during development (reads /tmp reference when present).
    ///
    /// ..
    #[test]
    fn dev_zero_noise_parity() {
        let ps = "həlˈO wˈɜɹld! ðˌɪs ɪz ɐ tˈɛst ʌv nˈʊɹᵊl spˈiʧ sˈɪnθəsɪs.";
        let mut m = KokoroModel::load("af_heart").expect("load kokoro");
        let ref_s = m.voice_row(None, ps.chars().count()).expect("voice");
        let mut ids = vec![0usize];
        for ch in ps.chars() {
            if let Some(&id) = m.vocab.get(&ch) {
                ids.push(id);
            }
        }
        ids.push(0usize);
        let t0 = std::time::Instant::now();
        let (audio, durs) = m.model.forward(&ids, &ref_s, 1.0, None).expect("forward");
        eprintln!(
            "rust forward: {} samples, dursum {}, time {:?}",
            audio.len(),
            durs.iter().sum::<usize>(),
            t0.elapsed()
        );
        eprintln!("durs {:?}", durs);
        let rms = (audio.iter().map(|v| v * v).sum::<f32>() / audio.len().max(1) as f32).sqrt();
        let mx = audio.iter().fold(0.0f32, |a, &b| a.max(b.abs()));
        eprintln!("rust rms {rms} max {mx}");
        let refp = std::path::Path::new("/tmp/opencode/py_zero.bin");
        if let Ok(bytes) = std::fs::read(refp) {
            let py: Vec<f32> = bytes
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            eprintln!("py len {} rust len {}", py.len(), audio.len());
            let n = py.len().min(audio.len());
            let mut dot = 0.0f64;
            let mut na = 0.0f64;
            let mut nb = 0.0f64;
            let mut maxd = 0.0f64;
            let mut sq = 0.0f64;
            for i in 0..n {
                let a = audio[i] as f64;
                let b = py[i] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
                let d = (a - b).abs();
                if d > maxd {
                    maxd = d;
                }
                sq += (a - b) * (a - b);
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            eprintln!(
                "parity cos {:.6} maxdiff {:.6} rmsdiff {:.6}",
                cos,
                maxd,
                (sq / n as f64).sqrt()
            );
        }
        let mut out = Vec::with_capacity(audio.len() * 4);
        for v in &audio {
            out.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write("/tmp/opencode/rust_zero.bin", out).ok();
    }

    /// Debug intermediate comparator for locating parity differences.
    ///
    /// ..
    #[test]
    fn dev_debug_intermediates() {
        let ps = "həlˈO wˈɜɹld! ðˌɪs ɪz ɐ tˈɛst ʌv nˈʊɹᵊl spˈiʧ sˈɪnθəsɪs.";
        let mut km = KokoroModel::load("af_heart").expect("load kokoro");
        let ref_s = km.voice_row(None, ps.chars().count()).expect("voice");
        let mut ids = vec![0usize];
        for ch in ps.chars() {
            if let Some(&id) = km.vocab.get(&ch) {
                ids.push(id);
            }
        }
        ids.push(0usize);
        let t = ids.len();
        let s_dec = &ref_s[0..STYLE_DIM];
        let s_pred = &ref_s[STYLE_DIM..2 * STYLE_DIM];
        fn cmp(name: &str, data: &[f32]) {
            let path = format!("/tmp/opencode/dbg_{name}.bin");
            let Ok(bytes) = std::fs::read(&path) else { return; };
            let py: Vec<f32> = bytes.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            if py.len() != data.len() {
                eprintln!("{name}: LEN py {} rust {}", py.len(), data.len());
                return;
            }
            let n = py.len();
            let (mut dot, mut na, mut nb, mut sq, mut maxd) = (0.0f64, 0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for i in 0..n {
                let a = data[i] as f64;
                let b = py[i] as f64;
                dot += a * b;
                na += a * a;
                nb += b * b;
                sq += (a - b) * (a - b);
                maxd = maxd.max((a - b).abs());
            }
            let cos = dot / (na.sqrt() * nb.sqrt()).max(1e-12);
            eprintln!("{name}: cos {:.7} maxd {:.6} rmsd {:.6}", cos, maxd, (sq / n as f64).sqrt());
        }
        let m = &km.model;
        let bert_dur = m.bert.forward(&ids);
        cmp("bert_dur", &bert_dur);
        let d_tok = m.bert_encoder.forward_seq(&bert_dur, t);
        let mut d_en = vec![0.0f32; HIDDEN * t];
        for ti in 0..t { for c in 0..HIDDEN { d_en[c * t + ti] = d_tok[ti * HIDDEN + c]; } }
        cmp("d_en", &d_en);
        let enc = m.predictor.dur_enc.forward(&d_en, t, s_pred); // [T,640]
        cmp("d", &enc);
        let xl = m.predictor.lstm.forward(&enc, t);
        cmp("lstm_x", &xl);
        let proj = m.predictor.dur_proj.forward_seq(&xl, t);
        let mut pred_dur = Vec::with_capacity(t);
        for ti in 0..t {
            let mut sum = 0.0f32;
            for k in 0..50 { sum += Ops::sigmoid(proj[ti * 50 + k]); }
            let dur = sum.round_ties_even();
            pred_dur.push(if dur < 1.0 { 1 } else { dur as usize });
        }
        let mframes: usize = pred_dur.iter().sum();
        let mut src_tokens = Vec::with_capacity(mframes);
        for (ti, &dur) in pred_dur.iter().enumerate() { for _ in 0..dur { src_tokens.push(ti); } }
        let mut en_cm = vec![0.0f32; 640 * mframes];
        for (n, &tok) in src_tokens.iter().enumerate() {
            let src = &enc[tok * 640..(tok + 1) * 640];
            for c in 0..640 { en_cm[c * mframes + n] = src[c]; }
        }
        cmp("en", &en_cm);
        let (f0_pred, n_pred) = m.predictor.f0_n_train(&en_cm, mframes, s_pred);
        cmp("f0_pred", &f0_pred);
        cmp("n_pred", &n_pred);
        let t_en = m.text_encoder.forward(&ids);
        cmp("t_en", &t_en);
        let mut asr = vec![0.0f32; 512 * mframes];
        for (n, &tok) in src_tokens.iter().enumerate() {
            for c in 0..512 { asr[c * mframes + n] = t_en[c * t + tok]; }
        }
        cmp("asr", &asr);
        let dec = &m.decoder;
        let (f0_ds, _) = dec.f0_conv.forward(&f0_pred, f0_pred.len());
        let (n_ds, _) = dec.n_conv.forward(&n_pred, n_pred.len());
        cmp("F0c", &f0_ds);
        cmp("Nc", &n_ds);
        let cat0 = Decoder::concat_channels(&[&asr, &f0_ds, &n_ds], mframes);
        let (mut x, mut l) = dec.encode.forward(&cat0, mframes, s_dec);
        cmp("dec_encode", &x);
        let (asr_res, _) = dec.asr_res.forward(&asr, mframes);
        cmp("asr_res", &asr_res);
        let mut use_res = true;
        for (bi, blk) in dec.decode.iter().enumerate() {
            if use_res {
                let cat = Decoder::concat_channels(&[&x, &asr_res, &f0_ds, &n_ds], l);
                let (y, l2) = blk.forward(&cat, l, s_dec);
                x = y; l = l2;
            } else {
                let (y, l2) = blk.forward(&x, l, s_dec);
                x = y; l = l2;
            }
            if blk.upsample { use_res = false; }
            cmp(&format!("dec_decode{bi}"), &x);
        }
        let gen = &dec.generator;
        // f0u nearest x300
        let f0u: Vec<f32> = (0..2 * mframes * 300).map(|i| f0_pred[i / 300]).collect();
        cmp("f0u", &f0u);
        let src = gen.source.excitation(&f0_pred, None);
        cmp("har_source", &src);
        let frames_src = src.len() / 5 + 1;
        let (har, _) = Stft20::transform(&src);
        cmp("har", &har);
        let (x_nc0, l_nc0) = gen.noise_convs[0].forward(&har, frames_src);
        let src0 = gen.noise_res[0].forward(&x_nc0, l_nc0, s_dec);
        cmp("gen_src0", &src0);
        Ops::leaky_relu_in_place(&mut x, 0.1);
        let (up0, l0) = gen.ups[0].forward(&x, l);
        x = up0; l = l0;
        for j in 0..x.len() { x[j] += src0[j]; }
        cmp("gen_pre_res0", &x);
        x = gen.resblock_avg(&gen.resblocks[0], &x, l, s_dec);
        cmp("gen_post_res0", &x);
        let (x_nc1, l_nc1) = gen.noise_convs[1].forward(&har, frames_src);
        let src1 = gen.noise_res[1].forward(&x_nc1, l_nc1, s_dec);
        cmp("gen_src1", &src1);
        Ops::leaky_relu_in_place(&mut x, 0.1);
        let (up1, l1) = gen.ups[1].forward(&x, l);
        let mut padded = vec![0.0f32; 128 * (l1 + 1)];
        for c in 0..128 {
            padded[c * (l1 + 1)] = up1[c * l1 + 1];
            padded[c * (l1 + 1) + 1..(c + 1) * (l1 + 1)].copy_from_slice(&up1[c * l1..(c + 1) * l1]);
        }
        x = padded; l = l1 + 1;
        for j in 0..x.len() { x[j] += src1[j]; }
        cmp("gen_pre_res1", &x);
        x = gen.resblock_avg(&gen.resblocks[1], &x, l, s_dec);
        cmp("gen_post_res1", &x);
        Ops::leaky_relu_in_place(&mut x, 0.01);
        cmp("gen_pre_post", &x);
        let (post, lf) = gen.conv_post.forward(&x, l);
        cmp("gen_post", &post);
        let frames = lf;
        let mut real = vec![0.0f32; 11 * frames];
        let mut imag = vec![0.0f32; 11 * frames];
        for k in 0..11 {
            for f in 0..frames {
                let mag = post[k * frames + f].exp();
                let ph = post[(11 + k) * frames + f].sin();
                real[k * frames + f] = mag * ph.cos();
                imag[k * frames + f] = mag * ph.sin();
            }
        }
        let audio = Stft20::inverse(&real, &imag, frames);
        cmp("audio", &audio);
    }
}
