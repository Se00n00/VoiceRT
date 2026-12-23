//! Minimal CPU tensor primitives used by the Rust model implementations.

/// Row-major 2D matrix of f32 weights, shaped `[rows, cols]`.
#[derive(Clone)]
pub struct Mat {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl Mat {
    /// Borrow one matrix row.
    ///
    /// ..
    pub fn row(&self, i: usize) -> &[f32] {
        let off = i * self.cols;
        &self.data[off..off + self.cols]
    }
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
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

/// Matrix-vector multiply `w * x`, parallel across rows with std threads.
///
/// ..
pub fn matvec(w: &Mat, x: &[f32]) -> Vec<f32> {
    let rows = w.rows;
    let cols = w.cols;
    if x.len() != cols {
        return vec![0.0; rows];
    }
    let threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(16)
        .min(rows.max(1));
    if rows < 32 || threads == 1 {
        let mut out = vec![0.0f32; rows];
        for i in 0..rows {
            out[i] = dot(w.row(i), x);
        }
        return out;
    }
    let mut out = vec![0.0f32; rows];
    let chunk = (rows + threads - 1) / threads;
    let mut slices: Vec<(usize, &mut [f32])> = Vec::new();
    let mut rest = out.as_mut_slice();
    let mut r0 = 0usize;
    while !rest.is_empty() {
        let n = chunk.min(rest.len());
        let (head, tail) = rest.split_at_mut(n);
        slices.push((r0, head));
        rest = tail;
        r0 += n;
    }
    std::thread::scope(|s| {
        for (row0, dst) in slices {
            let wref = &*w;
            let xref = x;
            s.spawn(move || {
                for i in 0..dst.len() {
                    let row = wref.row(row0 + i);
                    dst[i] = dot(row, xref);
                }
            });
        }
    });
    out
}

/// RMSNorm with a learned gain vector.
///
/// ..
pub fn rmsnorm(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / ((ss / n as f32) + eps).sqrt();
    let mut out = vec![0.0f32; n];
    for i in 0..n {
        let g = if i < w.len() { w[i] } else { 1.0 };
        out[i] = x[i] * inv * g;
    }
    out
}

/// SiLU activation.
///
/// ..
#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// In-place softmax over a score slice.
///
/// ..
pub fn softmax_in_place(scores: &mut [f32]) {
    let mut max = f32::NEG_INFINITY;
    for &v in scores.iter() {
        if v > max {
            max = v;
        }
    }
    let mut sum = 0.0f32;
    for v in scores.iter_mut() {
        *v = (*v - max).exp();
        sum += *v;
    }
    if sum > 0.0 {
        for v in scores.iter_mut() {
            *v /= sum;
        }
    }
}

/// NeoX-style RoPE tables `(cos, sin)` for one position and head dim.
///
/// ..
pub fn rope_tables(pos: usize, head_dim: usize, theta: f32) -> (Vec<f32>, Vec<f32>) {
    let half = head_dim / 2;
    let mut cos = vec![0.0f32; half];
    let mut sin = vec![0.0f32; half];
    let pf = pos as f32;
    for i in 0..half {
        let exp = (2 * i) as f32 / head_dim as f32;
        let inv = 1.0 / theta.powf(exp);
        let angle = pf * inv;
        cos[i] = angle.cos();
        sin[i] = angle.sin();
    }
    (cos, sin)
}

/// Apply rotary position embedding in place to packed heads.
///
/// ..
pub fn apply_rope(vec: &mut [f32], cos: &[f32], sin: &[f32], head_dim: usize) {
    let half = head_dim / 2;
    if half == 0 || cos.len() < half || sin.len() < half {
        return;
    }
    let mut base = 0usize;
    while base + head_dim <= vec.len() {
        for i in 0..half {
            let x0 = vec[base + i];
            let x1 = vec[base + half + i];
            vec[base + i] = x0 * cos[i] - x1 * sin[i];
            vec[base + half + i] = x1 * cos[i] + x0 * sin[i];
        }
        base += head_dim;
    }
}

/// Index of the largest value in a logit slice.
///
/// ..
pub fn argmax(x: &[f32]) -> usize {
    let mut best = 0usize;
    let mut bv = f32::NEG_INFINITY;
    for (i, &v) in x.iter().enumerate() {
        if v > bv {
            bv = v;
            best = i;
        }
    }
    best
}
