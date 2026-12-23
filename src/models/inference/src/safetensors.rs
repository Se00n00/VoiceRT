//! Minimal safetensors reader (f32/f16/bf16) with per-tensor loading.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::tensor::Mat;

#[derive(Clone)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

/// Open safetensors metadata without loading tensor data into RAM.
pub struct SafeTensors {
    path: PathBuf,
    base: u64,
    entries: HashMap<String, Entry>,
}

/// Decode an IEEE 754 half-precision value to f32.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = ((bits >> 15) & 1) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x03ff) as u32;
    let out_bits = if exp == 0 {
        if frac == 0 {
            sign << 31
        } else {
            let mut f = frac;
            let mut e: i32 = -14;
            while f & 0x0400 == 0 {
                f <<= 1;
                e -= 1;
            }
            f &= 0x03ff;
            (sign << 31) | (((e + 127) as u32) << 23) | (f << 13)
        }
    } else if exp == 31 {
        (sign << 31) | (0xff << 23) | (frac << 13)
    } else {
        (sign << 31) | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out_bits)
}

impl SafeTensors {
    /// Parse a safetensors header from disk.
    ///
    /// ..
    pub fn open(path: &Path) -> Result<Self, String> {
        let mut file =
            File::open(path).map_err(|e| format!("open {}: {e}", path.display()))?;
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("header len {}: {e}", path.display()))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > 256 * 1024 * 1024 {
            return Err(format!("{}: bad header length {header_len}", path.display()));
        }
        let mut header = vec![0u8; header_len as usize];
        file.read_exact(&mut header)
            .map_err(|e| format!("header {}: {e}", path.display()))?;
        let value: Value =
            serde_json::from_slice(&header).map_err(|e| format!("header json: {e}"))?;
        let obj = value
            .as_object()
            .ok_or_else(|| "safetensors header is not an object".to_string())?;
        let mut entries = HashMap::new();
        for (name, meta) in obj {
            if name == "__metadata__" {
                continue;
            }
            let dtype = meta
                .get("dtype")
                .and_then(|v| v.as_str())
                .unwrap_or("F32")
                .to_string();
            let shape = meta
                .get("shape")
                .and_then(|v| v.as_array())
                .map(|a| {
                    a.iter()
                        .filter_map(|x| x.as_u64())
                        .map(|x| x as usize)
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let offs = meta
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .ok_or_else(|| format!("tensor {name}: missing offsets"))?;
            let start = offs.first().and_then(|v| v.as_u64()).unwrap_or(0);
            let end = offs.get(1).and_then(|v| v.as_u64()).unwrap_or(start);
            entries.insert(
                name.clone(),
                Entry {
                    dtype,
                    shape,
                    start,
                    end,
                },
            );
        }
        Ok(Self {
            path: path.to_path_buf(),
            base: 8 + header_len,
            entries,
        })
    }

    /// All tensor names in this file.
    ///
    /// ..
    pub fn names(&self) -> Vec<String> {
        self.entries.keys().cloned().collect()
    }

    /// Shape of one tensor, or None when absent.
    ///
    /// ..
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.entries.get(name).map(|e| e.shape.as_slice())
    }

    /// Read one tensor and convert to f32 row-major storage.
    ///
    /// ..
    pub fn read_f32(&self, name: &str) -> Result<Vec<f32>, String> {
        let e = self
            .entries
            .get(name)
            .ok_or_else(|| format!("tensor {name} not found"))?;
        let bytes_len = (e.end - e.start) as usize;
        let mut file =
            File::open(&self.path).map_err(|e| format!("open {}: {e}", self.path.display()))?;
        file.seek(SeekFrom::Start(self.base + e.start))
            .map_err(|e| format!("seek {name}: {e}"))?;
        let mut raw = vec![0u8; bytes_len];
        file.read_exact(&mut raw)
            .map_err(|e| format!("read {name}: {e}"))?;
        let count: usize = e.shape.iter().product();
        let mut out = Vec::with_capacity(count);
        match e.dtype.as_str() {
            "F32" => {
                for c in raw.chunks_exact(4) {
                    out.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
                }
            }
            "F16" => {
                for c in raw.chunks_exact(2) {
                    out.push(f16_to_f32(u16::from_le_bytes([c[0], c[1]])));
                }
            }
            "BF16" => {
                for c in raw.chunks_exact(2) {
                    let bits = u16::from_le_bytes([c[0], c[1]]) as u32;
                    out.push(f32::from_bits(bits << 16));
                }
            }
            other => return Err(format!("tensor {name}: unsupported dtype {other}")),
        }
        if out.len() != count {
            return Err(format!(
                "tensor {name}: read {} values, shape wants {count}",
                out.len()
            ));
        }
        Ok(out)
    }

    /// Read one 2D tensor into a `Mat`, checking dimensions.
    ///
    /// ..
    pub fn read_mat(&self, name: &str, rows: usize, cols: usize) -> Result<Mat, String> {
        let data = self.read_f32(name)?;
        if data.len() != rows * cols {
            return Err(format!(
                "tensor {name}: len {} != {rows}x{cols}",
                data.len()
            ));
        }
        Ok(Mat { rows, cols, data })
    }
}
