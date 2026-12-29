//! Standalone R23 CPU readout. Only the compact file and two terminal slots are needed.
//! Output is a query; there is no memory bank, candidate table or answer logic here.
use std::{fs, io, path::Path};
const SLOT: usize = 64;
const AXES: usize = 32;
const RANK: usize = 8;
const KEY: usize = 128;
const COUNT: usize = 2 * SLOT + 2 * SLOT * AXES * RANK + AXES * KEY;

pub struct Head(Vec<f32>);
impl Head {
    pub fn load(path: impl AsRef<Path>) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() != 8 + COUNT * 4 || &bytes[..8] != b"R23H0001" {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "bad R23H format",
            ));
        }
        let data: Vec<_> = bytes[8..]
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();
        if data.iter().any(|x| !x.is_finite()) {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "nonfinite head"));
        }
        Ok(Self(data))
    }

    pub fn query(&self, g: &[f32], h: &[f32]) -> Vec<f32> {
        assert_eq!((g.len(), h.len()), (SLOT, SLOT));
        let (means, rest) = self.0.split_at(2 * SLOT);
        let (left, rest) = rest.split_at(SLOT * AXES * RANK);
        let (right, output) = rest.split_at(SLOT * AXES * RANK);
        let dot = |x: &[f32], offset: usize, w: &[f32]| -> f64 {
            (0..SLOT)
                .map(|i| (x[i] as f64 - means[offset + i] as f64) * w[i] as f64)
                .sum()
        };
        let mut q = [0f64; KEY];
        for j in 0..AXES {
            let mut a = 0.;
            for k in 0..RANK {
                let p = (j * RANK + k) * SLOT;
                a += dot(g, 0, &left[p..p + SLOT]) * dot(h, SLOT, &right[p..p + SLOT]);
            }
            for i in 0..KEY {
                q[i] += a * output[j * KEY + i] as f64;
            }
        }
        let norm = q.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        q.iter().map(|x| (x / norm) as f32).collect()
    }
}
