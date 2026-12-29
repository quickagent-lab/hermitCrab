//! Frozen, causal sensory slot. No HUD labels or counterfactual emulator at inference.
use super::{D, LinearW, linear_vec, read_f32_vec};
use anyhow::{Result, ensure};
use std::collections::VecDeque;
use std::path::Path;

pub struct Sense {
    forecast: [LinearW; 2],
    project: [LinearW; 2],
    pub memory: [f32; 30],
    recent: VecDeque<Vec<u8>>,
}

fn mlp(layers: &[LinearW; 2], input: &[f32]) -> Vec<f32> {
    let mut hidden = linear_vec(&layers[0], input);
    hidden.iter_mut().for_each(|x| *x = x.tanh());
    linear_vec(&layers[1], &hidden)
}

impl Sense {
    pub fn load(path: &Path) -> Result<Self> {
        let raw = std::fs::read(path)?;
        ensure!(raw.starts_with(b"HSEN0001"), "wrong sensory version");
        let mut pos = 8;
        let mut layer = |in_f, out_f| -> Result<LinearW> {
            let weight = read_f32_vec(&raw, &mut pos, in_f * out_f)?;
            let bias = read_f32_vec(&raw, &mut pos, out_f)?;
            ensure!(weight.iter().chain(&bias).all(|v| v.is_finite()), "non-finite sense weights");
            Ok(LinearW { in_f, out_f, weight, bias: Some(bias) })
        };
        let forecast = [layer(80, 48)?, layer(48, 12)?];
        let project = [layer(94, 64)?, layer(64, 64)?];
        ensure!(pos == raw.len(), "trailing sense weights");
        Ok(Self { forecast, project, memory: [0.; 30], recent: VecDeque::new() })
    }

    pub fn observe(&mut self, gray: Vec<u8>) {
        let repeated = self.recent.iter().rev().skip(3).any(|old| {
            let distance: u32 = old.iter().zip(&gray).map(|(a,b)| a.abs_diff(*b) as u32).sum();
            (distance as f32) < 0.85 * 768.
        });
        if self.recent.len() == 24 {
            self.recent.pop_front();
        }
        self.recent.push_back(gray);
        for (i, rate) in [(28, 0.25), (29, 0.0625)] {
            self.memory[i] = (1. - rate) * self.memory[i] + rate * (repeated as u8 as f32);
        }
    }

    pub fn condition(&self, h: &[f32; D], goal: &mut [f32; D]) {
        let gate = (2. * (self.memory[29] - 0.40)).clamp(0., 1.);
        if gate == 0. {
            return;
        }
        let mut x = [0.; 94];
        for i in 0..D {
            x[i] = 4. * h[i];
        }
        x[D..].copy_from_slice(&self.memory);
        for (v, offset) in goal.iter_mut().zip(mlp(&self.project, &x)) {
            *v += 0.055 * gate * offset.tanh();
        }
    }

    pub fn remember(&mut self, h: &[f32; D], mv: usize, sk: usize) {
        let mut x = [0.; 80];
        for i in 0..D {
            x[i] = 4. * h[i];
        }
        x[D + mv] = 1.;
        x[D + 9 + sk] = 1.;
        let predicted = mlp(&self.forecast, &x);
        let values = x[D..].iter().copied().chain(predicted.iter().map(|v| 1. / (1. + (-v).exp())));
        for (m, v) in self.memory.iter_mut().zip(values) {
            *m = 0.875 * *m + 0.125 * v;
        }
    }
}
