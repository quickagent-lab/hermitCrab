//! Read-only visual route memory. A recalled goal is an input to Act-HCOM,
//! never an instruction to press a button. No emulator state or HUD events.
use super::{D, SEM_DIM, read_f32_vec, read_u32, smooth_unit_128};
use anyhow::{Result, ensure};
use std::path::Path;

struct Node {
    key: [f32; SEM_DIM],
    avoid: u64,
    alternative: [f32; D],
    target: i32,
    via: i32,
    depth: u32,
    follow: [f32; D],
}

pub struct Routes {
    nodes: Vec<Node>,
    radius: f32,
    history: [f32; SEM_DIM],
    pub key: [f32; SEM_DIM],
    pub original: [f32; D],
    pub event: [f32; 5],
    last: i32,
    dwell: usize,
    visited: Vec<bool>,
    pending: i32,
    depth: u32,
    ttl: u32,
}

impl Routes {
    pub fn load(path: &Path) -> Result<Self> {
        let bytes = std::fs::read(path)?;
        let v2 = bytes.starts_with(b"HROUTE02");
        ensure!(v2 || bytes.starts_with(b"HROUTE01"), "bad route memory");
        let mut pos = 8;
        let n = read_u32(&bytes, &mut pos)? as usize;
        let radius = read_f32_vec(&bytes, &mut pos, 1)?[0];
        ensure!(n <= 4096 && radius > 0. && radius <= 4.);
        ensure!(bytes.len() == 16 + n * (195 + if v2 { 66 } else { 0 }) * 4);
        let mut nodes = Vec::with_capacity(n);
        for _ in 0..n {
            let mut key = [0.; SEM_DIM];
            key.copy_from_slice(&read_f32_vec(&bytes, &mut pos, SEM_DIM)?);
            let lo = read_u32(&bytes, &mut pos)? as u64;
            let hi = read_u32(&bytes, &mut pos)? as u64;
            let target = read_u32(&bytes, &mut pos)? as i32;
            ensure!(target >= -1 && target < n as i32);
            let mut alternative = [0.; D];
            alternative.copy_from_slice(&read_f32_vec(&bytes, &mut pos, D)?);
            ensure!(key.iter().chain(&alternative).all(|x| x.is_finite()));
            let (via,depth,mut follow) = (-1,0,[0.; D]);
            let (via,depth) = if v2 {
                let via = read_u32(&bytes, &mut pos)? as i32;
                let depth = read_u32(&bytes, &mut pos)?;
                ensure!(via >= -1 && via < n as i32 && depth as usize <= n);
                follow.copy_from_slice(&read_f32_vec(&bytes, &mut pos, D)?);
                ensure!(follow.iter().all(|x| x.is_finite()));
                (via,depth)
            } else { (via,depth) };
            nodes.push(Node { key, avoid: lo | (hi << 32), alternative, target, via, depth, follow });
        }
        Ok(Self { nodes, radius, history: [0.; SEM_DIM], key: [0.; SEM_DIM],
            original: [0.; D], event: [0.; 5], last: -1, dwell: 0,
            visited: vec![false;n], pending: -1, depth: 0, ttl: 0 })
    }

    pub fn recall(&mut self, visual: &[f32; SEM_DIM], goal: &mut [f32; D],
                  mv: usize, sk: usize) -> bool {
        self.original = *goal;
        for (v, now) in self.history.iter_mut().zip(visual) {
            *v = 0.75 * *v + 0.25 * now;
        }
        self.key = smooth_unit_128(&self.history);
        let mut best = self.radius;
        let mut id = -1;
        for (i, node) in self.nodes.iter().enumerate() {
            let mut dist = 0.;
            for (a, b) in node.key.iter().zip(self.key) {
                dist += (a - b) * (a - b);
            }
            if dist < best {
                best = dist;
                id = i as i32;
            }
        }
        self.dwell = if id == self.last { self.dwell + 1 } else { 1 };
        self.last = id;
        self.event = [id as f32, (mv*7 + sk) as f32, 0., -1., best];
        self.ttl = self.ttl.saturating_sub(1);
        if id < 0 || self.dwell < 3 {
            return false;
        }
        self.visited[id as usize] = true;
        let node = &self.nodes[id as usize];
        if self.pending == id || self.ttl == 0 {
            self.pending = -1;
        }
        let hint = if self.pending >= 0 && node.via == self.pending && node.depth < self.depth {
            self.depth = node.depth;
            self.event[3] = self.pending as f32;
            node.follow
        } else {
            if node.avoid & (1u64 << (mv*7+sk)) == 0 {
                return false;
            }
            if node.target >= 0 {
                if !self.visited[node.target as usize] {
                    return false;
                }
                self.pending = node.target;
                self.depth = node.depth;
                self.ttl = 96;
            }
            self.event[3] = node.target as f32;
            node.alternative
        };
        self.event[2] = 1.;
        // Bounded nudge, no access to the action heads or controller.
        for (v, alt) in goal.iter_mut().zip(hint) {
            *v += 0.45 * (alt - *v);
        }
        true
    }
}
