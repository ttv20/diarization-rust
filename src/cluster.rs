//! Which spans are the same speaker's, as our website decides it: centroids merge while they are
//! near, weighted by their time, then guards against speakers out of noise, then three rounds of k-means.
//! The sums are in 64 bits and what is kept in 32, as there, so that both give the same.

use crate::spans::Span;
use crate::voice::DIM;
use std::simd::prelude::*;

pub type Vector = [f32; DIM];
/// The distance up to which clusters merge
pub const NEAR: f64 = 0.59;
/// The seconds that a span needs to say anything of its voice
const SHORT: f64 = 0.45;
/// How near a short span has to be to support a cluster
const SUPPORTS: f64 = 0.52;
/// How far apart two clusters have to be where the network heard one speaker
const TWO: f64 = 0.78;
/// The seconds of a cluster that stands by itself, and of a weaker one that is far from all of those
const STRONG: f64 = 1.6;
const WEAK: f64 = 2.0;
/// A third speaker's part of the time, but no more seconds than this
const PART: f64 = 0.035;
const ENOUGH: f64 = 4.5;

fn dot(a: &Vector, b: &Vector) -> f64 {
    let wide = |x: &[f32; 8]| Simd::<f32, 8>::from_array(*x).cast::<f64>();
    a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0).fold(Simd::<f64, 8>::splat(0.0), |all, (a, b)| all + wide(a) * wide(b)).reduce_sum()
}

fn unit(mut v: Vector) -> Vector {
    let size = dot(&v, &v).sqrt();
    if size > 0.0 { v = v.map(|x| (x as f64 / size) as f32); }
    v
}

#[derive(Clone)]
struct Cluster {
    members: Vec<usize>,
    weight: f64,
    center: Vector,
}

impl Cluster {
    fn far(&self, other: &Cluster) -> f64 {
        1.0 - dot(&self.center, &other.center)
    }
}

/// A cluster with what supports it: how many spans, and their time
struct Backed {
    cluster: Cluster,
    spans: usize,
    weight: f64,
}

struct Task<'a> {
    spans: &'a [Span],
    voices: &'a [Option<Vector>],
}

impl Task<'_> {
    fn weight(&self, i: usize) -> f64 {
        self.spans[i].seconds().max(0.05)
    }

    fn voice(&self, i: usize) -> &Vector {
        self.voices[i].as_ref().expect("only spans with a voice are seeds")
    }

    fn sum(&self, of: &[usize]) -> Vector {
        let mut all = [0f32; DIM];
        for &i in of {
            let w = self.weight(i);
            for (a, v) in all.iter_mut().zip(self.voice(i)) { *a = (*a as f64 + *v as f64 * w) as f32; }
        }
        all
    }

    fn center(&self, of: &[usize]) -> Vector {
        unit(self.sum(of))
    }

    fn single(&self, of: &[usize]) -> Vec<Cluster> {
        of.iter().map(|&i| Cluster { members: vec![i], weight: self.weight(i), center: *self.voice(i) }).collect()
    }

    /// Halves a cluster along the direction in which it varies most, then five rounds of 2-means.
    fn split(&self, members: &[usize]) -> [Cluster; 2] {
        let total: f64 = members.iter().map(|i| self.weight(*i)).sum();
        let mean = self.sum(members).map(|m| (m as f64 / total) as f32);
        let less = |i: usize| { let v = self.voice(i); core::array::from_fn::<f64, DIM, _>(|d| v[d] as f64 - mean[d] as f64) };
        let along = |i: usize, way: &Vector| less(i).iter().zip(way).map(|(a, b)| a * *b as f64).sum::<f64>();
        let mut best = -1.0;
        let mut way = [0f32; DIM];
        for &i in members {
            let v = less(i);
            let size = v.iter().map(|x| x * x).sum::<f64>();
            if size > best { (best, way) = (size, v.map(|x| x as f32)); }
        }
        way = unit(way);
        for _ in 0..8 {
            let mut next = [0f32; DIM];
            for &i in members {
                let scale = self.weight(i) * along(i, &way);
                for (n, v) in next.iter_mut().zip(less(i)) { *n = (*n as f64 + v * scale) as f32; }
            }
            way = unit(next);
        }
        let mut order: Vec<(usize, f64)> = members.iter().map(|&i| (i, along(i, &way))).collect();
        order.sort_by(|a, b| a.1.total_cmp(&b.1));
        let least = if members.len() >= 4 { 2 } else { 1 };
        let at = order.iter().position(|x| x.1 >= 0.0).unwrap_or(0).max(least).min(order.len() - least);
        let ids = |x: &[(usize, f64)]| x.iter().map(|x| x.0).collect::<Vec<_>>();
        let mut sides = [ids(&order[..at]), ids(&order[at..])];
        let mut centers = [self.center(&sides[0]), self.center(&sides[1])];
        for _ in 0..5 {
            let (a, b): (Vec<usize>, Vec<usize>) = members.iter().partition(|i| dot(self.voice(**i), &centers[0]) >= dot(self.voice(**i), &centers[1]));
            if a.len() < least || b.len() < least { break; }
            centers = [self.center(&a), self.center(&b)];
            sides = [a, b];
        }
        let [a, b] = sides;
        [(a, centers[0]), (b, centers[1])].map(|(members, center)| Cluster { weight: members.iter().map(|i| self.weight(*i)).sum(), members, center })
    }
}

/// Merges the nearest two until `least` are left, or none are nearer than `limit` allows for their count.
/// Each keeps its nearest later one, so that a merge only asks again for those that had one of the two.
fn merge(mut all: Vec<Cluster>, least: usize, limit: impl Fn(usize) -> f64) -> Vec<Cluster> {
    if all.len() <= least { return all; }
    let mut active: Vec<usize> = (0..all.len()).collect();
    let mut near = vec![(f32::INFINITY, usize::MAX); all.len()];
    let far = |all: &[Cluster], i: usize, j: usize| (all[i].far(&all[j]) as f32, j);
    let nearest = |all: &[Cluster], later: &[usize], i: usize| later.iter().map(|&j| far(all, i, j)).fold((f32::INFINITY, usize::MAX), |a, b| if b < a { b } else { a });
    for row in 0..active.len() { near[active[row]] = nearest(&all, &active[row + 1..], active[row]); }
    while active.len() > least {
        let i = active.iter().copied().fold(active[0], |i, k| if near[k].0 < near[i].0 { k } else { i });
        let (distance, j) = near[i];
        if j == usize::MAX || distance as f64 > limit(active.len()) { break; }
        let b = std::mem::take(&mut all[j].members);
        let (v, w) = (all[j].center, all[j].weight);
        let a = &mut all[i];
        let sum = a.weight + w;
        a.center = unit(core::array::from_fn(|d| ((a.center[d] as f64 * a.weight + v[d] as f64 * w) / sum) as f32));
        a.members.extend(b);
        a.weight = sum;
        active.retain(|k| *k != j);
        for row in 0..active.len() {
            let k = active[row];
            if k == i || near[k].1 == i || near[k].1 == j {
                near[k] = nearest(&all, &active[row + 1..], k);
            } else if k < i {
                let one = far(&all, k, i);
                if one < near[k] { near[k] = one; }
            }
        }
    }
    let mut kept: Vec<Option<Cluster>> = all.into_iter().map(Some).collect();
    active.iter().filter_map(|i| kept[*i].take()).collect()
}

fn closest(v: &Vector, all: &[Cluster]) -> (usize, f64) {
    all.iter().enumerate().fold((0, f64::NEG_INFINITY), |best, (i, c)| { let s = dot(v, &c.center); if s > best.1 { (i, s) } else { best } })
}

/// Each span's speaker, counted from 0 by who speaks first. `count` is how many there are, or 0 if unknown, and `changed`
/// whether the network heard speakers change.
pub fn cluster(spans: &[Span], voices: &[Option<Vector>], count: usize, near: f64, changed: bool) -> Vec<usize> {
    let one = vec![0; spans.len()];
    let auto = count == 0;
    if spans.is_empty() || count == 1 { return one; }
    if !auto && changed {
        let found = cluster(spans, voices, 0, near, true);
        if found.iter().max() == Some(&(count - 1)) { return found; }
    }
    let task = Task { spans, voices };
    let pick = |least: f64, overlap: f64| -> Vec<usize> { (0..spans.len()).filter(|&i| voices[i].is_some() && spans[i].seconds() >= least.max(SHORT) && spans[i].overlap <= overlap).collect() };
    let (valid, alone, clean) = (pick(SHORT, f64::INFINITY), pick(SHORT, 0.3), pick(0.9, 0.25));
    let seeds = if clean.len() >= (2 * count).max(5) { &clean } else if alone.len() >= 2 { &alone } else { &valid };
    if seeds.len() <= 1 { return one; }

    // Two speakers need to be further apart than more of them.
    let limit = |n: usize| if auto && changed && n == 2 { near.min(0.5) } else { near };
    let mut all;
    if auto && !changed {
        // The network heard one speaker. Two need a lot of evidence.
        if alone.len() < 4 { return one; }
        all = merge(task.single(&alone), 2, |_| f64::INFINITY);
        if all.len() != 2 || all.iter().any(|c| c.members.len() < 2 || c.weight < 1.2) || all[0].far(&all[1]) < TWO { return one; }
    } else {
        all = merge(task.single(seeds), 1, limit);
        // What supports each: its seeds, and shorter spans that are near.
        let mut with: Vec<Backed> = all.iter().map(|c| Backed { cluster: c.clone(), spans: c.members.len(), weight: c.weight }).collect();
        for &i in alone.iter().filter(|i| !seeds.contains(i)) {
            let (c, s) = closest(task.voice(i), &all);
            if 1.0 - s <= SUPPORTS { with[c].spans += 1; with[c].weight += task.weight(i); }
        }
        let total = with.iter().map(|x| x.weight).sum::<f64>();
        if auto && all.len() > 1 {
            let (mut core, mut weak): (Vec<_>, Vec<_>) = with.into_iter().partition(|x| x.spans >= 2 && x.weight >= STRONG);
            weak.sort_by(|a, b| b.weight.total_cmp(&a.weight));
            if core.is_empty() { core.push(weak.remove(0)); }
            for x in weak {
                let apart = if changed && core.len() == 1 { 0.5 } else { 0.75 };
                if x.weight >= WEAK && core.iter().all(|c| c.cluster.far(&x.cluster) >= apart) { core.push(x); }
            }
            if core.len() > 2 {
                core.sort_by(|a, b| b.weight.total_cmp(&a.weight));
                let least = (PART * total).max(STRONG).min(ENOUGH);
                let mut place = 0;
                core.retain(|x| { place += 1; place <= 2 || x.weight >= least });
            }
            all = merge(core.into_iter().map(|x| x.cluster).collect(), 1, limit);
        } else if !auto {
            let (big, rest): (Vec<_>, Vec<_>) = with.into_iter().partition(|x| x.spans >= 2 && x.weight >= 1.2);
            let from: Vec<Cluster> = if big.len() >= count {
                big.into_iter().map(|x| x.cluster).collect()
            } else if seeds.len() >= (2 * count).max(6) && !big.is_empty() {
                big.into_iter().chain(rest.into_iter().filter(|x| x.weight >= WEAK && x.weight / total >= 0.08)).map(|x| x.cluster).collect()
            } else {
                all
            };
            all = merge(from, count, |_| f64::INFINITY);
            while all.len() < count {
                let least = if all.iter().any(|c| c.members.len() >= 4) { 4 } else { 2 };
                let mut best = (-1.0, usize::MAX);
                for (at, c) in all.iter().enumerate().filter(|(_, c)| c.members.len() >= least) {
                    let scatter = c.members.iter().map(|&i| task.weight(i) * (1.0 - dot(task.voice(i), &c.center))).sum::<f64>();
                    if scatter > best.0 { best = (scatter, at); }
                }
                if best.1 == usize::MAX { break; }
                let two = task.split(&all[best.1].members);
                all.splice(best.1..=best.1, two);
            }
        }
    }

    for _ in 0..3 {
        let mut groups = vec![Vec::new(); all.len()];
        for &i in seeds { groups[closest(task.voice(i), &all).0].push(i); }
        for (c, g) in all.iter_mut().zip(&groups) {
            if !g.is_empty() { c.center = task.center(g); }
        }
    }
    let given: Vec<Option<usize>> = voices.iter().map(|v| v.as_ref().map(|v| closest(v, &all).0)).collect();
    // One without a voice is its neighbor's.
    let mut last = given.iter().flatten().next().copied().unwrap_or(0);
    let mut names = Vec::new();
    given.into_iter().map(|c| {
        last = c.unwrap_or(last);
        names.iter().position(|n| *n == last).unwrap_or_else(|| { names.push(last); names.len() - 1 })
    }).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 3000 made-up recordings of up to 6 voices, and all that was found in them as one number: that of the website's
    /// TypeScript, which gave the same for each.
    #[test]
    fn like_the_website() {
        let mut seed = 1u32;
        let mut next = move |n: u32| { seed = seed.wrapping_mul(1664525).wrapping_add(1013904223); (seed >> 16) % n };
        let mut found = 0u64;
        for case in 0..3000 {
            // Whole numbers and single steps of f32, which are the same everywhere.
            let mut noise = |size: f32| (next(256) + next(256) + next(256) + next(256)) as f32 * size - 510.0 * size;
            let shared: Vector = core::array::from_fn(|_| noise(0.001));
            let centers: [Vector; 6] = core::array::from_fn(|_| core::array::from_fn(|d| shared[d] + noise(0.001)));
            let voices = 1 + next(6);
            let far = (next(20) + 2) as f32 * 0.0001;
            let (mut at, mut spans, mut all) = (0.0, Vec::new(), Vec::new());
            for _ in 0..1 + next(if case % 10 == 0 { 150 } else { 40 }) {
                at += next(64) as f64 / 64.0;
                let end = at + (next(200) + 12) as f64 / 64.0;
                spans.push(Span { start: at, end, overlap: if next(4) == 0 { next(65) as f64 / 64.0 } else { 0.0 } });
                at = end;
                let center = &centers[next(voices) as usize];
                let voice = unit(core::array::from_fn(|d| center[d] + ((next(256) + next(256)) as f32 - 255.0) * far * 4.0));
                all.push((next(20) > 0).then_some(voice));
            }
            for name in cluster(&spans, &all, next(5) as usize, NEAR, next(4) > 0) {
                found = found.wrapping_mul(31).wrapping_add(name as u64 + 1);
            }
        }
        assert_eq!(found, 3453301274814887281);
    }
}
