//! Small IVF indexes for tests and fixtures, in FAISS 1.16.1's format without FAISS: a
//! non-residual `IndexIVFScalarQuantizer` of 8-bit codes over inner product, as
//! `tools/ivf/build_ivf.py --no-residual` writes one, with the codes FAISS's `Codec8bit`
//! gives. Its centroids are picked vectors, not a k-means: enough for a test, never for a
//! release.

use super::layout::IvfLayout;
use crate::semantic::oxv::reader::Segment;
use std::path::Path;

/// What an index is trained to: its coarse centroids and scalar ranges.
#[derive(Debug, Clone, PartialEq)]
pub struct Quantizer {
    pub d: usize,
    /// `nlist × d`.
    pub centroids: Vec<f32>,
    pub vmin: Vec<f32>,
    pub vdiff: Vec<f32>,
}

impl Quantizer {
    /// `nlist` of `vectors` (spread over them) as centroids, each component's range their
    /// minimum and maximum.
    pub fn fit(vectors: &[Vec<f32>], nlist: usize) -> Self {
        let d = vectors.first().map_or(0, Vec::len);
        let nlist = nlist.clamp(1, vectors.len().max(1));
        let centroids = (0..nlist)
            .flat_map(|list| vectors[list * vectors.len() / nlist].clone())
            .collect();
        let mut vmin = vec![f32::INFINITY; d];
        let mut vmax = vec![f32::NEG_INFINITY; d];
        for vector in vectors {
            for (i, &x) in vector.iter().enumerate() {
                vmin[i] = vmin[i].min(x);
                vmax[i] = vmax[i].max(x);
            }
        }
        let vdiff = vmin
            .iter()
            .zip(&vmax)
            .map(|(lo, hi)| (hi - lo).max(1e-6))
            .collect();
        Self {
            d,
            centroids,
            vmin,
            vdiff,
        }
    }

    /// The quantizer of `layout`, as a delta built with `--base-index` takes it.
    pub fn of(layout: &IvfLayout) -> Self {
        Self {
            d: layout.dim(),
            centroids: (0..layout.nlist())
                .flat_map(|list| layout.centroid(list))
                .collect(),
            vmin: layout.vmin().to_vec(),
            vdiff: layout.vdiff().to_vec(),
        }
    }

    fn nlist(&self) -> usize {
        self.centroids.len() / self.d.max(1)
    }

    /// The list nearest `x` by inner product, the first of equals.
    fn assign(&self, x: &[f32]) -> usize {
        let mut best = (0, f32::NEG_INFINITY);
        for list in 0..self.nlist() {
            let score: f32 = self.centroids[list * self.d..(list + 1) * self.d]
                .iter()
                .zip(x)
                .map(|(c, v)| c * v)
                .sum();
            if score > best.1 {
                best = (list, score);
            }
        }
        best.0
    }

    fn encode(&self, x: &[f32]) -> Vec<u8> {
        x.iter()
            .zip(self.vmin.iter().zip(&self.vdiff))
            .map(|(&v, (&lo, &diff))| (255.0 * ((v - lo) / diff).clamp(0.0, 1.0)) as u8)
            .collect()
    }

    /// Write the index of `items` — `(id, vector)`, added in this order — at `path`.
    pub fn write(&self, items: &[(i64, Vec<f32>)], path: &Path) -> std::io::Result<()> {
        let nlist = self.nlist();
        let mut lists: Vec<Vec<(Vec<u8>, i64)>> = vec![Vec::new(); nlist];
        for (id, vector) in items {
            lists[self.assign(vector)].push((self.encode(vector), *id));
        }
        let d = self.d;
        let mut b = Vec::new();
        let header = |b: &mut Vec<u8>, ntotal: i64| {
            b.extend((d as i32).to_le_bytes());
            b.extend(ntotal.to_le_bytes());
            b.extend((1i64 << 20).to_le_bytes());
            b.extend((1i64 << 20).to_le_bytes());
            b.push(1);
            b.extend(0i32.to_le_bytes());
        };
        b.extend(*b"IwSq");
        header(&mut b, items.len() as i64);
        b.extend((nlist as u64).to_le_bytes());
        b.extend(64u64.to_le_bytes());
        b.extend(*b"IxFI");
        header(&mut b, nlist as i64);
        b.extend((self.centroids.len() as u64).to_le_bytes());
        self.centroids
            .iter()
            .for_each(|x| b.extend(x.to_le_bytes()));
        b.push(0);
        b.extend(0u64.to_le_bytes());
        b.extend(0i32.to_le_bytes());
        b.extend(0i32.to_le_bytes());
        b.extend(0f32.to_le_bytes());
        b.extend((d as u64).to_le_bytes());
        b.extend((d as u64).to_le_bytes());
        b.extend((2 * d as u64).to_le_bytes());
        self.vmin
            .iter()
            .chain(&self.vdiff)
            .for_each(|x| b.extend(x.to_le_bytes()));
        b.extend((d as u64).to_le_bytes());
        b.push(0);
        b.extend(*b"ilar");
        b.extend((nlist as u64).to_le_bytes());
        b.extend((d as u64).to_le_bytes());
        b.extend(*b"full");
        b.extend((nlist as u64).to_le_bytes());
        lists
            .iter()
            .for_each(|l| b.extend((l.len() as u64).to_le_bytes()));
        for list in &lists {
            list.iter().for_each(|(code, _)| b.extend(code));
            list.iter().for_each(|(_, id)| b.extend(id.to_le_bytes()));
        }
        std::fs::write(path, b)
    }
}

/// The vectors of `segment`'s slots in slot order, decoded, each with its key as its id.
pub fn keyed_vectors(segment: &Segment) -> Vec<(i64, Vec<f32>)> {
    (0..segment.slot_count())
        .map(|slot| {
            let mut out = vec![0f32; segment.codec().dim()];
            segment
                .codec()
                .decode(segment.vector(slot), segment.vector_scale(slot), &mut out);
            (segment.key(slot).column_value() as i64, out)
        })
        .collect()
}

/// The index of `segment` at `out`, ids its slots' keys: on `base`'s quantizer when given
/// (a delta), else on one fitted to the segment with `nlist` lists.
pub fn index_of_segment(
    segment: &Segment,
    base: Option<&IvfLayout>,
    nlist: usize,
    out: &Path,
) -> std::io::Result<()> {
    let items = keyed_vectors(segment);
    let quantizer = match base {
        Some(base) => Quantizer::of(base),
        None => {
            let vectors: Vec<Vec<f32>> = items.iter().map(|(_, v)| v.clone()).collect();
            Quantizer::fit(&vectors, nlist)
        }
    };
    quantizer.write(&items, out)
}
